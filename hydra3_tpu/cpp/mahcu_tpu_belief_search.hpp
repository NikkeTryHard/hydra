#pragma once
// Pure C++23 host V_GRP (H3GRP2), B1+B2 belief sampler, DealIn34, and multi-slot B=512 search pool.
// Zero CUDA dependencies; reuses mahcu exact rules/SWAR/agari_order_certified and mahcu_tpu_pool.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "mahcu/agari_order_certified.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu_tpu_pool.hpp"

#ifndef HYDRA3_TPU_RIICHI_SNAP_SLOT_DEFINED
#define HYDRA3_TPU_RIICHI_SNAP_SLOT_DEFINED

namespace hydra3::tpu {

inline constexpr std::uint8_t kSnapEmpty = 0U;
inline constexpr std::uint8_t kSnapRiichi = 1U;
inline constexpr std::uint8_t kSnapLastDiscard = 2U;
inline constexpr std::uint8_t kSnapFlagAfterCall = 1U;  // pad bit 0: post-Pon/Chi (last_draw == -1)

struct RiichiSnapSlot {
    mahcu::State
        state{};  // privacy-scrubbed pre-discard state at t_R (valid==1) or t_last (valid==2)
    std::uint8_t valid =
        0U;  // 0 = empty/invalidated, 1 = frozen Riichi at t_R, 2 = non-Riichi last-discard at t_last
    std::uint8_t d_tile37 = 0U;  // exact red-aware discarded tile37 in [0, 36]
    std::uint8_t is_tsumogiri = 0U;  // 1 iff tsumogiri (kActionRiichiTsumogiri or kActionTsumogiri)
    std::uint8_t pad =
        0U;  // bit 0: kSnapFlagAfterCall (1 iff post-Pon/Chi discard with last_draw == -1)
};

static_assert(
    std::is_trivially_copyable_v<RiichiSnapSlot>,
    "RiichiSnapSlot must be trivially copyable"
);
static_assert(
    sizeof(RiichiSnapSlot) == sizeof(mahcu::State) + 4U,
    "RiichiSnapSlot must be 4-byte-aligned with zero tail padding"
);

inline void scrub_riichi_snap_state(mahcu::State& dst, int actor, int d_t37, bool is_tg) noexcept {
    std::memset(dst.players.hand, 0, sizeof(dst.players.hand));
    std::memset(dst.players.hand_with_red, 0, sizeof(dst.players.hand_with_red));
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        for (int i = 0; i < mahcu::kMaxHandTiles; ++i) {
            dst.players.hand_ids[p][i] = static_cast<mahcu::i8>(-1);
        }
    }
    std::memset(dst.players.can_win, 0, sizeof(dst.players.can_win));
    std::memset(dst.players.has_yaku, 0, sizeof(dst.players.has_yaku));
    std::memset(dst.players.fan, 0, sizeof(dst.players.fan));
    std::memset(dst.players.fu, 0, sizeof(dst.players.fu));
    std::memset(dst.players.furiten_by_discard, 0, sizeof(dst.players.furiten_by_discard));
    std::memset(dst.players.furiten_by_pass, 0, sizeof(dst.players.furiten_by_pass));
    std::memset(dst.players.legal_action_mask, 0, sizeof(dst.players.legal_action_mask));
    std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
    std::memset(dst.round.deck, 0, sizeof(dst.round.deck));
    for (int i = 0; i < mahcu::kMaxDoraIndicators; ++i) {
        dst.round.ura_dora_indicators[i] = static_cast<mahcu::i8>(-1);
    }
    dst.round.last_draw = is_tg ? static_cast<mahcu::i8>(d_t37) : static_cast<mahcu::i8>(-1);
    dst.current_player = static_cast<mahcu::i8>(actor & 3);
}

}  // namespace hydra3::tpu
#endif

namespace hydra3::tpu_host {

using namespace mahcu;
using hydra3::tpu::RiichiSnapSlot;
using hydra3::tpu::scrub_riichi_snap_state;

inline constexpr float kDefaultPayoffPl120[4] =
    {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F};
using mahcu::kH3Grp2HeaderBytes;
using mahcu::kH3Grp2Magic;
using mahcu::kH3Grp2PayloadFloats;
using mahcu::kH3Grp2TotalBytes;
inline constexpr std::uint32_t kH3Grp2Hdr[5] = {1U, 25U, 128U, 128U, 24U};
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
        for (int j = 0; j < 128; ++j) {
            for (int i = 0; i < 25; ++i) {
                w1_t_[static_cast<std::size_t>(i) * 128U + static_cast<std::size_t>(j)] =
                    w_[kOffW1 + static_cast<std::size_t>(j) * 25U + static_cast<std::size_t>(i)];
            }
        }
        for (int j = 0; j < 128; ++j) {
            for (int i = 0; i < 128; ++i) {
                w2_t_[static_cast<std::size_t>(i) * 128U + static_cast<std::size_t>(j)] =
                    w_[kOffW2 + static_cast<std::size_t>(j) * 128U + static_cast<std::size_t>(i)];
            }
        }
        for (int j = 0; j < 24; ++j) {
            for (int i = 0; i < 128; ++i) {
                w3_t_[static_cast<std::size_t>(i) * 24U + static_cast<std::size_t>(j)] =
                    w_[kOffW3 + static_cast<std::size_t>(j) * 128U + static_cast<std::size_t>(i)];
            }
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
            const int end_gk = (r.west_round_enabled && gk > r.round_limit)
                ? (r.round_limit + kSuddenDeathRounds + 1)
                : (r.round_limit + 1);
            const float rem_k = std::max(1.0F, static_cast<float>(end_gk - gk));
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
            alignas(64) float x[25];
            alignas(64) float h1[128];
            alignas(64) float h2[128];
            alignas(64) float lg[24];
            encode_features(sc_pts, iw, gk, honba, kyo, r, x);
            lin_transposed<25, 128, true>(x, w1_t_.data(), w_.data() + kOffB1, h1);
            lin_transposed<128, 128, true>(h1, w2_t_.data(), w_.data() + kOffB2, h2);
            lin_transposed<128, 24, false>(h2, w3_t_.data(), w_.data() + kOffB3, lg);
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
        const int max_gk = r.round_limit + (r.west_round_enabled ? kSuddenDeathRounds : 0);
        if (s.terminated || static_cast<int>(s.round.round) > max_gk ||
            (r.tobi_enabled && (sc[0] < 0 || sc[1] < 0 || sc[2] < 0 || sc[3] < 0))) {
            return terminal_result(sc, agari_pack_init_wind(iw), payoff);
        }
        return eval_mlp_only(sc, iw, s.round.round, s.round.honba, s.round.kyotaku, payoff, r);
    }

private:
    template <int kNi, int kNo, bool kSilu>
    static void lin_transposed(
        const float* __restrict__ in,
        const float* __restrict__ wt,
        const float* __restrict__ b,
        float* __restrict__ o
    ) noexcept {
        for (int j = 0; j < kNo; ++j) {
            o[j] = b[j];
        }
        for (int i = 0; i < kNi; ++i) {
            const float xi = in[i];
            const float* __restrict__ wt_row =
                wt + static_cast<std::size_t>(i) * static_cast<std::size_t>(kNo);
            for (int j = 0; j < kNo; ++j) {
                o[j] += wt_row[j] * xi;
            }
        }
        if constexpr (kSilu) {
            for (int j = 0; j < kNo; ++j) {
                const float s = o[j];
                o[j] = s / (1.0F + std::exp(-s));
            }
        }
    }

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
    alignas(64) std::array<float, 25U * 128U> w1_t_{};
    alignas(64) std::array<float, 128U * 128U> w2_t_{};
    alignas(64) std::array<float, 128U * 24U> w3_t_{};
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
    const i8* dora,
    bool force_riichi = false
) noexcept {
    return yaku_evaluate(
        tb,
        h37,
        s.players.melds[seat],
        s.players.meld_counts[seat],
        tile,
        (s.players.riichi[seat] != 0) || force_riichi,
        is_ron,
        s.round.round / kPlayers,
        s.round.seat_wind[seat],
        dora,
        rules.use_red_fives,
        nullptr,
        rules.enable_single_double_yakuman
    );
}

using hydra3::tpu_host::for_each_river_overflow_discard;

// Exact analytical Ron payout settlement matching mahcu/rules.hpp:1022-1047, including Pao
// 50/50 split + honba on pao.liable (and per-yakuman Pao split when enabled). Returns exact
// raw points paid by loser (for expected_ron_pts accumulation).
inline int apply_analytical_ron_payment(
    const State& st,
    const RuleConfig& rules,
    int winner,
    int loser,
    int dlr,
    int score_pts,
    int hb_pts,
    int kyo_pts,
    bool is_yak,
    i32 yak_fan,
    i32 sc[4]
) noexcept {
    const PaoInfo pao = (is_yak && rules.enable_pao) ? pao_info(st, winner, rules) : PaoInfo{};
    sc[winner] += score_pts + hb_pts + kyo_pts;
    if (!pao.active) {
        const int loser_pay = score_pts + hb_pts;
        sc[loser] -= loser_pay;
        return loser_pay;
    }
    int liable_pay = 0;
    int discarder_pay = 0;
    if (rules.enable_per_yakuman_pao) {
        const i32 pao_mult = clamp_int(pao.pao_yakuman_mult, 0, yak_fan);
        const i32 non_pao_mult = yak_fan - pao_mult;
        const bool op_dlr = (winner == dlr);
        const int pao_pts = pao_mult > 0
            ? win_score(yaku_score(pao_mult, 0, rules.enable_kiriage_mangan), op_dlr) * 100
            : 0;
        const int non_pao_pts = non_pao_mult > 0
            ? win_score(yaku_score(non_pao_mult, 0, rules.enable_kiriage_mangan), op_dlr) * 100
            : 0;
        liable_pay = (pao_pts / 2) + hb_pts;
        discarder_pay = (pao_pts / 2) + non_pao_pts;
    } else {
        liable_pay = (score_pts / 2) + hb_pts;
        discarder_pay = score_pts / 2;
    }
    sc[pao.liable] -= liable_pay;
    sc[loser] -= discarder_pay;
    return discarder_pay + ((pao.liable == loser) ? liable_pay : 0);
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
        for_each_river_overflow_discard(s, p, [&](int t, bool claimed) {
            if (rel > 0) {
                genbutsu[rel - 1] |= 1ULL << static_cast<u32>(to_tile_type(t));
            }
            if (!claimed) {
                sub(t);
            }
        });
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
    const unsigned active_mask = ((rc[0] > 0) ? 1U : 0U) | ((rc[1] > 0) ? 2U : 0U) |
        ((rc[2] > 0) ? 4U : 0U) | ((rc[3] > 0) ? 8U : 0U);
    if ((active_mask & (active_mask - 1U)) == 0U) {
        std::memset(q, 0, 4U * 37U * sizeof(float));
        if (active_mask != 0U) {
            const int z_only = std::countr_zero(active_mask);
            for (int t = 0; t < 37; ++t) {
                q[z_only][t] = (ru[t] > 0) ? static_cast<float>(ru[t]) : 0.0F;
            }
        }
        return;
    }
    for (int z = 0; z < 4; ++z) {
        for (int t = 0; t < 37; ++t) {
            const float wt = std::isfinite(w[z][t]) ? std::max(w[z][t], 1.0e-12F) : 1.0e-6F;
            q[z][t] = (rc[z] > 0 && ru[t] > 0) ? wt : 0.0F;
        }
    }
    for (int it = 0; it < 12; ++it) {
        for (int t = 0; t < 37; ++t) {
            if (ru[t] <= 0) {
                continue;
            }
            const float cs = q[0][t] + q[1][t] + q[2][t] + q[3][t];
            if (cs > 1.0e-30F) {
                const float sc = static_cast<float>(ru[t]) / cs;
                for (int z = 0; z < 4; ++z) {
                    q[z][t] *= sc;
                }
            }
        }
        for (int z = 0; z < 4; ++z) {
            if (rc[z] <= 0) {
                continue;
            }
            float rs = 0.0F;
            for (int t = 0; t < 37; ++t) {
                rs += q[z][t];
            }
            if (rs > 1.0e-30F) {
                const float sc = static_cast<float>(rc[z]) / rs;
                for (int t = 0; t < 37; ++t) {
                    q[z][t] *= sc;
                }
            }
        }
    }
    for (int t = 0; t < 37; ++t) {
        if (ru[t] <= 0) {
            continue;
        }
        const float cs = q[0][t] + q[1][t] + q[2][t] + q[3][t];
        if (cs > 1.0e-30F) {
            const float sc = static_cast<float>(ru[t]) / cs;
            for (int z = 0; z < 4; ++z) {
                q[z][t] *= sc;
            }
        }
    }
}

struct SuitDecompShanten {
    struct OutCtx {
        int gd = 0;
        int base_minus_of = 0;
        int kd = 0;
        int pd = 0;
        int okd = 0;
        int opd = 0;
        ShDp32 d_other_dp[3] = {};
    };

    int tsets = 4;
    bool allow_special = true;
    int base_code[4] = {};
    int base_pairs = 0;
    int base_kinds = 0;
    int base_opairs = 0;
    int base_okinds = 0;
    ShDp32 base_dp[4] = {};
    ShDp32 pair_dp[6] = {};
    ShDp32 other_dp[4] = {};
    ShDp32 s_minus_dp[34] = {};
    ShDp32 s_plus_dp[34] = {};
    int sh_minus[34] = {};
    int sh_plus[34] = {};
    int out_list[34] = {};
    int n_out = 0;
    int in_list[34] = {};
    int n_in = 0;

    static constexpr int face_suit(int f) noexcept {
        return (f >= 27) ? 3 : (f / 9);
    }

    void build(const Tables& tb, const u8 h34[34], const u8 avail[34], int mc) noexcept {
        tsets = (mc <= 4) ? (4 - mc) : 0;
        allow_special = (mc == 0);
        base_code[0] = 0;
        base_code[1] = 0;
        base_code[2] = 0;
        base_code[3] = static_cast<int>(kSuitCodeCount);
        base_pairs = 0;
        base_kinds = 0;
        base_opairs = 0;
        base_okinds = 0;
        n_out = 0;
        n_in = 0;
        for (int f = 0; f < 34; ++f) {
            const int c = static_cast<int>(h34[f]);
            const int g = face_suit(f);
            if (c > 0) {
                base_code[g] += c * v71_detail::shanten_group_delta(f);
                out_list[n_out++] = f;
                ++base_kinds;
                if (c >= 2) {
                    ++base_pairs;
                }
                if (is_orphan_tile(f)) {
                    ++base_okinds;
                    if (c >= 2) {
                        ++base_opairs;
                    }
                }
            }
            if (avail[f] > 0U && c < 4) {
                in_list[n_in++] = f;
            }
        }
        for (int g = 0; g < 4; ++g) {
            base_dp[g] = unpack_dp32_cpu(shanten_word(tb, base_code[g]));
        }
        pair_dp[0] = merge_dp32_cpu(base_dp[0], base_dp[1]);
        pair_dp[1] = merge_dp32_cpu(base_dp[0], base_dp[2]);
        pair_dp[2] = merge_dp32_cpu(base_dp[0], base_dp[3]);
        pair_dp[3] = merge_dp32_cpu(base_dp[1], base_dp[2]);
        pair_dp[4] = merge_dp32_cpu(base_dp[1], base_dp[3]);
        pair_dp[5] = merge_dp32_cpu(base_dp[2], base_dp[3]);
        other_dp[0] = merge_dp32_cpu(pair_dp[3], base_dp[3]);
        other_dp[1] = merge_dp32_cpu(pair_dp[5], base_dp[0]);
        other_dp[2] = merge_dp32_cpu(pair_dp[2], base_dp[1]);
        other_dp[3] = merge_dp32_cpu(pair_dp[0], base_dp[2]);

        for (int i = 0; i < n_out; ++i) {
            const int of = out_list[i];
            const int gd = face_suit(of);
            s_minus_dp[of] = unpack_dp32_cpu(
                shanten_word(tb, base_code[gd] - v71_detail::shanten_group_delta(of))
            );
            int sh = combine_at_t32_cpu(other_dp[gd], s_minus_dp[of], tsets) - 1;
            if (allow_special) {
                const int co = static_cast<int>(h34[of]);
                const int kd = base_kinds - (co == 1 ? 1 : 0);
                const int pd = base_pairs - (co == 2 ? 1 : 0);
                const int mk = (kd < 7) ? (7 - kd) : 0;
                const int dp = 6 - pd + mk;
                const bool oo = is_orphan_tile(of);
                const int okd = base_okinds - ((oo && co == 1) ? 1 : 0);
                const int opd = base_opairs - ((oo && co == 2) ? 1 : 0);
                const int dor = 13 - okd - ((opd > 0) ? 1 : 0);
                sh = (dp < sh) ? dp : sh;
                sh = (dor < sh) ? dor : sh;
            }
            sh_minus[of] = sh;
        }
        for (int i = 0; i < n_in; ++i) {
            const int inf = in_list[i];
            const int ga = face_suit(inf);
            s_plus_dp[inf] = unpack_dp32_cpu(
                shanten_word(tb, base_code[ga] + v71_detail::shanten_group_delta(inf))
            );
            int sh = combine_at_t32_cpu(other_dp[ga], s_plus_dp[inf], tsets) - 1;
            if (allow_special) {
                const int ci = static_cast<int>(h34[inf]);
                const int ki = base_kinds + (ci == 0 ? 1 : 0);
                const int pi = base_pairs + (ci == 1 ? 1 : 0);
                const int mk = (ki < 7) ? (7 - ki) : 0;
                const int dp = 6 - pi + mk;
                const bool oi = is_orphan_tile(inf);
                const int oki = base_okinds + ((oi && ci == 0) ? 1 : 0);
                const int opi = base_opairs + ((oi && ci == 1) ? 1 : 0);
                const int dor = 13 - oki - ((opi > 0) ? 1 : 0);
                sh = (dp < sh) ? dp : sh;
                sh = (dor < sh) ? dor : sh;
            }
            sh_plus[inf] = sh;
        }
    }

    OutCtx make_out_ctx(const u8 h34[34], int of, unsigned in_smask) const noexcept {
        OutCtx ctx{};
        const int gd = face_suit(of);
        ctx.gd = gd;
        ctx.base_minus_of = base_code[gd] - v71_detail::shanten_group_delta(of);
        if (allow_special) {
            const int co = static_cast<int>(h34[of]);
            ctx.kd = base_kinds - (co == 1 ? 1 : 0);
            ctx.pd = base_pairs - (co == 2 ? 1 : 0);
            const bool oo = is_orphan_tile(of);
            ctx.okd = base_okinds - ((oo && co == 1) ? 1 : 0);
            ctx.opd = base_opairs - ((oo && co == 2) ? 1 : 0);
        }
        for (int slot = 0; slot < 3; ++slot) {
            const int ga_s = (slot < gd) ? slot : (slot + 1);
            if ((in_smask & (1U << static_cast<unsigned>(ga_s))) != 0U) {
                ctx.d_other_dp[slot] =
                    merge_dp32_cpu(s_minus_dp[of], pair_dp[complement_pair_idx_cpu(gd, ga_s)]);
            }
        }
        return ctx;
    }

    int eval_swap(const Tables& tb, const u8 h34[34], const OutCtx& ctx, int inf) const noexcept {
        const int ga = face_suit(inf);
        int sh = 0;
        if (ga == ctx.gd) {
            const int code = ctx.base_minus_of + v71_detail::shanten_group_delta(inf);
            const ShDp32 w_dp = unpack_dp32_cpu(shanten_word(tb, code));
            sh = combine_at_t32_cpu(other_dp[ctx.gd], w_dp, tsets) - 1;
        } else {
            const int slot = (ga < ctx.gd) ? ga : (ga - 1);
            sh = combine_at_t32_cpu(ctx.d_other_dp[slot], s_plus_dp[inf], tsets) - 1;
        }
        if (allow_special) {
            const int ci = static_cast<int>(h34[inf]);
            const int k_sw = ctx.kd + (ci == 0 ? 1 : 0);
            const int p_sw = ctx.pd + (ci == 1 ? 1 : 0);
            const int mk = (k_sw < 7) ? (7 - k_sw) : 0;
            const int dp = 6 - p_sw + mk;
            const bool oi = is_orphan_tile(inf);
            const int ok_sw = ctx.okd + ((oi && ci == 0) ? 1 : 0);
            const int op_sw = ctx.opd + ((oi && ci == 1) ? 1 : 0);
            const int dor = 13 - ok_sw - ((op_sw > 0) ? 1 : 0);
            sh = (dp < sh) ? dp : sh;
            sh = (dor < sh) ? dor : sh;
        }
        return sh;
    }
};

struct OpenYakuMeta {
    bool is_concealed = true;
    bool guaranteed_yaku = false;
    bool open_tanyao = true;
    bool open_has_honor = false;
    bool open_all_pung = true;
    bool open_all_outside = true;
    u8 open_suit_mask = 0U;
    u8 yakuhai_mask = 0U;
    u32 open_chow_mask = 0U;
    u32 open_pung_mask = 0U;
};

struct OpenTplRootCache {
    float bf[34] = {};
    float log_bf[34] = {};
    int n_nf_av2 = 0;
    float inv_tot_m1 = 0.0F;
    bool valid = false;
    bool has_log_bf = false;
};

struct OpenTplHoistCtx {
    const OpenTplRootCache* b1_cache = nullptr;
    const int* unseen_av34 = nullptr;
    int unseen_n_av3 = 0;
    bool ru_matches_root = false;
    float inv_tot_m2 = -1.0F;
};

struct BeliefGameMeta {
    int unseen_37[37] = {};
    int zone_sz[4] = {};
    u64 genb[3] = {};
    int opp_progress[3] = {};
    int opp_disc_cnt[3] = {};
    int opp_melds[3] = {};
    int riichi_mask = 0;
    double log_b1[4][37] = {};
    OpenYakuMeta opp_yaku[3] = {};
    // Per-root hoisted B1/B2 caches (populated ONCE per root via hoist_belief_game_meta_caches).
    // Default-initialized false so standalone unit-test callers with bare BeliefGameMeta keep
    // 100% identical unhoisted fallback behavior.
    bool has_hoisted_b2_cal = false;
    bool hoisted_b2_is_nwm = false;
    float hoisted_b2_logit_bias = 0.0F;
    float b2_cal[3][34] = {};
    float p_b2_tenpai[3] = {};
    float wp_base[3][34] = {};
    float wp_base_sum[3] = {};
    float open_inv_tot_m2[3] = {};
    int wp_first_ok[3] = {-1, -1, -1};
    bool has_hoisted_log_b1 = false;
    int unseen_av34[34] = {};
    int unseen_n_av3 = 0;
    float wb1_base[4][37] = {};
    float log_b1_34[3][34] = {};
    OpenTplRootCache open_tpl_cache[3] = {};
};

inline float calibrate_b2_prob(float raw_p, float b2_logit_bias) noexcept {
    if (!std::isfinite(raw_p)) {
        return 0.0F;
    }
    const float p = std::clamp(raw_p, 0.0F, 1.0F);
    if (b2_logit_bias == 0.0F) {
        return p;
    }
    const float pc = std::clamp(p, 1.0e-6F, 1.0F - 1.0e-6F);
    const float logit = std::log(pc / (1.0F - pc)) + b2_logit_bias;
    return 1.0F / (1.0F + std::exp(-logit));
}

inline float compute_b2_cal_row(
    const float* b2_row,
    float b2_logit_bias,
    float b2_cal[34],
    bool b2_is_nwm = false
) noexcept {
    if (b2_row == nullptr) {
        std::memset(b2_cal, 0, 34U * sizeof(float));
        return 0.0F;
    }
    if (b2_is_nwm) {
        double mass = 0.0;
        for (int f = 0; f < 34; ++f) {
            const float q = std::isfinite(b2_row[f]) ? std::clamp(b2_row[f], 0.0F, 1.0F) : 0.0F;
            b2_cal[f] = q;
            mass += static_cast<double>(q);
        }
        const float p_tenpai = std::clamp(static_cast<float>(mass), 0.0F, 1.0F);
        const float denom = std::max(p_tenpai, 1.0e-6F);
        for (int f = 0; f < 34; ++f) {
            b2_cal[f] /= denom;
        }
        return p_tenpai;
    }
    double p_none = 1.0;
    for (int f = 0; f < 34; ++f) {
        const float cal = calibrate_b2_prob(b2_row[f], b2_logit_bias);
        b2_cal[f] = cal;
        p_none *= (1.0 - static_cast<double>(cal));
    }
    return std::clamp(static_cast<float>(1.0 - p_none), 0.0F, 1.0F);
}

inline float compute_non_riichi_tenpai_prob(
    int melds,
    int disc_cnt,
    float p_b2_tenpai,
    bool is_def
) noexcept {
    const int m = clamp_int(melds, 0, 4);
    const float prog = static_cast<float>(std::max(0, disc_cnt));
    float p_tenpai = 0.0F;
    if (m == 0) {
        const float p_prior =
            (prog >= 10.0F) ? std::clamp((prog - 9.0F) * 0.04F, 0.0F, 0.25F) : 0.0F;
        p_tenpai = std::clamp(std::max(p_b2_tenpai, p_prior), 0.0F, 0.45F);
    } else if (m == 1) {
        const float p_prior = std::clamp(0.12F + 0.025F * prog, 0.12F, 0.48F);
        p_tenpai =
            std::clamp(0.55F * p_prior + 0.45F * std::max(p_b2_tenpai, p_prior), 0.10F, 0.62F);
    } else if (m == 2) {
        const float p_prior = std::clamp(0.28F + 0.028F * prog, 0.28F, 0.65F);
        p_tenpai =
            std::clamp(0.50F * p_prior + 0.50F * std::max(p_b2_tenpai, p_prior), 0.25F, 0.78F);
    } else {
        p_tenpai = std::clamp(0.68F + 0.02F * prog, 0.68F, 0.88F);
    }
    if (is_def && (m >= 1 || prog >= 8.0F)) {
        return std::clamp(p_tenpai * 1.25F, 0.0F, 0.95F);
    }
    return p_tenpai;
}

inline float non_riichi_tenpai_u01(u64 seed, int kw, int z) noexcept {
    u64 st = splitmix64(
        seed ^ (static_cast<u64>(kw) * 0xD6E8FEB86659FD93ULL) ^
        (static_cast<u64>(z + 1) * 0x94D049BB133111EBULL)
    );
    return rng_u01(st);
}

inline constexpr float kRepairGumbelTemp = 0.35F;

inline float gumbel01_from_hash(u64 h) noexcept {
    const float u_raw = static_cast<float>((h >> 9U) & 0x7FFFFFU) * (1.0F / 8388608.0F);
    const float u = std::clamp(u_raw, 1.0e-6F, 1.0F - 1.0e-6F);
    return -std::log(-std::log(u));
}

inline bool repair_riichi_world_swar(
    const Tables& tb,
    u8 w4[4][37],
    int rmask,
    const u64 genb[3],
    u64 seed,
    int kw,
    const float* b1_4x37 = nullptr,
    const float* b2_3x34 = nullptr,
    float alpha_b1 = 0.35F,
    float alpha_b2 = 0.65F,
    float b2_logit_bias = 0.0F,
    bool b2_is_nwm = false,
    u8* mutated_opp_mask_opt = nullptr
) noexcept {
    if (rmask == 0) {
        return true;
    }
    static constexpr int kOrd6[6][3] =
        {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const auto* ord = kOrd6[splitmix64(seed ^ (static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL)) % 6U];
    const bool use_b1 = (b1_4x37 != nullptr && alpha_b1 > 0.0F);
    const bool use_b2 = (b2_3x34 != nullptr && alpha_b2 > 0.0F);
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
        float log_b1_z[34] = {};
        if (use_b1) {
            const float* b1_row = b1_4x37 + static_cast<std::size_t>(z) * 37U;
            for (int f = 0; f < 34; ++f) {
                const int rf = red_slot(f);
                float raw_p = b1_row[f];
                if (rf >= 0) {
                    const int cb = static_cast<int>(w4[0][f]) + static_cast<int>(w4[1][f]) +
                        static_cast<int>(w4[2][f]) + static_cast<int>(w4[3][f]);
                    const int cr = static_cast<int>(w4[0][rf]) + static_cast<int>(w4[1][rf]) +
                        static_cast<int>(w4[2][rf]) + static_cast<int>(w4[3][rf]);
                    if (cb + cr > 0) {
                        raw_p = (static_cast<float>(cb) * b1_row[f] +
                                 static_cast<float>(cr) * b1_row[rf]) /
                            static_cast<float>(cb + cr);
                    }
                }
                const float safe_p = (std::isfinite(raw_p) && raw_p > 1.0e-5F) ? raw_p : 1.0e-5F;
                log_b1_z[f] = std::log(safe_p);
            }
        }
        float b2_z[34] = {};
        if (use_b2) {
            const float* b2_row = b2_3x34 + static_cast<std::size_t>(z) * 34U;
            if (b2_is_nwm) {
                (void)compute_b2_cal_row(b2_row, b2_logit_bias, b2_z, true);
                for (int f = 0; f < 34; ++f) {
                    b2_z[f] = std::max(b2_z[f], 1.0e-4F);
                }
            } else {
                for (int f = 0; f < 34; ++f) {
                    const float cal_w = calibrate_b2_prob(b2_row[f], b2_logit_bias);
                    b2_z[f] = std::max(cal_w, 1.0e-4F);
                }
            }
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
                float best_cost = 1.0e30F;
                u64 bk = ~0ULL;
                SuitDecompShanten sd;
                sd.build(tb, h34, don, mc);
                auto scan_pairs = [&](int max_shm, int max_shp, int prev_shm, int prev_shp) {
                    int c_in[34];
                    int n_ci = 0;
                    unsigned in_smask = 0U;
                    for (int j = 0; j < sd.n_in; ++j) {
                        const int inf = sd.in_list[j];
                        if (sd.sh_plus[inf] <= max_shp) {
                            c_in[n_ci++] = inf;
                            in_smask |= 1U
                                << static_cast<unsigned>(SuitDecompShanten::face_suit(inf));
                        }
                    }
                    if (n_ci == 0) {
                        return;
                    }
                    for (int i = 0; i < sd.n_out; ++i) {
                        const int of = sd.out_list[i];
                        const int shm = sd.sh_minus[of];
                        if (shm > max_shm) {
                            continue;
                        }
                        const bool of_prev = (shm <= prev_shm);
                        const auto octx = sd.make_out_ctx(h34, of, in_smask);
                        for (int j = 0; j < n_ci; ++j) {
                            const int inf = c_in[j];
                            if (inf == of) {
                                continue;
                            }
                            if (of_prev && sd.sh_plus[inf] <= prev_shp) {
                                continue;
                            }
                            int sh = sd.eval_swap(tb, h34, octx, inf);
                            int pen = 0;
                            u64 cw = 0ULL;
                            if (sh == 0) {
                                --h34[of];
                                ++h34[inf];
                                cw = tenpai_mask_u8(tb, h34, mc);
                                --h34[inf];
                                ++h34[of];
                                sh = (cw == 0ULL) ? 1 : 0;
                                if (cw != 0ULL && (cw & genb[z]) != 0ULL) {
                                    pen += ((cw & ~genb[z]) == 0ULL) ? 2 : 1;
                                }
                            }
                            if (sh >= cur_sh) {
                                pen += (of == prev_i && inf == prev_o ? 4 : 0) +
                                    (don[inf] < 2U ? 2 : 0);
                            }
                            const int rc = sh * 8 + pen;
                            if (rc > br) {
                                continue;
                            }
                            const u64 km = splitmix64(
                                seed ^ (static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL) ^
                                (static_cast<u64>(z) << 56U) ^ (static_cast<u64>(dp) << 52U) ^
                                (static_cast<u64>(st) << 40U) ^ (static_cast<u64>(of) << 8U) ^
                                static_cast<u64>(inf)
                            );
                            float bcost = 0.0F;
                            const bool has_b2_term = (use_b2 && sh == 0 && cw != 0ULL);
                            if (has_b2_term) {
                                const u64 live_cw =
                                    ((cw & ~genb[z]) != 0ULL) ? (cw & ~genb[z]) : cw;
                                float max_bw = 1.0e-4F;
                                for (u64 m = live_cw; m != 0ULL; m &= m - 1ULL) {
                                    const int wf = std::countr_zero(m);
                                    max_bw = std::max(max_bw, b2_z[wf]);
                                }
                                bcost -= alpha_b2 * std::log(std::max(max_bw, 1.0e-4F));
                            }
                            if (use_b1) {
                                bcost -= alpha_b1 * (log_b1_z[inf] - log_b1_z[of]);
                            }
                            if (use_b1 || has_b2_term) {
                                const u64 gh = splitmix64(km ^ 0xA24BAED4963EE407ULL);
                                bcost -= kRepairGumbelTemp * gumbel01_from_hash(gh);
                            }
                            if (rc == br && bcost > best_cost + 1.0e-5F) {
                                continue;
                            }
                            const bool better = (rc < br) ||
                                (rc == br &&
                                 (bcost < best_cost - 1.0e-5F ||
                                  (std::fabs(bcost - best_cost) <= 1.0e-5F && km < bk)));
                            if (better) {
                                br = rc;
                                bsh = sh;
                                best_cost = bcost;
                                bk = km;
                                bo = of;
                                bi = inf;
                            }
                        }
                    }
                };
                // Pass 0: strictly improving swaps (sh_raw <= cur_sh - 1).
                scan_pairs(cur_sh, cur_sh - 1, -99, -99);
                // Pass 1 (rare stall): side-step swaps (sh_raw <= cur_sh).
                if (bsh >= cur_sh) {
                    scan_pairs(cur_sh + 1, cur_sh, cur_sh, cur_sh - 1);
                }
                // Pass 2 (fallback): remaining swaps only if no side-step exists.
                if (bsh > cur_sh) {
                    scan_pairs(99, 99, cur_sh + 1, cur_sh);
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
                if (mutated_opp_mask_opt != nullptr && pd < 3) {
                    *mutated_opp_mask_opt |= static_cast<u8>(1U << static_cast<u32>(pd));
                }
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

// Conservation-exact wall-only non-Riichi open-meld & dama shanten/tenpai matching:
// Restores realistic open-meld tenpai (~40-85% by meld count & turn) and concealed dama tenpai
// via B1/B2-calibrated wall-only swaps, including defensive worlds (tilted x1.25), while keeping
// exact 37-face, aka5, and zone-size conservation and never perturbing other opponents.
inline void refine_non_riichi_shanten_swar(
    const Tables& tb,
    u8 w4[4][37],
    const BeliefGameMeta& meta,
    const float* b1_4x37,
    const float* b2_3x34,
    u64 seed,
    int kw,
    bool is_def = false,
    float b2_logit_bias = 0.0F,
    const State* root = nullptr,
    const RuleConfig* rules = nullptr,
    bool b2_is_nwm = false,
    u8 constructed_mask = 0U
) noexcept {
    static constexpr float kAlphaB1 = 0.35F;
    static constexpr float kAlphaB2 = 0.65F;
    const bool use_b1 = (b1_4x37 != nullptr);
    const bool use_b2 = (b2_3x34 != nullptr);
    const bool use_hoisted_b1 = use_b1 && meta.has_hoisted_log_b1;
    const bool use_hoisted_b2 = use_b2 && meta.has_hoisted_b2_cal &&
        meta.hoisted_b2_logit_bias == b2_logit_bias && meta.hoisted_b2_is_nwm == b2_is_nwm;
    const bool check_yaku = (root != nullptr && rules != nullptr);
    for (int z = 0; z < 3; ++z) {
        if (((meta.riichi_mask >> z) & 1) != 0) {
            continue;
        }
        if (((constructed_mask >> static_cast<u32>(z)) & 1U) != 0U) {
            continue;
        }
        const int m = clamp_int(meta.opp_melds[z], 0, 4);
        const int disc = std::max(0, meta.opp_disc_cnt[z]);
        float b2_cal_local[34] = {};
        const float* b2_cal_ptr = b2_cal_local;
        float p_b2_tenpai = 0.0F;
        if (use_b2) {
            if (use_hoisted_b2) {
                b2_cal_ptr = meta.b2_cal[z];
                p_b2_tenpai = meta.p_b2_tenpai[z];
            } else {
                p_b2_tenpai = compute_b2_cal_row(
                    b2_3x34 + static_cast<std::size_t>(z) * 34U,
                    b2_logit_bias,
                    b2_cal_local,
                    b2_is_nwm
                );
            }
        }
        const float p_tenpai_eff = (b2_is_nwm && use_b2)
            ? (is_def ? std::min(0.95F, 1.25F * p_b2_tenpai) : p_b2_tenpai)
            : compute_non_riichi_tenpai_prob(m, disc, p_b2_tenpai, is_def);
        const bool want_tenpai = (non_riichi_tenpai_u01(seed, kw, z) < p_tenpai_eff);

        int target_sh = 99;
        int max_swaps = 0;
        if (want_tenpai) {
            target_sh = 0;
            max_swaps = (m >= 1) ? 3 : 2;
        } else if (m >= 1 || disc >= 5) {
            target_sh = (m >= 2) ? 1 : ((disc >= 10) ? 1 : 2);
            max_swaps = (m >= 1) ? 2 : 1;
        } else {
            continue;
        }

        u8 h34[34];
        const int tot = fold34(w4[z], h34);
        if (tot <= 0 || tot > 13 || (tot % 3) != 1) {
            continue;
        }
        const int op =
            (root != nullptr) ? ((static_cast<int>(root->current_player) + 1 + z) & 3) : -1;
        const int mc = clamp_int((13 - tot + 1) / 3, 0, 4);

        int cur_sh = shanten_u8(tb, h34, mc);
        if (cur_sh == 0 && tenpai_mask_u8(tb, h34, mc) == 0ULL) {
            cur_sh = 1;
        }
        if (cur_sh <= target_sh) {
            continue;
        }

        float log_b1_local[34] = {};
        const float* log_b1_ptr = log_b1_local;
        if (use_b1) {
            if (use_hoisted_b1) {
                log_b1_ptr = meta.log_b1_34[z];
            } else {
                const float* b1_row = b1_4x37 + static_cast<std::size_t>(z) * 37U;
                for (int f = 0; f < 34; ++f) {
                    const int rf = red_slot(f);
                    float raw_p = b1_row[f];
                    if (rf >= 0) {
                        const int cb = static_cast<int>(w4[0][f]) + static_cast<int>(w4[1][f]) +
                            static_cast<int>(w4[2][f]) + static_cast<int>(w4[3][f]);
                        const int cr = static_cast<int>(w4[0][rf]) + static_cast<int>(w4[1][rf]) +
                            static_cast<int>(w4[2][rf]) + static_cast<int>(w4[3][rf]);
                        if (cb + cr > 0) {
                            raw_p = (static_cast<float>(cb) * b1_row[f] +
                                     static_cast<float>(cr) * b1_row[rf]) /
                                static_cast<float>(cb + cr);
                        }
                    }
                    const float safe_p =
                        (std::isfinite(raw_p) && raw_p > 1.0e-5F) ? raw_p : 1.0e-5F;
                    log_b1_local[f] = std::log(safe_p);
                }
            }
        }
        u8 wall34[34] = {};
        u8 other_opp34[34] = {};
        for (int f = 0; f < 34; ++f) {
            const int rf = red_slot(f);
            wall34[f] = static_cast<u8>(w4[3][f] + ((rf >= 0) ? w4[3][rf] : 0));
            int other_c = 0;
            for (int d = 0; d < 3; ++d) {
                if (d != z) {
                    other_c +=
                        static_cast<int>(w4[d][f]) + ((rf >= 0) ? static_cast<int>(w4[d][rf]) : 0);
                }
            }
            other_opp34[f] = static_cast<u8>(other_c);
        }
        const u64 genb_z = meta.genb[z];

        for (int sw = 0; sw < max_swaps && cur_sh > target_sh; ++sw) {
            int best_rc = cur_sh * 8;
            int best_sh = cur_sh;
            int bo = -1, bi = -1;
            float best_cost = 1.0e30F;
            u64 bk = ~0ULL;
            SuitDecompShanten sd;
            sd.build(tb, h34, wall34, mc);
            int c_in[34];
            int n_ci = 0;
            unsigned in_smask = 0U;
            for (int j = 0; j < sd.n_in; ++j) {
                const int inf = sd.in_list[j];
                if (sd.sh_plus[inf] < cur_sh) {
                    c_in[n_ci++] = inf;
                    in_smask |= 1U << static_cast<unsigned>(SuitDecompShanten::face_suit(inf));
                }
            }
            if (n_ci == 0) {
                break;
            }
            for (int i = 0; i < sd.n_out; ++i) {
                const int of = sd.out_list[i];
                if (sd.sh_minus[of] > cur_sh) {
                    continue;
                }
                const auto octx = sd.make_out_ctx(h34, of, in_smask);
                for (int j = 0; j < n_ci; ++j) {
                    const int inf = c_in[j];
                    if (inf == of) {
                        continue;
                    }
                    const int sh = sd.eval_swap(tb, h34, octx, inf);
                    if (sh >= cur_sh || sh * 8 > best_rc) {
                        continue;
                    }
                    int pen = 0;
                    u64 cw = 0ULL;
                    u64 live_cw = 0ULL;
                    if (sh == 0) {
                        --h34[of];
                        ++h34[inf];
                        cw = tenpai_mask_u8(tb, h34, mc);
                        if (cw == 0ULL) {
                            --h34[inf];
                            ++h34[of];
                            continue;
                        }
                        if ((cw & genb_z) != 0ULL) {
                            pen += ((cw & ~genb_z) == 0ULL) ? 2 : 1;
                        }
                        live_cw = ((cw & ~genb_z) != 0ULL) ? (cw & ~genb_z) : cw;
                        bool has_unseen_live = false;
                        for (u64 wm = live_cw; wm != 0ULL; wm &= wm - 1ULL) {
                            const int wf = std::countr_zero(wm);
                            const int avail_wf = static_cast<int>(wall34[wf]) +
                                static_cast<int>(other_opp34[wf]) - ((wf == inf) ? 1 : 0) +
                                ((wf == of) ? 1 : 0);
                            if (avail_wf > 0) {
                                has_unseen_live = true;
                                break;
                            }
                        }
                        if (!has_unseen_live) {
                            pen += 1;
                        }
                        if (check_yaku && live_cw != 0ULL) {
                            static constexpr i8 kZeroDora[kTileTypes] = {};
                            i8 cand_h37[kTileTypesWithRed] = {};
                            for (int f = 0; f < kTileTypes; ++f) {
                                cand_h37[f] = static_cast<i8>(h34[f]);
                            }
                            bool has_valid_yaku = false;
                            int checked_waits = 0;
                            for (u64 wm = live_cw; wm != 0ULL && checked_waits < 3;
                                 wm &= wm - 1ULL, ++checked_waits) {
                                const int wf = std::countr_zero(wm);
                                if (eval_seat_yaku(
                                        tb,
                                        *rules,
                                        *root,
                                        op,
                                        cand_h37,
                                        wf,
                                        true,
                                        kZeroDora
                                    )
                                        .has_yaku) {
                                    has_valid_yaku = true;
                                    break;
                                }
                            }
                            if (!has_valid_yaku) {
                                pen += 2;
                            }
                        }
                        --h34[inf];
                        ++h34[of];
                    }
                    const int rc = sh * 8 + pen;
                    if (rc > best_rc) {
                        continue;
                    }
                    const u64 km = splitmix64(
                        seed ^ (static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL) ^
                        (static_cast<u64>(z) << 56U) ^ (static_cast<u64>(sw) << 44U) ^
                        (static_cast<u64>(of) << 8U) ^ static_cast<u64>(inf)
                    );
                    float bcost = use_b1 ? (-kAlphaB1 * (log_b1_ptr[inf] - log_b1_ptr[of])) : 0.0F;
                    const bool has_b2_term = (use_b2 && sh == 0 && live_cw != 0ULL);
                    if (has_b2_term) {
                        float max_bw = 1.0e-4F;
                        for (u64 wm = live_cw; wm != 0ULL; wm &= wm - 1ULL) {
                            const int wf = std::countr_zero(wm);
                            max_bw = std::max(max_bw, b2_cal_ptr[wf]);
                        }
                        bcost -= kAlphaB2 * std::log(std::max(max_bw, 1.0e-4F));
                    }
                    if (use_b1 || has_b2_term) {
                        const u64 gh = splitmix64(km ^ 0xA24BAED4963EE407ULL);
                        bcost -= kRepairGumbelTemp * gumbel01_from_hash(gh);
                    }
                    if (rc == best_rc && bcost > best_cost + 1.0e-5F) {
                        continue;
                    }
                    const bool better = (rc < best_rc) ||
                        (rc == best_rc &&
                         (bcost < best_cost - 1.0e-5F ||
                          (std::fabs(bcost - best_cost) <= 1.0e-5F && km < bk)));
                    if (better) {
                        best_rc = rc;
                        best_sh = sh;
                        best_cost = bcost;
                        bk = km;
                        bo = of;
                        bi = inf;
                    }
                }
            }
            if (bo < 0 || bi < 0) {
                break;
            }
            const int rfo = red_slot(bo), rfi = red_slot(bi);
            const int ot = (w4[z][bo] > 0U || rfo < 0) ? bo : rfo;
            const int it = (w4[3][bi] > 0U || rfi < 0) ? bi : rfi;
            if (w4[z][ot] == 0U || w4[3][it] == 0U) {
                break;
            }
            --w4[z][ot];
            ++w4[3][ot];
            --w4[3][it];
            ++w4[z][it];
            --h34[bo];
            ++h34[bi];
            --wall34[bi];
            ++wall34[bo];
            cur_sh = best_sh;
        }
    }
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

inline void build_belief_game_meta(
    const State& s,
    const RuleConfig& rules,
    const u8* gb_3x34_opt,
    const float* b1_4x37_opt,
    BeliefGameMeta& out
) noexcept {
    out.has_hoisted_b2_cal = false;
    out.has_hoisted_log_b1 = false;
    u64 state_genb[3] = {};
    const int hero = s.current_player & 3;
    collect_public_unseen(s, rules, hero, out.unseen_37, out.zone_sz, state_genb, out.riichi_mask);
    const bool is_houtei = s.round.is_haitei || live_wall_is_empty(s);
    const u32 prev_w = static_cast<u32>((s.round.round / kPlayers) & 3);
    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        out.opp_disc_cnt[o] = clamp_int(static_cast<int>(s.players.discard_counts[op]), 0, 24);
        out.opp_melds[o] = clamp_int(static_cast<int>(s.players.meld_counts[op]), 0, 4);
        out.opp_progress[o] = out.opp_disc_cnt[o] + 2 * out.opp_melds[o];

        OpenYakuMeta oy{};
        oy.is_concealed = (s.players.is_hand_concealed[op] != 0);
        const u32 seat_w = static_cast<u32>(s.round.seat_wind[op] & 3);
        oy.yakuhai_mask = static_cast<u8>((1U << seat_w) | (1U << prev_w) | 0x70U);
        bool has_exp_yakuhai = false;
        int n_kan_melds = 0;
        for (int mi = 0; mi < out.opp_melds[o]; ++mi) {
            const u16 mw = s.players.melds[op][mi];
            if (meld_is_empty(mw)) {
                continue;
            }
            if (!meld_is_closed_kan(mw)) {
                oy.is_concealed = false;
            }
            const int tf = meld_target_type(mw);
            if (tf < 0 || tf >= kTileTypes) {
                continue;
            }
            if (!meld_has_outside(mw)) {
                oy.open_all_outside = false;
            }
            if (meld_is_chi(mw)) {
                oy.open_all_pung = false;
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                if (lo < 27) {
                    oy.open_chow_mask |= 1U << static_cast<u32>(lo);
                    oy.open_suit_mask |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                    const int rk = lo % 9;
                    if (rk == 0 || rk >= 6) {
                        oy.open_tanyao = false;
                    }
                }
            } else if (meld_is_pon(mw) || meld_is_kan(mw)) {
                if (tf >= 27) {
                    oy.open_has_honor = true;
                    oy.open_tanyao = false;
                    if (((oy.yakuhai_mask >> static_cast<u32>(tf - 27)) & 1U) != 0U) {
                        has_exp_yakuhai = true;
                    }
                } else {
                    oy.open_pung_mask |= 1U << static_cast<u32>(tf);
                    oy.open_suit_mask |= static_cast<u8>(1U << static_cast<u32>(tf / 9));
                    const int rk = tf % 9;
                    if (rk == 0 || rk == 8) {
                        oy.open_tanyao = false;
                    }
                }
                if (meld_is_kan(mw)) {
                    ++n_kan_melds;
                }
            }
        }
        const bool exp_ittsuu = ((oy.open_chow_mask & 0x49U) == 0x49U) ||
            (((oy.open_chow_mask >> 9U) & 0x49U) == 0x49U) ||
            (((oy.open_chow_mask >> 18U) & 0x49U) == 0x49U);
        const bool exp_sanshoku_chi =
            ((oy.open_chow_mask & (oy.open_chow_mask >> 9U) & (oy.open_chow_mask >> 18U)) &
             0x7FU) != 0U;
        const bool exp_sanshoku_pon =
            ((oy.open_pung_mask & (oy.open_pung_mask >> 9U) & (oy.open_pung_mask >> 18U)) &
             0x1FFU) != 0U;
        oy.guaranteed_yaku = is_houtei || has_exp_yakuhai || (n_kan_melds >= 3) || exp_ittsuu ||
            exp_sanshoku_chi || exp_sanshoku_pon;
        out.opp_yaku[o] = oy;
    }
    if (gb_3x34_opt != nullptr) {
        pack_genbutsu_3x34(gb_3x34_opt, out.genb);
        out.genb[0] |= state_genb[0];
        out.genb[1] |= state_genb[1];
        out.genb[2] |= state_genb[2];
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

inline void hoist_belief_game_meta_caches(
    BeliefGameMeta& meta,
    const float* b1_4x37,
    const float* b2_3x34,
    float b2_logit_bias,
    bool b2_is_nwm
) noexcept {
    meta.has_hoisted_b2_cal = false;
    meta.has_hoisted_log_b1 = false;
    if (b2_3x34 != nullptr) {
        meta.has_hoisted_b2_cal = true;
        meta.hoisted_b2_logit_bias = b2_logit_bias;
        meta.hoisted_b2_is_nwm = b2_is_nwm;
        for (int o = 0; o < 3; ++o) {
            meta.p_b2_tenpai[o] = compute_b2_cal_row(
                b2_3x34 + static_cast<std::size_t>(o) * 34U,
                b2_logit_bias,
                meta.b2_cal[o],
                b2_is_nwm
            );
            float wsum = 0.0F;
            float tot_m2 = 0.0F;
            int first_ok = -1;
            const u64 genb_o = meta.genb[o];
            for (int f = 0; f < 34; ++f) {
                if (((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                    first_ok = (first_ok < 0) ? f : first_ok;
                    const float raw_w = meta.b2_cal[o][f];
                    meta.wp_base[o][f] = raw_w;
                    wsum += raw_w;
                    tot_m2 += std::max(raw_w, 0.0F);
                } else {
                    meta.wp_base[o][f] = 0.0F;
                }
            }
            meta.wp_base_sum[o] = wsum;
            meta.wp_first_ok[o] = first_ok;
            meta.open_inv_tot_m2[o] = 1.0F / std::max(tot_m2, 1.0e-6F);
        }
    }
    if (b1_4x37 != nullptr) {
        meta.has_hoisted_log_b1 = true;
        for (int z = 0; z < 4; ++z) {
            const float* b1_row = b1_4x37 + static_cast<std::size_t>(z) * 37U;
            for (int t = 0; t < 37; ++t) {
                meta.wb1_base[z][t] =
                    std::isfinite(b1_row[t]) ? std::max(b1_row[t], 1.0e-12F) : 1.0e-6F;
            }
        }
        meta.unseen_n_av3 = 0;
        for (int f = 0; f < 34; ++f) {
            const int rf = red_slot(f);
            const int av = meta.unseen_37[f] + ((rf >= 0) ? meta.unseen_37[rf] : 0);
            meta.unseen_av34[f] = av;
            if (av >= 3) {
                ++meta.unseen_n_av3;
            }
        }
        for (int o = 0; o < 3; ++o) {
            const float* b1_row = b1_4x37 + static_cast<std::size_t>(o) * 37U;
            for (int f = 0; f < 34; ++f) {
                const int rf = red_slot(f);
                float raw_p = b1_row[f];
                if (rf >= 0) {
                    const int cb = meta.unseen_37[f];
                    const int cr = meta.unseen_37[rf];
                    if (cb + cr > 0) {
                        raw_p = (static_cast<float>(cb) * b1_row[f] +
                                 static_cast<float>(cr) * b1_row[rf]) /
                            static_cast<float>(cb + cr);
                    }
                }
                const float safe_p = (std::isfinite(raw_p) && raw_p > 1.0e-5F) ? raw_p : 1.0e-5F;
                meta.log_b1_34[o][f] = std::log(safe_p);
            }

            OpenTplRootCache& oc = meta.open_tpl_cache[o];
            oc = OpenTplRootCache{};
            const float* wb1_o = meta.wb1_base[o];
            const u64 genb_o = meta.genb[o];
            float bf_sum = 0.0F;
            int bf_cnt = 0;
            for (int f = 0; f < 34; ++f) {
                const int rf = red_slot(f);
                const int cb = meta.unseen_37[f];
                const int cr = (rf >= 0) ? meta.unseen_37[rf] : 0;
                const int av = cb + cr;
                if (av > 0) {
                    const float w = (static_cast<float>(cb) * wb1_o[f] +
                                     ((rf >= 0) ? static_cast<float>(cr) * wb1_o[rf] : 0.0F)) /
                        static_cast<float>(av);
                    oc.bf[f] = std::max(w, 1.0e-5F);
                    bf_sum += oc.bf[f];
                    ++bf_cnt;
                    if (av >= 2 && ((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                        ++oc.n_nf_av2;
                    }
                }
            }
            if (bf_cnt > 0) {
                oc.valid = true;
                const float inv_mean = static_cast<float>(bf_cnt) / std::max(bf_sum, 1.0e-12F);
                const bool need_open_logs = (((meta.riichi_mask >> o) & 1) == 0) &&
                    !meta.opp_yaku[o].guaranteed_yaku && meta.zone_sz[o] >= 4;
                oc.has_log_bf = need_open_logs;
                float tot_m1 = 0.0F;
                for (int f = 0; f < 34; ++f) {
                    oc.bf[f] *= inv_mean;
                    if (need_open_logs && f < 27 && meta.unseen_av34[f] > 0) {
                        oc.log_bf[f] = std::log(std::max(oc.bf[f], 1.0e-3F));
                    }
                    tot_m1 += static_cast<float>(meta.unseen_av34[f]) * oc.bf[f];
                }
                oc.inv_tot_m1 = 1.0F / std::max(tot_m1, 1.0e-6F);
            }
        }
    }
}

inline int compute_chunk(int total, int num_threads, int max_chunk = 8) noexcept {
    const int denom = std::max(1, num_threads * 2);
    return std::max(1, std::min(max_chunk, total / denom));
}

inline int default_search_threads() noexcept {
    const unsigned hw_u = std::thread::hardware_concurrency();
    if (hw_u == 0U) {
        return 4;
    }
    const int hw = static_cast<int>(hw_u);
    return (hw >= 24) ? std::min(24, std::max(4, hw - 8)) : std::min(24, std::max(1, hw));
}

inline u64 compute_opp_pass_furiten_mask(const State& s, int opp) noexcept {
    const int tgt = static_cast<int>(s.round.target);
    const bool has_tgt = (tgt >= 0 && tgt < kTileTypesWithRed);
    const bool kan_decl = s.round.kan_declared;
    const int last_p = static_cast<int>(s.round.last_player);
    const int rstep = std::min<int>(s.round.round_step, kActionHistoryLength);
    // Locate the live claim trigger in action_history, skipping any intervening kActionRon
    // entries appended during post-Ron Double/Triple-Ron windows.
    int live_claim_hi = -1;
    if (has_tgt) {
        for (int hi = rstep - 1; hi >= 0; --hi) {
            const int ep = static_cast<int>(s.round.action_history[0][hi]);
            const int ea = static_cast<int>(s.round.action_history[1][hi]) & 0x7F;
            if (ea == kActionRon) {
                continue;
            }
            if (ep == last_p &&
                (kan_decl ? is_self_kan_action(ea) : (ea >= 0 && ea < kTileTypesWithRed))) {
                live_claim_hi = hi;
            }
            break;
        }
    }
    auto is_open_kakan_entry = [&](int ep, int ea) noexcept -> bool {
        if (ep < 0 || ep >= kPlayers || !is_self_kan_action(ea)) {
            return false;
        }
        const int f = ea - kTileTypesWithRed;
        const int mc = std::min<int>(s.players.meld_counts[ep], kMaxMelds);
        for (int mi = 0; mi < mc; ++mi) {
            const u16 m = s.players.melds[ep][mi];
            if (meld_is_added_kan(m) && meld_target_type(m) == f) {
                return true;
            }
        }
        return false;
    };
    u64 pr_disc = 0ULL;
    if (s.players.riichi[opp] || s.players.riichi_declared[opp]) {
        const int h_lim = (live_claim_hi >= 0) ? live_claim_hi : rstep;
        bool seen = false;
        for (int hi = 0; hi < h_lim; ++hi) {
            const int ep = static_cast<int>(s.round.action_history[0][hi]);
            const int ea = static_cast<int>(s.round.action_history[1][hi]) & 0x7F;
            if (!seen) {
                seen = (ep == opp && ea == kActionRiichi);
            } else if (ea >= 0 && ea < kTileTypesWithRed) {
                pr_disc |= 1ULL << static_cast<u32>(to_tile_type(ea));
            } else if (ep != opp && is_open_kakan_entry(ep, ea)) {
                pr_disc |= 1ULL << static_cast<u32>(ea - kTileTypesWithRed);
            }
        }
        return pr_disc;
    }
    // Non-Riichi same-cycle temporary pass-furiten: scan backwards from round_step - 1 until
    // opp's most recent discard or call (which clears furiten_by_pass in mahcu::rules).
    // The currently live claim trigger at live_claim_hi (even after a prior kActionRon in a
    // Double/Triple-Ron window) is left to the caller's live-claim ron_open / yaku logic, while
    // still terminating the scan when opp is the discarder/caller.
    for (int hi = rstep - 1; hi >= 0; --hi) {
        const int ep = static_cast<int>(s.round.action_history[0][hi]);
        if (ep < 0 || ep >= kPlayers) {
            continue;
        }
        const int ea = static_cast<int>(s.round.action_history[1][hi]) & 0x7F;
        const bool is_disc = (ea >= 0 && ea < kTileTypesWithRed);
        const bool is_call = (ea >= kActionPon && ea <= kActionChiRRed) || is_self_kan_action(ea);
        if (ep == opp) {
            if (is_disc || is_call) {
                break;
            }
            continue;
        }
        if (hi == live_claim_hi) {
            continue;
        }
        if (is_disc) {
            pr_disc |= 1ULL << static_cast<u32>(to_tile_type(ea));
        } else if (is_open_kakan_entry(ep, ea)) {
            pr_disc |= 1ULL << static_cast<u32>(ea - kTileTypesWithRed);
        }
    }
    return pr_disc;
}

struct ConstructiveFilter {
    u64 allowed_mask = (1ULL << 34U) - 1ULL;
    u64 wait_yaku_mask = (1ULL << 34U) - 1ULL;
    u8 forced_cnt[34] = {};
    int force_atodzuke_yaku_pair = -1;
    bool allow_chiitoi = true;
    bool need_toitoi = false;
    bool need_outside = false;
};

struct ConstructiveCtx {
    const Tables* tb_opt = nullptr;
    const State* root_opt = nullptr;
    const RuleConfig* rules_opt = nullptr;
    const float* wb1_o = nullptr;
    const float* wp_34 = nullptr;
    const ConstructiveFilter* flt = nullptr;
    u64 genb_o = 0ULL;
    int rc_o = 0;
    int mc = 0;
    int opp_abs = -1;
    bool verify_yaku = false;
    float bf[34] = {};
};

struct ConstructiveAttemptState {
    int ru[37] = {};
    u8 w37[37] = {};
    u8 h34[34] = {};
    int cnt = 0;
};

inline constexpr float kConstructiveComb2[5] = {0.0F, 0.0F, 1.0F, 3.0F, 6.0F};
inline constexpr float kConstructiveComb3[5] = {0.0F, 0.0F, 0.0F, 1.0F, 4.0F};

inline int constructive_av_of(const int pool[37], int f) noexcept {
    const int rf = red_slot(f);
    return pool[f] + ((rf >= 0) ? pool[rf] : 0);
}

inline bool constructive_face_allowed(const ConstructiveFilter& flt, int f) noexcept {
    return ((flt.allowed_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL;
}

inline bool constructive_face_is_outside(int f) noexcept {
    return f >= 27 || (f % 9) == 0 || (f % 9) == 8;
}

inline int constructive_pick_idx(const float* w, int n, float total, u64& rng) noexcept {
    float u = rng_u01(rng) * total;
    int pk = -1;
    for (int i = 0; i < n; ++i) {
        if (w[i] > 0.0F) {
            pk = i;
            if ((u -= w[i]) <= 0.0F) {
                break;
            }
        }
    }
    return pk;
}

inline bool constructive_take_face(
    ConstructiveAttemptState& st,
    const float wb1_o[37],
    u64& rng,
    int f
) noexcept {
    const int rf = red_slot(f);
    const int cb = st.ru[f];
    const int cr = (rf >= 0) ? st.ru[rf] : 0;
    if (cb + cr <= 0 || st.h34[f] >= 4U) {
        return false;
    }
    const float wb_p = static_cast<float>(cb) * wb1_o[f];
    const float wr_p = (rf >= 0) ? (static_cast<float>(cr) * wb1_o[rf]) : 0.0F;
    const float wtot = wb_p + wr_p;
    const int t = (cr > 0 &&
                   (cb == 0 ||
                    ((std::isfinite(wtot) && wtot > 0.0F)
                         ? (rng_u01(rng) * wtot < wr_p)
                         : (rng_u01(rng) * static_cast<float>(cb + cr) < static_cast<float>(cr)))))
        ? rf
        : f;
    --st.ru[t];
    ++st.w37[t];
    ++st.h34[f];
    ++st.cnt;
    return true;
}

inline bool constructive_init_face_weights(
    const int ru[37],
    const float wb1_o[37],
    const ConstructiveFilter& flt,
    float bf[34],
    int& out_n_pair_faces
) noexcept {
    float bf_sum = 0.0F;
    int bf_cnt = 0;
    out_n_pair_faces = 0;
    for (int f = 0; f < 34; ++f) {
        const int rf = red_slot(f);
        const int cb = ru[f];
        const int cr = (rf >= 0) ? ru[rf] : 0;
        const int c = cb + cr;
        if (c > 0) {
            const float w = (static_cast<float>(cb) * wb1_o[f] +
                             ((rf >= 0) ? static_cast<float>(cr) * wb1_o[rf] : 0.0F)) /
                static_cast<float>(c);
            bf[f] = std::max(w, 1.0e-5F);
            bf_sum += bf[f];
            ++bf_cnt;
            if (c >= 2 && constructive_face_allowed(flt, f)) {
                ++out_n_pair_faces;
            }
        }
    }
    if (bf_cnt <= 0) {
        return false;
    }
    const float inv_mean_bf = static_cast<float>(bf_cnt) / std::max(bf_sum, 1.0e-12F);
    for (int f = 0; f < 34; ++f) {
        bf[f] *= inv_mean_bf;
    }
    return true;
}

inline int verify_constructive_yaku(
    const ConstructiveCtx& ctx,
    const u8 loc_w37[37],
    u64 cw,
    int wf
) noexcept {
    static constexpr i8 kZeroDora[kTileTypes] = {};
    i8 cand_h37[kTileTypesWithRed] = {};
    for (int t = 0; t < kTileTypesWithRed; ++t) {
        cand_h37[t] = static_cast<i8>(loc_w37[t]);
    }
    if (((cw >> static_cast<u32>(wf)) & 1ULL) != 0ULL &&
        eval_seat_yaku(
            *ctx.tb_opt,
            *ctx.rules_opt,
            *ctx.root_opt,
            ctx.opp_abs,
            cand_h37,
            wf,
            true,
            kZeroDora
        )
            .has_yaku) {
        return wf;
    }
    for (u64 wm = cw & ~(1ULL << static_cast<u32>(wf)); wm != 0ULL; wm &= wm - 1ULL) {
        const int f = std::countr_zero(wm);
        if (eval_seat_yaku(
                *ctx.tb_opt,
                *ctx.rules_opt,
                *ctx.root_opt,
                ctx.opp_abs,
                cand_h37,
                f,
                true,
                kZeroDora
            )
                .has_yaku) {
            return f;
        }
    }
    return -1;
}

inline bool sample_constructive_tanki_rc1(
    const ConstructiveCtx& ctx,
    int ru[37],
    u8 w4_o[37],
    u64& rng,
    int& out_wf
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    float tw[34] = {};
    float tsum = 0.0F;
    const u64 tanki_mask = flt.allowed_mask & flt.wait_yaku_mask & ~ctx.genb_o;
    for (int f = 0; f < 34; ++f) {
        if (((tanki_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL &&
            (!flt.need_outside || constructive_face_is_outside(f)) &&
            constructive_av_of(ru, f) >= 1) {
            tw[f] = std::max(ctx.wp_34[f], 1.0e-5F) * ctx.bf[f];
            tsum += tw[f];
        }
    }
    if (tsum <= 1.0e-12F) {
        return false;
    }
    for (int attempt = 0; attempt < 3 && tsum > 1.0e-12F; ++attempt) {
        const int wf = constructive_pick_idx(tw, 34, tsum, rng);
        if (wf < 0) {
            return false;
        }
        ConstructiveAttemptState st{};
        std::memcpy(st.ru, ru, sizeof(st.ru));
        if (!constructive_take_face(st, ctx.wb1_o, rng, wf)) {
            tsum -= tw[wf];
            tw[wf] = 0.0F;
            continue;
        }
        if (ctx.verify_yaku && ctx.tb_opt != nullptr && ctx.root_opt != nullptr &&
            ctx.rules_opt != nullptr && ctx.opp_abs >= 0) {
            const u64 single_cw = 1ULL << static_cast<u32>(wf);
            if (verify_constructive_yaku(ctx, st.w37, single_cw, wf) < 0) {
                tsum -= tw[wf];
                tw[wf] = 0.0F;
                continue;
            }
        }
        std::memcpy(ru, st.ru, sizeof(st.ru));
        std::memcpy(w4_o, st.w37, 37U);
        out_wf = wf;
        return true;
    }
    return false;
}

inline float constructive_build_wait_candidates(
    const ConstructiveCtx& ctx,
    const int ru[37],
    int rem_cnt_init,
    float cand_wp[34]
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    int rem_av[34];
    for (int f = 0; f < 34; ++f) {
        rem_av[f] = constructive_av_of(ru, f) - static_cast<int>(flt.forced_cnt[f]);
    }
    float cand_wsum = 0.0F;
    const u64 w_allow = flt.allowed_mask & flt.wait_yaku_mask & ~ctx.genb_o;
    for (int f = 0; f < 34; ++f) {
        if (((w_allow >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
            continue;
        }
        const bool can_tanki = !flt.need_outside || constructive_face_is_outside(f);
        // Keep tanki <= 2 forced copies so a forced triplet (T7a/T10a) never adds a 4th copy.
        bool feasible = can_tanki && (rem_av[f] >= 1) && (flt.forced_cnt[f] <= 2U);
        if (!feasible && !flt.need_toitoi && f < 27 && rem_cnt_init >= 4) {
            const int rk = f % 9;
            if (rk >= 2 && (!flt.need_outside || rk == 2 || rk == 8) &&
                constructive_face_allowed(flt, f - 2) && constructive_face_allowed(flt, f - 1) &&
                rem_av[f - 2] >= 1 && rem_av[f - 1] >= 1 &&
                (rk == 2 || ((ctx.genb_o >> static_cast<u32>(f - 3)) & 1ULL) == 0ULL)) {
                feasible = true;
            } else if (
                rk <= 6 && (!flt.need_outside || rk == 0 || rk == 6) &&
                constructive_face_allowed(flt, f + 1) && constructive_face_allowed(flt, f + 2) &&
                rem_av[f + 1] >= 1 && rem_av[f + 2] >= 1 &&
                (rk == 6 || ((ctx.genb_o >> static_cast<u32>(f + 3)) & 1ULL) == 0ULL)
            ) {
                feasible = true;
            } else if (
                rk >= 1 && rk <= 7 && (!flt.need_outside || rk == 1 || rk == 7) &&
                constructive_face_allowed(flt, f - 1) && constructive_face_allowed(flt, f + 1) &&
                rem_av[f - 1] >= 1 && rem_av[f + 1] >= 1
            ) {
                feasible = true;
            }
        }
        if (feasible) {
            cand_wp[f] = std::max(ctx.wp_34[f], 1.0e-5F);
            cand_wsum += cand_wp[f];
        }
    }
    return cand_wsum;
}

inline bool constructive_prepare_wait_plan(
    const ConstructiveCtx& ctx,
    const int ru[37],
    int forced_total,
    int rem_cnt_init,
    bool atodzuke_pair,
    bool atodzuke_seed,
    int& fixed_wf,
    float cand_wp[34],
    float& cand_wsum
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    if (atodzuke_pair) {
        const int yp = flt.force_atodzuke_yaku_pair;
        if (yp < 0 || yp >= 34 || forced_total != 0 || rem_cnt_init < 4 ||
            (rem_cnt_init % 3) != 1 || !constructive_face_allowed(flt, yp) ||
            ((ctx.genb_o >> static_cast<u32>(yp)) & 1ULL) != 0ULL ||
            constructive_av_of(ru, yp) < 2) {
            return false;
        }
        fixed_wf = yp;
        return true;
    }
    if (atodzuke_seed) {
        if (rem_cnt_init < 2 || flt.wait_yaku_mask == 0ULL) {
            return false;
        }
        fixed_wf = std::countr_zero(flt.wait_yaku_mask);
        return fixed_wf < 34 && ((ctx.genb_o >> static_cast<u32>(fixed_wf)) & 1ULL) == 0ULL;
    }
    if ((rem_cnt_init % 3) != 1) {
        return false;
    }
    cand_wsum = constructive_build_wait_candidates(ctx, ru, rem_cnt_init, cand_wp);
    return cand_wsum > 1.0e-12F;
}

inline bool sample_constructive_chiitoi(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    bool ok = constructive_take_face(st, ctx.wb1_o, rng, wf);
    u64 used = 1ULL << static_cast<u32>(wf);
    for (int pi = 0; pi < 6 && ok; ++pi) {
        float pw[34] = {};
        float psum = 0.0F;
        for (int f = 0; f < 34; ++f) {
            const int c = constructive_av_of(st.ru, f);
            if (constructive_face_allowed(flt, f) &&
                ((used >> static_cast<u32>(f)) & 1ULL) == 0ULL && c >= 2) {
                pw[f] = kConstructiveComb2[std::min(c, 4)] * ctx.bf[f] * ctx.bf[f];
                psum += pw[f];
            }
        }
        const int pf = (psum > 1.0e-12F) ? constructive_pick_idx(pw, 34, psum, rng) : -1;
        ok = pf >= 0 && constructive_take_face(st, ctx.wb1_o, rng, pf) &&
            constructive_take_face(st, ctx.wb1_o, rng, pf);
        if (ok) {
            used |= 1ULL << static_cast<u32>(pf);
        }
    }
    return ok;
}

inline bool constructive_has_other_nf_pair(
    const ConstructiveCtx& ctx,
    const ConstructiveAttemptState& st,
    int wf
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    for (int f = 0; f < 34; ++f) {
        if (f != wf && constructive_face_allowed(flt, f) &&
            (!flt.need_outside || constructive_face_is_outside(f)) &&
            ((ctx.genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL &&
            constructive_av_of(st.ru, f) >= 2 && st.h34[f] <= 2U) {
            return true;
        }
    }
    return false;
}

inline bool sample_constructive_second_pair(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    const float bonus_34[34],
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    float p2w[34] = {};
    float p2sum = 0.0F;
    for (int f = 0; f < 34; ++f) {
        const int c = constructive_av_of(st.ru, f);
        if (f != wf && constructive_face_allowed(flt, f) &&
            (!flt.need_outside || constructive_face_is_outside(f)) &&
            ((ctx.genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL && c >= 2 && st.h34[f] <= 2U) {
            p2w[f] = kConstructiveComb2[std::min(c, 4)] * ctx.bf[f] * ctx.bf[f] *
                (0.25F + std::max(bonus_34[f], 0.0F));
            p2sum += p2w[f];
        }
    }
    const int p2 = (p2sum > 1.0e-12F) ? constructive_pick_idx(p2w, 34, p2sum, rng) : -1;
    return p2 >= 0 && constructive_take_face(st, ctx.wb1_o, rng, p2) &&
        constructive_take_face(st, ctx.wb1_o, rng, p2);
}

inline bool sample_constructive_wait_shape(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    const float cand_wp[34],
    int& melds_rem,
    bool& need_pair,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    const int rem_cnt = ctx.rc_o - st.cnt;
    const int rem_melds_base = (rem_cnt - 1) / 3;
    const int c_wf = constructive_av_of(st.ru, wf);
    const float w_ryan = (ctx.mc > 0) ? 0.80F : 0.95F;
    const float w_pen = (ctx.mc > 0) ? 0.60F : 0.50F;
    const float w_kan = (ctx.mc > 0) ? 0.70F : 0.60F;
    constexpr float w_shan = 0.65F;
    const float w_tank = (ctx.mc > 0) ? 1.35F : 1.05F;

    // Wait shapes: 0=low-ryan/pen, 1=hi-ryan/pen, 2=kanchan, 3=shanpon, 4=tanki.
    float sw[5] = {};
    float ssum = 0.0F;
    if (!flt.need_toitoi && wf < 27 && rem_cnt >= 4) {
        const int rk = wf % 9;
        if (rk >= 2 && (!flt.need_outside || rk == 2 || rk == 8) &&
            constructive_face_allowed(flt, wf - 2) && constructive_face_allowed(flt, wf - 1) &&
            (rk == 2 || ((ctx.genb_o >> static_cast<u32>(wf - 3)) & 1ULL) == 0ULL)) {
            const int c1 = constructive_av_of(st.ru, wf - 2);
            const int c2 = constructive_av_of(st.ru, wf - 1);
            if (c1 >= 1 && c2 >= 1) {
                sw[0] = ((rk == 2) ? w_pen : w_ryan) * static_cast<float>(c1 * c2) *
                    ctx.bf[wf - 2] * ctx.bf[wf - 1];
                ssum += sw[0];
            }
        }
        if (rk <= 6 && (!flt.need_outside || rk == 0 || rk == 6) &&
            constructive_face_allowed(flt, wf + 1) && constructive_face_allowed(flt, wf + 2) &&
            (rk == 6 || ((ctx.genb_o >> static_cast<u32>(wf + 3)) & 1ULL) == 0ULL)) {
            const int c1 = constructive_av_of(st.ru, wf + 1);
            const int c2 = constructive_av_of(st.ru, wf + 2);
            if (c1 >= 1 && c2 >= 1) {
                sw[1] = ((rk == 6) ? w_pen : w_ryan) * static_cast<float>(c1 * c2) *
                    ctx.bf[wf + 1] * ctx.bf[wf + 2];
                ssum += sw[1];
            }
        }
        if (rk >= 1 && rk <= 7 && (!flt.need_outside || rk == 1 || rk == 7) &&
            constructive_face_allowed(flt, wf - 1) && constructive_face_allowed(flt, wf + 1)) {
            const int c1 = constructive_av_of(st.ru, wf - 1);
            const int c2 = constructive_av_of(st.ru, wf + 1);
            if (c1 >= 1 && c2 >= 1) {
                sw[2] = w_kan * static_cast<float>(c1 * c2) * ctx.bf[wf - 1] * ctx.bf[wf + 1];
                ssum += sw[2];
            }
        }
    }
    const bool wf_out_ok = !flt.need_outside || constructive_face_is_outside(wf);
    if (wf_out_ok && rem_cnt >= 4 && c_wf >= 2 && st.h34[wf] <= 2U &&
        constructive_has_other_nf_pair(ctx, st, wf)) {
        sw[3] = w_shan * kConstructiveComb2[std::min(c_wf, 4)] * ctx.bf[wf] * ctx.bf[wf];
        ssum += sw[3];
    }
    if (wf_out_ok && c_wf >= 1 && st.h34[wf] <= 2U) {
        sw[4] = w_tank * static_cast<float>(c_wf) * ctx.bf[wf];
        ssum += sw[4];
    }
    const int shape = (ssum > 1.0e-12F) ? constructive_pick_idx(sw, 5, ssum, rng) : -1;
    if (shape < 0) {
        return false;
    }
    melds_rem = rem_melds_base;
    need_pair = false;
    if (shape <= 2) {
        melds_rem = rem_melds_base - 1;
        need_pair = true;
        const int a = (shape == 0) ? (wf - 2) : ((shape == 1) ? (wf + 1) : (wf - 1));
        const int b = (shape == 0) ? (wf - 1) : ((shape == 1) ? (wf + 2) : (wf + 1));
        return constructive_take_face(st, ctx.wb1_o, rng, a) &&
            constructive_take_face(st, ctx.wb1_o, rng, b);
    }
    if (shape == 3) {
        melds_rem = rem_melds_base - 1;
        return constructive_take_face(st, ctx.wb1_o, rng, wf) &&
            constructive_take_face(st, ctx.wb1_o, rng, wf) &&
            sample_constructive_second_pair(ctx, st, wf, cand_wp, rng);
    }
    return constructive_take_face(st, ctx.wb1_o, rng, wf);
}

inline bool sample_constructive_melds(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    int melds_rem,
    bool wf_shanpon,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    bool ok = true;
    for (int mi = 0; mi < melds_rem && ok; ++mi) {
        float mw[55] = {};
        float msum = 0.0F;
        if (!flt.need_toitoi) {
            for (int s = 0; s < 3; ++s) {
                for (int r = 0; r < 7; ++r) {
                    if (flt.need_outside && r != 0 && r != 6) {
                        continue;
                    }
                    const int f0 = s * 9 + r;
                    if (!constructive_face_allowed(flt, f0) ||
                        !constructive_face_allowed(flt, f0 + 1) ||
                        !constructive_face_allowed(flt, f0 + 2)) {
                        continue;
                    }
                    const bool uses_wf = (wf == f0 || wf == f0 + 1 || wf == f0 + 2);
                    if (uses_wf && (wf_shanpon || st.h34[wf] >= 3U)) {
                        continue;
                    }
                    const int c0 = constructive_av_of(st.ru, f0);
                    const int c1 = constructive_av_of(st.ru, f0 + 1);
                    const int c2 = constructive_av_of(st.ru, f0 + 2);
                    if (c0 < 1 || c1 < 1 || c2 < 1 || st.h34[f0] >= 4U || st.h34[f0 + 1] >= 4U ||
                        st.h34[f0 + 2] >= 4U) {
                        continue;
                    }
                    const float w = static_cast<float>(c0 * c1 * c2) * ctx.bf[f0] * ctx.bf[f0 + 1] *
                        ctx.bf[f0 + 2];
                    mw[s * 7 + r] = w;
                    msum += w;
                }
            }
        }
        for (int f = 0; f < 34; ++f) {
            if (!constructive_face_allowed(flt, f) ||
                (flt.need_outside && !constructive_face_is_outside(f))) {
                continue;
            }
            const int c = constructive_av_of(st.ru, f);
            if (c < 3 || st.h34[f] >= 2U || (f == wf && st.h34[wf] >= 1U)) {
                continue;
            }
            const float w = kConstructiveComb3[std::min(c, 4)] * ctx.bf[f] * ctx.bf[f] * ctx.bf[f];
            mw[21 + f] = w;
            msum += w;
        }
        const int mp = (msum > 1.0e-12F) ? constructive_pick_idx(mw, 55, msum, rng) : -1;
        if (mp < 0) {
            ok = false;
        } else if (mp < 21) {
            const int f0 = (mp / 7) * 9 + (mp % 7);
            ok = constructive_take_face(st, ctx.wb1_o, rng, f0) &&
                constructive_take_face(st, ctx.wb1_o, rng, f0 + 1) &&
                constructive_take_face(st, ctx.wb1_o, rng, f0 + 2);
        } else {
            const int f = mp - 21;
            ok = constructive_take_face(st, ctx.wb1_o, rng, f) &&
                constructive_take_face(st, ctx.wb1_o, rng, f) &&
                constructive_take_face(st, ctx.wb1_o, rng, f);
        }
    }
    return ok;
}

inline bool sample_constructive_pair(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    bool wf_shanpon,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    float pw[34] = {};
    float psum = 0.0F;
    for (int f = 0; f < 34; ++f) {
        if (!constructive_face_allowed(flt, f) ||
            (flt.need_outside && !constructive_face_is_outside(f))) {
            continue;
        }
        if (wf_shanpon && ((ctx.genb_o >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            continue;
        }
        const int c = constructive_av_of(st.ru, f);
        if (c >= 2 && st.h34[f] <= 2U && !(f == wf && st.h34[wf] >= 2U)) {
            pw[f] = kConstructiveComb2[std::min(c, 4)] * ctx.bf[f] * ctx.bf[f];
            psum += pw[f];
        }
    }
    const int pf = (psum > 1.0e-12F) ? constructive_pick_idx(pw, 34, psum, rng) : -1;
    return pf >= 0 && constructive_take_face(st, ctx.wb1_o, rng, pf) &&
        constructive_take_face(st, ctx.wb1_o, rng, pf);
}

inline bool constructive_run_attempt(
    const ConstructiveCtx& ctx,
    const int ru[37],
    int wf,
    int forced_total,
    int n_pair_faces,
    bool atodzuke_pair,
    bool atodzuke_seed,
    const float cand_wp[34],
    int attempt,
    ConstructiveAttemptState& st,
    int& commit_wf,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    std::memcpy(st.ru, ru, sizeof(st.ru));
    bool ok = true;
    if (forced_total > 0) {
        for (int f = 0; f < 34 && ok; ++f) {
            for (int k = 0; k < static_cast<int>(flt.forced_cnt[f]) && ok; ++k) {
                ok = constructive_take_face(st, ctx.wb1_o, rng, f);
            }
        }
        if (!ok) {
            return false;
        }
    }
    const int c_wf = constructive_av_of(st.ru, wf);
    const int other_pairs =
        n_pair_faces - ((c_wf >= 2 && constructive_face_allowed(flt, wf)) ? 1 : 0);
    if (!atodzuke_pair && !atodzuke_seed && flt.allow_chiitoi && !flt.need_toitoi &&
        !flt.need_outside && forced_total == 0 && ctx.mc == 0 && ctx.rc_o == 13 && c_wf >= 1 &&
        other_pairs >= 6 && rng_u01(rng) < 0.08F) {
        ok = sample_constructive_chiitoi(ctx, st, wf, rng);
    } else {
        int melds_rem = 0;
        bool need_pair = false;
        if (atodzuke_pair) {
            ok = constructive_take_face(st, ctx.wb1_o, rng, wf) &&
                constructive_take_face(st, ctx.wb1_o, rng, wf) &&
                sample_constructive_second_pair(ctx, st, wf, ctx.wp_34, rng);
            melds_rem = (ctx.rc_o - st.cnt) / 3;
        } else if (atodzuke_seed) {
            melds_rem = (ctx.rc_o - st.cnt) / 3;
            need_pair = true;
        } else {
            ok = sample_constructive_wait_shape(ctx, st, wf, cand_wp, melds_rem, need_pair, rng);
        }
        // Preserve forced shanpon pair (T10b) against sequence absorption and furiten 2nd pairs.
        const bool wf_shanpon = atodzuke_seed && (flt.forced_cnt[wf] == 2U);
        if (ok) {
            ok = sample_constructive_melds(ctx, st, wf, melds_rem, wf_shanpon, rng);
        }
        if (ok && need_pair) {
            ok = sample_constructive_pair(ctx, st, wf, wf_shanpon, rng);
        }
    }
    if (!ok || st.cnt != ctx.rc_o) {
        return false;
    }
    commit_wf = wf;
    if (ctx.tb_opt == nullptr) {
        return true;
    }
    const u64 cw = tenpai_mask_u8(*ctx.tb_opt, st.h34, ctx.mc);
    if (cw == 0ULL || (cw & ctx.genb_o) != 0ULL || (cw & flt.wait_yaku_mask) == 0ULL) {
        return false;
    }
    const bool run_yaku_verify =
        ctx.verify_yaku && ctx.root_opt != nullptr && ctx.rules_opt != nullptr && ctx.opp_abs >= 0;
    if (!run_yaku_verify && ((cw >> static_cast<u32>(wf)) & 1ULL) == 0ULL) {
        return false;
    }
    const int nw = std::popcount(cw);
    if (attempt < 2 && nw >= 3 && std::popcount(flt.allowed_mask) > 9 &&
        rng_u01(rng) < ((nw >= 4) ? 0.85F : 0.65F)) {
        return false;
    }
    if (run_yaku_verify) {
        const int yaku_wf = verify_constructive_yaku(ctx, st.w37, cw, wf);
        if (yaku_wf < 0) {
            return false;
        }
        commit_wf = yaku_wf;
    }
    return true;
}

// Zero-heap-alloc constructive direct tenpai sampler: draws target wait face from calibrated
// non-furiten B2 (optionally constrained by ConstructiveFilter), samples a legal non-furiten wait
// shape (or ~8% chiitoi on closed hands), and sequentially samples the remaining complete melds
// (from 21 sequences + 34 triplets) + pair weighted by hypergeometric availability * B1 with
// B1-weighted red-5 allocation. Commits atomically only after verifying exact tile count,
// non-furiten waits, SWAR tenpai legality, and (when requested) exact MahCu Ron yaku.
inline bool sample_constructive_tenpai_hand(
    const Tables* tb_opt,
    int rc_o,
    u64 genb_o,
    const float wb1_o[37],
    const float wp_34[34],
    int ru[37],
    u8 w4_o[37],
    u64& rng,
    int& out_wf,
    const ConstructiveFilter& flt = ConstructiveFilter{},
    const State* root_opt = nullptr,
    const RuleConfig* rules_opt = nullptr,
    int opp_abs = -1,
    bool verify_yaku = false,
    const float* precomputed_bf_34 = nullptr
) noexcept {
    if (rc_o <= 0 || rc_o > 13 || (rc_o % 3) != 1) {
        return false;
    }
    int forced_total = 0;
    for (int f = 0; f < 34; ++f) {
        const int fc = static_cast<int>(flt.forced_cnt[f]);
        if (fc > 0) {
            if (fc > 4 || constructive_av_of(ru, f) < fc) {
                return false;
            }
            forced_total += fc;
        }
    }
    const int rem_cnt_init = rc_o - forced_total;
    if (rem_cnt_init <= 0) {
        return false;
    }

    ConstructiveCtx ctx{};
    ctx.tb_opt = tb_opt;
    ctx.root_opt = root_opt;
    ctx.rules_opt = rules_opt;
    ctx.wb1_o = wb1_o;
    ctx.wp_34 = wp_34;
    ctx.flt = &flt;
    ctx.genb_o = genb_o;
    ctx.rc_o = rc_o;
    ctx.mc = clamp_int((13 - rc_o + 1) / 3, 0, 4);
    ctx.opp_abs = opp_abs;
    ctx.verify_yaku = verify_yaku;

    int n_pair_faces = 0;
    if (precomputed_bf_34 != nullptr) {
        std::memcpy(ctx.bf, precomputed_bf_34, sizeof(ctx.bf));
        for (int f = 0; f < 34; ++f) {
            if (constructive_face_allowed(flt, f) && constructive_av_of(ru, f) >= 2) {
                ++n_pair_faces;
            }
        }
    } else if (!constructive_init_face_weights(ru, wb1_o, flt, ctx.bf, n_pair_faces)) {
        return false;
    }
    if (rc_o == 1) {
        if (forced_total != 0 || flt.force_atodzuke_yaku_pair >= 0) {
            return false;
        }
        return sample_constructive_tanki_rc1(ctx, ru, w4_o, rng, out_wf);
    }

    const bool atodzuke_pair = (flt.force_atodzuke_yaku_pair >= 0);
    const bool atodzuke_seed = (!atodzuke_pair && (rem_cnt_init % 3) == 2);
    int fixed_wf = -1;
    float cand_wp[34] = {};
    float cand_wsum = 0.0F;
    if (!constructive_prepare_wait_plan(
            ctx,
            ru,
            forced_total,
            rem_cnt_init,
            atodzuke_pair,
            atodzuke_seed,
            fixed_wf,
            cand_wp,
            cand_wsum
        )) {
        return false;
    }

    for (int attempt = 0; attempt < 3; ++attempt) {
        const int wf = (atodzuke_pair || atodzuke_seed)
            ? fixed_wf
            : constructive_pick_idx(cand_wp, 34, cand_wsum, rng);
        if (wf < 0) {
            return false;
        }
        ConstructiveAttemptState st{};
        int commit_wf = wf;
        if (constructive_run_attempt(
                ctx,
                ru,
                wf,
                forced_total,
                n_pair_faces,
                atodzuke_pair,
                atodzuke_seed,
                cand_wp,
                attempt,
                st,
                commit_wf,
                rng
            )) {
            std::memcpy(ru, st.ru, sizeof(st.ru));
            std::memcpy(w4_o, st.w37, 37U);
            out_wf = commit_wf;
            return true;
        }
    }
    return false;
}

struct OpenTplCand {
    ConstructiveFilter flt{};
    u64 miss_mask = 0ULL;
    float weight = 0.0F;
    // 0: fixed filter; 1: atodzuke pon (constant gbf); 2/5/8: atodzuke seq (3*km - 1).
    u8 miss_denom = 0U;
};

struct OpenTplBuilder {
    static constexpr int kMaxCands = 64;
    int av[34] = {};
    float bf[34] = {};
    float log_bf[34] = {};
    OpenTplCand cands[kMaxCands] = {};
    int n_cands = 0;
    int n_av3 = 0;
    int n_nf_av2 = 0;
    int rc_o = 0;
    u64 genb_o = 0ULL;
    const float* wp_34 = nullptr;
    float inv_tot_m1 = 0.0F;
    float inv_tot_m2 = 0.0F;
};

inline bool init_open_tpl_builder(
    OpenTplBuilder& b,
    int rc_o,
    u64 genb_o,
    const float wb1_o[37],
    const float wp_34[34],
    const int ru[37],
    const OpenTplHoistCtx* hoist_opt = nullptr
) noexcept {
    b.rc_o = rc_o;
    b.genb_o = genb_o;
    b.wp_34 = wp_34;
    const OpenTplRootCache* rc_cache = (hoist_opt != nullptr) ? hoist_opt->b1_cache : nullptr;
    const float hoisted_m2 = (hoist_opt != nullptr) ? hoist_opt->inv_tot_m2 : -1.0F;
    const bool has_m2 = (hoisted_m2 > 0.0F);
    const bool need_log_bf = (rc_o >= 4);

    if (hoist_opt != nullptr && rc_cache != nullptr && rc_cache->valid &&
        hoist_opt->ru_matches_root && hoist_opt->unseen_av34 != nullptr) {
        std::memcpy(b.av, hoist_opt->unseen_av34, sizeof(b.av));
        std::memcpy(b.bf, rc_cache->bf, sizeof(b.bf));
        if (need_log_bf) {
            if (rc_cache->has_log_bf) {
                std::memcpy(b.log_bf, rc_cache->log_bf, 27U * sizeof(float));
            } else {
                for (int f = 0; f < 27; ++f) {
                    if (b.av[f] > 0) {
                        b.log_bf[f] = std::log(std::max(b.bf[f], 1.0e-3F));
                    }
                }
            }
        }
        b.n_av3 = hoist_opt->unseen_n_av3;
        b.n_nf_av2 = rc_cache->n_nf_av2;
        b.inv_tot_m1 = rc_cache->inv_tot_m1;
        if (has_m2) {
            b.inv_tot_m2 = hoisted_m2;
        } else {
            float tot_m2 = 0.0F;
            for (int f = 0; f < 34; ++f) {
                if (((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                    tot_m2 += std::max(wp_34[f], 0.0F);
                }
            }
            b.inv_tot_m2 = 1.0F / std::max(tot_m2, 1.0e-6F);
        }
        return true;
    }

    float bf_sum = 0.0F;
    int bf_cnt = 0;
    float tot_m2 = 0.0F;
    for (int f = 0; f < 34; ++f) {
        const int rf = red_slot(f);
        const int cb = ru[f];
        const int cr = (rf >= 0) ? ru[rf] : 0;
        b.av[f] = cb + cr;
        if (b.av[f] > 0) {
            const float w = (static_cast<float>(cb) * wb1_o[f] +
                             ((rf >= 0) ? static_cast<float>(cr) * wb1_o[rf] : 0.0F)) /
                static_cast<float>(b.av[f]);
            b.bf[f] = std::max(w, 1.0e-5F);
            bf_sum += b.bf[f];
            ++bf_cnt;
            if (b.av[f] >= 3) {
                ++b.n_av3;
            }
            if (b.av[f] >= 2 && ((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                ++b.n_nf_av2;
            }
        }
        if (!has_m2 && ((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
            tot_m2 += std::max(wp_34[f], 0.0F);
        }
    }
    if (bf_cnt <= 0) {
        return false;
    }
    const float inv_mean = static_cast<float>(bf_cnt) / std::max(bf_sum, 1.0e-12F);
    float tot_m1 = 0.0F;
    const bool can_reuse_log =
        (need_log_bf && rc_cache != nullptr && rc_cache->valid && rc_cache->has_log_bf);
    for (int f = 0; f < 34; ++f) {
        b.bf[f] *= inv_mean;
        if (need_log_bf && f < 27 && b.av[f] > 0) {
            if (can_reuse_log && b.bf[f] == rc_cache->bf[f]) {
                b.log_bf[f] = rc_cache->log_bf[f];
            } else {
                b.log_bf[f] = std::log(std::max(b.bf[f], 1.0e-3F));
            }
        }
        tot_m1 += static_cast<float>(b.av[f]) * b.bf[f];
    }
    b.inv_tot_m1 = 1.0F / std::max(tot_m1, 1.0e-6F);
    b.inv_tot_m2 = has_m2 ? hoisted_m2 : (1.0F / std::max(tot_m2, 1.0e-6F));
    return true;
}

inline void open_tpl_push(
    OpenTplBuilder& b,
    const ConstructiveFilter& f,
    float w,
    u64 miss_mask = 0ULL,
    u8 miss_denom = 0U
) noexcept {
    if (b.n_cands < OpenTplBuilder::kMaxCands && w > 0.0F && std::isfinite(w)) {
        b.cands[b.n_cands].flt = f;
        b.cands[b.n_cands].miss_mask = miss_mask;
        b.cands[b.n_cands].weight = w;
        b.cands[b.n_cands].miss_denom = miss_denom;
        ++b.n_cands;
    }
}

inline int open_tpl_mask_tiles(const OpenTplBuilder& b, u64 mask) noexcept {
    int cnt = 0;
    for (u64 m = mask; m != 0ULL; m &= m - 1ULL) {
        cnt += b.av[std::countr_zero(m)];
    }
    return cnt;
}

inline float open_tpl_mask_affinity(const OpenTplBuilder& b, u64 mask) noexcept {
    float m1 = 0.0F;
    float m2 = 0.0F;
    for (u64 m = mask; m != 0ULL; m &= m - 1ULL) {
        const int f = std::countr_zero(m);
        m1 += static_cast<float>(b.av[f]) * b.bf[f];
        if (((b.genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
            m2 += std::max(b.wp_34[f], 0.0F);
        }
    }
    const float p1 = std::max(m1 * b.inv_tot_m1, 0.04F);
    const float p2 = m2 * b.inv_tot_m2;
    return std::max(1.0e-4F, std::pow(p1, static_cast<float>(b.rc_o) * 0.25F) * (0.15F + p2));
}

inline bool open_tpl_seq_wait_clean(u64 genb_o, int f0, int d) noexcept {
    const int wf = f0 + d;
    if (((genb_o >> static_cast<u32>(wf)) & 1ULL) != 0ULL) {
        return false;
    }
    const int r0 = f0 % 9;
    if (d == 0 && r0 < 6 && ((genb_o >> static_cast<u32>(f0 + 3)) & 1ULL) != 0ULL) {
        return false;
    }
    if (d == 2 && r0 > 0 && ((genb_o >> static_cast<u32>(f0 - 1)) & 1ULL) != 0ULL) {
        return false;
    }
    return true;
}

inline void add_open_mask_cands(OpenTplBuilder& b, const OpenYakuMeta& oy) noexcept {
    static constexpr u64 kAll34Mask = (1ULL << 34U) - 1ULL;
    static constexpr u64 kHonorMask = 0x7FULL << 27U;
    static constexpr u64 kTanyaoMask = 0xFEULL | (0xFEULL << 9U) | (0xFEULL << 18U);
    static constexpr u64 kJunchanMask = 0x1C7ULL | (0x1C7ULL << 9U) | (0x1C7ULL << 18U);
    static constexpr u64 kChantaMask = kJunchanMask | kHonorMask;
    const bool chiitoi_ok = oy.is_concealed && (b.rc_o == 13);

    // T1: Tanyao (All Simples).
    if (oy.open_tanyao && open_tpl_mask_tiles(b, kTanyaoMask) >= b.rc_o) {
        ConstructiveFilter f{};
        f.allowed_mask = kTanyaoMask;
        f.wait_yaku_mask = kTanyaoMask;
        f.allow_chiitoi = chiitoi_ok;
        open_tpl_push(b, f, open_tpl_mask_affinity(b, kTanyaoMask));
    }

    // T2: Chinitsu(s) & T3: Honitsu(s).
    const int n_open_suits = std::popcount(oy.open_suit_mask);
    if (!oy.open_has_honor && n_open_suits == 1) {
        const int s = std::countr_zero(oy.open_suit_mask);
        const u64 sm = 0x1FFULL << static_cast<u32>(9 * s);
        if (open_tpl_mask_tiles(b, sm) >= b.rc_o) {
            ConstructiveFilter f{};
            f.allowed_mask = sm;
            f.wait_yaku_mask = sm;
            f.allow_chiitoi = chiitoi_ok;
            open_tpl_push(b, f, open_tpl_mask_affinity(b, sm));
        }
    }
    if (n_open_suits <= 1) {
        const int s_lo = (n_open_suits == 1) ? std::countr_zero(oy.open_suit_mask) : 0;
        const int s_hi = (n_open_suits == 1) ? (s_lo + 1) : 3;
        for (int s = s_lo; s < s_hi; ++s) {
            const u64 hm = (0x1FFULL << static_cast<u32>(9 * s)) | kHonorMask;
            if (open_tpl_mask_tiles(b, hm) >= b.rc_o) {
                ConstructiveFilter f{};
                f.allowed_mask = hm;
                f.wait_yaku_mask = hm;
                f.allow_chiitoi = chiitoi_ok;
                open_tpl_push(b, f, open_tpl_mask_affinity(b, hm));
            }
        }
    }

    // T4: Toitoi (All Pungs).
    if (oy.open_all_pung &&
        (b.rc_o == 1 || b.n_av3 >= (b.rc_o - 1) / 3 ||
         (b.n_av3 >= (b.rc_o - 4) / 3 && b.n_nf_av2 >= 2))) {
        ConstructiveFilter f{};
        f.allow_chiitoi = false;
        f.need_toitoi = true;
        const float ratio = (b.rc_o == 1)
            ? 1.0F
            : std::clamp(
                  static_cast<float>(b.n_av3) /
                      static_cast<float>(std::max(1, (b.rc_o - 1) / 3 + 2)),
                  0.15F,
                  1.0F
              );
        open_tpl_push(b, f, open_tpl_mask_affinity(b, kAll34Mask) * ratio);
    }

    // T5: Junchan & T6: Chanta.
    if (oy.open_all_outside && !oy.open_has_honor &&
        open_tpl_mask_tiles(b, kJunchanMask) >= b.rc_o) {
        ConstructiveFilter f{};
        f.allowed_mask = kJunchanMask;
        f.wait_yaku_mask = kJunchanMask;
        f.allow_chiitoi = false;
        f.need_outside = true;
        open_tpl_push(b, f, open_tpl_mask_affinity(b, kJunchanMask));
    }
    if (oy.open_all_outside && open_tpl_mask_tiles(b, kChantaMask) >= b.rc_o) {
        ConstructiveFilter f{};
        f.allowed_mask = kChantaMask;
        f.wait_yaku_mask = kChantaMask;
        f.allow_chiitoi = false;
        f.need_outside = true;
        open_tpl_push(b, f, open_tpl_mask_affinity(b, kChantaMask));
    }
}

inline void add_open_yakuhai_cands(OpenTplBuilder& b, const OpenYakuMeta& oy) noexcept {
    if (b.rc_o < 4) {
        return;
    }
    for (int h = 0; h < 7; ++h) {
        if (((oy.yakuhai_mask >> static_cast<u32>(h)) & 1U) == 0U) {
            continue;
        }
        const int y = 27 + h;
        if (b.av[y] >= 3) {
            ConstructiveFilter f{};
            f.forced_cnt[y] = 3U;
            f.allow_chiitoi = false;
            const float w =
                0.25F * ((b.av[y] >= 4) ? 1.5F : 0.7F) * std::pow(std::max(b.bf[y], 0.05F), 1.5F);
            open_tpl_push(b, f, w);
        }
        if (b.av[y] >= 2 && ((b.genb_o >> static_cast<u32>(y)) & 1ULL) == 0ULL && b.n_nf_av2 >= 2) {
            ConstructiveFilter f{};
            f.force_atodzuke_yaku_pair = y;
            f.wait_yaku_mask = 1ULL << static_cast<u32>(y);
            f.allow_chiitoi = false;
            const float wy2 = std::max(b.wp_34[y], 0.0F) * b.inv_tot_m2;
            const float w = 0.25F * (static_cast<float>(b.av[y]) * 0.25F) * b.bf[y] * b.bf[y] *
                (0.15F + 2.0F * wy2);
            open_tpl_push(b, f, w);
        }
    }
}

inline void add_open_seq_set_cands(OpenTplBuilder& b, const int f0_list[3], int km) noexcept {
    if (3 * km <= b.rc_o - 1) {
        bool ok = true;
        float lp = 0.0F;
        ConstructiveFilter f{};
        f.allow_chiitoi = false;
        for (int i = 0; i < km && ok; ++i) {
            const int f0 = f0_list[i];
            for (int d = 0; d < 3; ++d) {
                if (b.av[f0 + d] < 1) {
                    ok = false;
                    break;
                }
                f.forced_cnt[f0 + d] = 1U;
                lp += b.log_bf[f0 + d];
            }
        }
        if (ok) {
            const float gbf = std::exp(lp / static_cast<float>(3 * km));
            open_tpl_push(b, f, std::pow(0.45F, static_cast<float>(km)) * gbf);
        }
    }
    if (3 * km - 1 <= b.rc_o - 2) {
        int n_zero = 0;
        for (int i = 0; i < km; ++i) {
            const int f0 = f0_list[i];
            n_zero +=
                (b.av[f0] < 1 ? 1 : 0) + (b.av[f0 + 1] < 1 ? 1 : 0) + (b.av[f0 + 2] < 1 ? 1 : 0);
        }
        if (n_zero <= 1) {
            u64 miss_mask = 0ULL;
            float sc_sum = 0.0F;
            for (int wi = 0; wi < km; ++wi) {
                const int wf0 = f0_list[wi];
                for (int wd = 0; wd < 3; ++wd) {
                    const int w_miss = wf0 + wd;
                    if ((n_zero == 1 && b.av[w_miss] >= 1) ||
                        !open_tpl_seq_wait_clean(b.genb_o, wf0, wd)) {
                        continue;
                    }
                    bool ok = true;
                    float lp = 0.0F;
                    for (int i = 0; i < km && ok; ++i) {
                        const int f0 = f0_list[i];
                        for (int d = 0; d < 3; ++d) {
                            const int face = f0 + d;
                            if (face == w_miss) {
                                continue;
                            }
                            if (b.av[face] < 1) {
                                ok = false;
                                break;
                            }
                            lp += b.log_bf[face];
                        }
                    }
                    if (!ok) {
                        continue;
                    }
                    const float gbf = std::exp(lp / static_cast<float>(3 * km - 1));
                    const float wp_safe =
                        std::isfinite(b.wp_34[w_miss]) ? std::max(b.wp_34[w_miss], 0.0F) : 0.0F;
                    const float sc = gbf * (0.15F + 2.0F * wp_safe * b.inv_tot_m2);
                    if (sc > 0.0F && std::isfinite(sc)) {
                        sc_sum += sc;
                        miss_mask |= 1ULL << static_cast<u32>(w_miss);
                    }
                }
            }
            if (miss_mask != 0ULL && sc_sum > 0.0F) {
                ConstructiveFilter f{};
                f.allow_chiitoi = false;
                for (int i = 0; i < km; ++i) {
                    const int f0 = f0_list[i];
                    for (int d = 0; d < 3; ++d) {
                        f.forced_cnt[f0 + d] = 1U;
                    }
                }
                open_tpl_push(
                    b,
                    f,
                    std::pow(0.42F, static_cast<float>(km)) * sc_sum,
                    miss_mask,
                    static_cast<u8>(3 * km - 1)
                );
            }
        }
    }
}

inline void add_open_ittsuu_and_sanshoku_chi_cands(
    OpenTplBuilder& b,
    const OpenYakuMeta& oy
) noexcept {
    if (b.rc_o < 4) {
        return;
    }
    // T8a / T8b: Ittsuu(s) (Pure Straight).
    for (int s = 0; s < 3; ++s) {
        int f0_list[3] = {};
        int km = 0;
        for (int blk = 0; blk <= 6; blk += 3) {
            if (((oy.open_chow_mask >> static_cast<u32>(9 * s + blk)) & 1U) == 0U) {
                f0_list[km++] = 9 * s + blk;
            }
        }
        if (km > 0) {
            add_open_seq_set_cands(b, f0_list, km);
        }
    }
    // T9a / T9b: Sanshoku-Chi(r) (1 <= |need_s| <= 3; km == 3 requires rc_o >= 10).
    if (oy.open_chow_mask != 0U || b.rc_o >= 10) {
        for (int r = 0; r < 7; ++r) {
            int f0_list[3] = {};
            int km = 0;
            for (int s = 0; s < 3; ++s) {
                if (((oy.open_chow_mask >> static_cast<u32>(9 * s + r)) & 1U) == 0U) {
                    f0_list[km++] = 9 * s + r;
                }
            }
            if (km >= 1 && (km <= 2 || b.rc_o >= 10)) {
                add_open_seq_set_cands(b, f0_list, km);
            }
        }
    }
}

inline void add_open_sanshoku_pon_cands(OpenTplBuilder& b, const OpenYakuMeta& oy) noexcept {
    if (b.rc_o < 4 || (oy.open_pung_mask == 0U && b.rc_o < 10)) {
        return;
    }
    for (int r = 0; r < 9; ++r) {
        int miss_s[3] = {};
        int km = 0;
        for (int s = 0; s < 3; ++s) {
            if (((oy.open_pung_mask >> static_cast<u32>(9 * s + r)) & 1U) == 0U) {
                miss_s[km++] = s;
            }
        }
        if (km < 1 || (km == 3 && b.rc_o < 10)) {
            continue;
        }
        if (3 * km <= b.rc_o - 1) {
            bool ok = true;
            float lp = 0.0F;
            ConstructiveFilter f{};
            f.allow_chiitoi = false;
            for (int i = 0; i < km; ++i) {
                const int face = 9 * miss_s[i] + r;
                if (b.av[face] < 3) {
                    ok = false;
                    break;
                }
                f.forced_cnt[face] = 3U;
                lp += b.log_bf[face];
            }
            if (ok) {
                const float gbf = std::exp(lp / static_cast<float>(km));
                open_tpl_push(b, f, std::pow(0.40F, static_cast<float>(km)) * gbf);
            }
        }
        if (3 * km - 1 <= b.rc_o - 2 && b.n_nf_av2 >= 2) {
            int n_lt3 = 0;
            for (int i = 0; i < km; ++i) {
                if (b.av[9 * miss_s[i] + r] < 3) {
                    ++n_lt3;
                }
            }
            if (n_lt3 <= 1) {
                u64 miss_mask = 0ULL;
                float sc_sum = 0.0F;
                for (int wi = 0; wi < km; ++wi) {
                    const int w_miss = 9 * miss_s[wi] + r;
                    if ((n_lt3 == 1 && b.av[w_miss] >= 3) ||
                        ((b.genb_o >> static_cast<u32>(w_miss)) & 1ULL) != 0ULL ||
                        b.av[w_miss] < 2) {
                        continue;
                    }
                    bool ok = true;
                    float lp = b.log_bf[w_miss];
                    for (int i = 0; i < km; ++i) {
                        if (i == wi) {
                            continue;
                        }
                        const int face = 9 * miss_s[i] + r;
                        if (b.av[face] < 3) {
                            ok = false;
                            break;
                        }
                        lp += b.log_bf[face];
                    }
                    if (!ok) {
                        continue;
                    }
                    const float gbf = std::exp(lp / static_cast<float>(km));
                    const float wp_safe =
                        std::isfinite(b.wp_34[w_miss]) ? std::max(b.wp_34[w_miss], 0.0F) : 0.0F;
                    const float sc = gbf * (0.15F + 2.0F * wp_safe * b.inv_tot_m2);
                    if (sc > 0.0F && std::isfinite(sc)) {
                        sc_sum += sc;
                        miss_mask |= 1ULL << static_cast<u32>(w_miss);
                    }
                }
                if (miss_mask != 0ULL && sc_sum > 0.0F) {
                    ConstructiveFilter f{};
                    f.allow_chiitoi = false;
                    for (int i = 0; i < km; ++i) {
                        f.forced_cnt[9 * miss_s[i] + r] = 3U;
                    }
                    open_tpl_push(
                        b,
                        f,
                        std::pow(0.38F, static_cast<float>(km)) * sc_sum,
                        miss_mask,
                        1U
                    );
                }
            }
        }
    }
}

inline int open_tpl_sample_miss_face(
    const OpenTplBuilder& b,
    OpenTplCand& c,
    float& tot_w,
    u64& rng
) noexcept {
    if ((c.miss_mask & (c.miss_mask - 1ULL)) == 0ULL) {
        const int w_miss = std::countr_zero(c.miss_mask);
        c.miss_mask = 0ULL;
        tot_w = std::max(0.0F, tot_w - c.weight);
        c.weight = 0.0F;
        return w_miss;
    }
    int faces[9] = {};
    float rel_w[9] = {};
    int n_opt = 0;
    float rel_sum = 0.0F;
    const float inv_denom = (c.miss_denom > 1U) ? (-1.0F / static_cast<float>(c.miss_denom)) : 0.0F;
    for (u64 m = c.miss_mask; m != 0ULL && n_opt < 9; m &= m - 1ULL) {
        const int f = std::countr_zero(m);
        const float wp_safe = std::isfinite(b.wp_34[f]) ? std::max(b.wp_34[f], 0.0F) : 0.0F;
        const float w2 = wp_safe * b.inv_tot_m2;
        const float g_rel = (c.miss_denom > 1U) ? std::exp(b.log_bf[f] * inv_denom) : 1.0F;
        const float rw = g_rel * (0.15F + 2.0F * w2);
        faces[n_opt] = f;
        rel_w[n_opt] = rw;
        rel_sum += rw;
        ++n_opt;
    }
    const int oi =
        (n_opt > 0 && rel_sum > 1.0e-12F) ? constructive_pick_idx(rel_w, n_opt, rel_sum, rng) : -1;
    if (oi < 0) {
        c.miss_mask = 0ULL;
        tot_w = std::max(0.0F, tot_w - c.weight);
        c.weight = 0.0F;
        return -1;
    }
    const int w_miss = faces[oi];
    c.miss_mask &= ~(1ULL << static_cast<u32>(w_miss));
    const float rem_frac =
        (c.miss_mask == 0ULL) ? 0.0F : std::max(0.0F, (rel_sum - rel_w[oi]) / rel_sum);
    const float new_w = c.weight * rem_frac;
    const float rm_w = c.weight - new_w;
    c.weight = new_w;
    tot_w = std::max(0.0F, tot_w - rm_w);
    return w_miss;
}

inline bool open_tpl_pick_next_cand(
    OpenTplBuilder& b,
    float& tot_w,
    u64& rng,
    ConstructiveFilter& out_flt
) noexcept {
    float u = rng_u01(rng) * tot_w;
    int pk = -1;
    for (int i = 0; i < b.n_cands; ++i) {
        if (b.cands[i].weight > 0.0F) {
            pk = i;
            if ((u -= b.cands[i].weight) <= 0.0F) {
                break;
            }
        }
    }
    if (pk < 0) {
        return false;
    }
    OpenTplCand& c = b.cands[pk];
    if (c.miss_mask == 0ULL) {
        out_flt = c.flt;
        tot_w = std::max(0.0F, tot_w - c.weight);
        c.weight = 0.0F;
        return true;
    }
    const int w_miss = open_tpl_sample_miss_face(b, c, tot_w, rng);
    if (w_miss < 0 || w_miss >= 34 || c.flt.forced_cnt[w_miss] == 0U) {
        return false;
    }
    out_flt = c.flt;
    --out_flt.forced_cnt[w_miss];
    out_flt.wait_yaku_mask = 1ULL << static_cast<u32>(w_miss);
    return true;
}

// 10-template open-hand + Dama constructive tenpai sampler (zero heap allocs).
// Covers Case 0 (guaranteed yaku), concealed Dama (unrestricted + template fallback), and
// open non-guaranteed Templates T1..T10 (Tanyao, Chinitsu, Honitsu, Toitoi, Junchan, Chanta,
// HiddenYakuhai/Atodzuke, Ittsuu/Atodzuke, Sanshoku-Chi/Atodzuke, Sanshoku-Pon/Atodzuke).
inline bool sample_open_yaku_constructive_tenpai(
    const Tables* tb_opt,
    const State& root,
    const RuleConfig& rules,
    int opp_abs,
    const OpenYakuMeta& oy,
    int rc_o,
    u64 genb_o,
    const float wb1_o[37],
    const float wp_34[34],
    int ru[37],
    u8 w4_o[37],
    u64& rng,
    int& out_wf,
    const OpenTplHoistCtx* hoist_opt = nullptr
) noexcept {
    if (tb_opt == nullptr || rc_o <= 0 || rc_o > 13 || (rc_o % 3) != 1) {
        return false;
    }
    const float* root_bf = (hoist_opt != nullptr && hoist_opt->ru_matches_root &&
                            hoist_opt->b1_cache != nullptr && hoist_opt->b1_cache->valid)
        ? hoist_opt->b1_cache->bf
        : nullptr;
    if (oy.guaranteed_yaku) {
        ConstructiveFilter flt{};
        flt.allow_chiitoi = oy.is_concealed;
        return sample_constructive_tenpai_hand(
            tb_opt,
            rc_o,
            genb_o,
            wb1_o,
            wp_34,
            ru,
            w4_o,
            rng,
            out_wf,
            flt,
            &root,
            &rules,
            opp_abs,
            false,
            root_bf
        );
    }
    // Unrestricted concealed Dama applies only to rc_o == 13 (concealed 1-Ankan cannot Pinfu/Chiitoi).
    if (oy.is_concealed && rc_o == 13) {
        ConstructiveFilter flt{};
        flt.allow_chiitoi = true;
        if (sample_constructive_tenpai_hand(
                tb_opt,
                rc_o,
                genb_o,
                wb1_o,
                wp_34,
                ru,
                w4_o,
                rng,
                out_wf,
                flt,
                &root,
                &rules,
                opp_abs,
                true,
                root_bf
            )) {
            return true;
        }
    }

    OpenTplBuilder b{};
    if (!init_open_tpl_builder(b, rc_o, genb_o, wb1_o, wp_34, ru, hoist_opt)) {
        return false;
    }
    add_open_mask_cands(b, oy);
    add_open_yakuhai_cands(b, oy);
    add_open_ittsuu_and_sanshoku_chi_cands(b, oy);
    add_open_sanshoku_pon_cands(b, oy);

    float tot_w = 0.0F;
    int tot_opts = 0;
    for (int i = 0; i < b.n_cands; ++i) {
        tot_w += b.cands[i].weight;
        tot_opts += (b.cands[i].miss_mask != 0ULL) ? std::popcount(b.cands[i].miss_mask) : 1;
    }
    const int max_tries = std::min(4, tot_opts);
    for (int tr = 0; tr < max_tries && tot_w > 1.0e-12F; ++tr) {
        ConstructiveFilter flt{};
        if (!open_tpl_pick_next_cand(b, tot_w, rng, flt)) {
            break;
        }
        if (sample_constructive_tenpai_hand(
                tb_opt,
                rc_o,
                genb_o,
                wb1_o,
                wp_34,
                ru,
                w4_o,
                rng,
                out_wf,
                flt,
                &root,
                &rules,
                opp_abs,
                true,
                b.bf
            )) {
            return true;
        }
    }
    return false;
}

inline void sample_one_conserved_world_raw(
    const BeliefGameMeta& meta,
    const float* b1_4x37,
    const float* b2_3x34,
    u64 seed,
    int kw,
    bool is_def,
    float def_inv_t,
    float b2_logit_bias,
    u8 w4[4][37],
    i8* sampled_waits_3_opt = nullptr,
    const Tables* tables_opt = nullptr,
    bool constructive_tenpai = false,
    bool b2_is_nwm = false,
    const State* root_opt = nullptr,
    const RuleConfig* rules_opt = nullptr,
    u8* out_constructed_mask = nullptr
) noexcept {
    u64 rng =
        splitmix64(splitmix64(seed) ^ splitmix64(static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL));
    const float inv_t = is_def ? def_inv_t : 1.0F;
    const bool pow_b1 = is_def && (inv_t != 1.0F);
    const bool use_hoisted_b1 = (!is_def && b1_4x37 != nullptr && meta.has_hoisted_log_b1);
    const bool use_hoisted_b2 =
        (b2_3x34 != nullptr && meta.has_hoisted_b2_cal &&
         meta.hoisted_b2_logit_bias == b2_logit_bias && meta.hoisted_b2_is_nwm == b2_is_nwm);
    int ru[37], rc[4];
    std::memcpy(ru, meta.unseen_37, sizeof(ru));
    std::memcpy(rc, meta.zone_sz, sizeof(rc));
    std::memset(w4, 0, 148U);
    float wb1[4][37];
    if (use_hoisted_b1) {
        std::memcpy(wb1, meta.wb1_base, sizeof(wb1));
    } else {
        for (int z = 0; z < 4; ++z) {
            if (b1_4x37 == nullptr) {
                for (int t = 0; t < 37; ++t) {
                    wb1[z][t] = 1.0F;
                }
            } else {
                const float* b1_row = b1_4x37 + static_cast<std::size_t>(z) * 37U;
                if (!pow_b1) {
                    for (int t = 0; t < 37; ++t) {
                        wb1[z][t] =
                            std::isfinite(b1_row[t]) ? std::max(b1_row[t], 1.0e-12F) : 1.0e-6F;
                    }
                } else {
                    for (int t = 0; t < 37; ++t) {
                        const float p_safe =
                            std::isfinite(b1_row[t]) ? std::max(b1_row[t], 1.0e-12F) : 1.0e-6F;
                        const float pv = std::pow(p_safe, inv_t);
                        wb1[z][t] = (std::isfinite(pv) && pv > 1.0e-12F) ? pv : 1.0e-12F;
                    }
                }
            }
        }
    }
    bool ru_dirty = false;
    u8 constructed_mask = 0U;
    auto take_f = [&](int z, int f) {
        const int rf = red_slot(f), cb = ru[f], cr = (rf >= 0) ? ru[rf] : 0;
        if (rc[z] <= 0 || cb + cr <= 0) {
            return;
        }
        const float wb_p = static_cast<float>(cb) * wb1[z][f];
        const float wr_p = (rf >= 0) ? (static_cast<float>(cr) * wb1[z][rf]) : 0.0F;
        const float wtot = wb_p + wr_p;
        const int t =
            (cr > 0 &&
             (cb == 0 ||
              ((std::isfinite(wtot) && wtot > 0.0F)
                   ? (rng_u01(rng) * wtot < wr_p)
                   : (rng_u01(rng) * static_cast<float>(cb + cr) < static_cast<float>(cr)))))
            ? rf
            : f;
        --ru[t];
        --rc[z];
        ++w4[z][t];
        ru_dirty = true;
    };
    int zord[3] = {0, 1, 2};
    for (int i = 2; i > 0; --i) {
        rng = splitmix64(rng);
        std::swap(zord[i], zord[static_cast<int>(rng % static_cast<u64>(i + 1))]);
    }
    for (int o : zord) {
        const bool is_r = ((meta.riichi_mask >> o) & 1) != 0;
        if (!is_r && b2_3x34 == nullptr) {
            continue;
        }
        float b2_cal_local[34] = {};
        const float* b2_cal_ptr = b2_cal_local;
        float p_b2_tenpai = 0.0F;
        if (b2_3x34 != nullptr) {
            if (use_hoisted_b2) {
                b2_cal_ptr = meta.b2_cal[o];
                p_b2_tenpai = meta.p_b2_tenpai[o];
            } else {
                p_b2_tenpai = compute_b2_cal_row(
                    b2_3x34 + static_cast<std::size_t>(o) * 34U,
                    b2_logit_bias,
                    b2_cal_local,
                    b2_is_nwm
                );
            }
        }
        if (!is_r) {
            float p_tenpai_eff = 0.0F;
            if (b2_is_nwm) {
                p_tenpai_eff = is_def ? std::min(0.95F, 1.25F * p_b2_tenpai) : p_b2_tenpai;
            } else {
                const int m = clamp_int(meta.opp_melds[o], 0, 4);
                if (m < 1 && p_b2_tenpai < 0.08F) {
                    continue;
                }
                p_tenpai_eff =
                    compute_non_riichi_tenpai_prob(m, meta.opp_disc_cnt[o], p_b2_tenpai, is_def);
            }
            if (non_riichi_tenpai_u01(seed, kw, o) >= p_tenpai_eff) {
                continue;
            }
        }
        float wp_local[34] = {};
        const float* wp_ptr = wp_local;
        float wsum = 0.0F;
        int first_ok = -1;
        if (!is_def && use_hoisted_b2) {
            wp_ptr = meta.wp_base[o];
            wsum = meta.wp_base_sum[o];
            first_ok = meta.wp_first_ok[o];
        } else {
            for (int f = 0; f < 34; ++f) {
                if (((meta.genb[o] >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                    first_ok = (first_ok < 0) ? f : first_ok;
                    const float raw_w = (b2_3x34 != nullptr) ? b2_cal_ptr[f] : 1.0F;
                    wp_local[f] = is_def ? (pow_b1 ? std::pow(std::max(raw_w, 1.0e-5F), inv_t)
                                                   : std::max(raw_w, 1.0e-5F))
                                         : raw_w;
                    wsum += wp_local[f];
                }
            }
        }
        // Constructive direct tenpai: Riichi seats use unrestricted constructive tenpai; non-Riichi
        // open/Dama seats use 10-template yaku-aware constructive tenpai when root/rules/tables are
        // available, falling back seamlessly to Sinkhorn + refine_non_riichi_shanten_swar.
        if (constructive_tenpai && is_r) {
            const float* pre_bf = (use_hoisted_b1 && !ru_dirty && meta.open_tpl_cache[o].valid)
                ? meta.open_tpl_cache[o].bf
                : nullptr;
            int cwf = -1;
            if (sample_constructive_tenpai_hand(
                    tables_opt,
                    rc[o],
                    meta.genb[o],
                    wb1[o],
                    wp_ptr,
                    ru,
                    w4[o],
                    rng,
                    cwf,
                    ConstructiveFilter{},
                    nullptr,
                    nullptr,
                    -1,
                    false,
                    pre_bf
                )) {
                rc[o] = 0;
                ru_dirty = true;
                if (tables_opt != nullptr) {
                    constructed_mask |= static_cast<u8>(1U << static_cast<u32>(o));
                }
                if (sampled_waits_3_opt != nullptr) {
                    sampled_waits_3_opt[o] = static_cast<i8>(cwf);
                }
                continue;
            }
        } else if (
            constructive_tenpai && !is_r && tables_opt != nullptr && root_opt != nullptr &&
            rules_opt != nullptr
        ) {
            const int opp_abs = (static_cast<int>(root_opt->current_player) + 1 + o) & 3;
            OpenTplHoistCtx hoist_ctx{};
            const OpenTplHoistCtx* hoist_ptr = nullptr;
            if (use_hoisted_b1 || (!is_def && use_hoisted_b2)) {
                if (use_hoisted_b1) {
                    hoist_ctx.b1_cache = &meta.open_tpl_cache[o];
                    hoist_ctx.unseen_av34 = meta.unseen_av34;
                    hoist_ctx.unseen_n_av3 = meta.unseen_n_av3;
                    hoist_ctx.ru_matches_root = !ru_dirty;
                }
                if (!is_def && use_hoisted_b2) {
                    hoist_ctx.inv_tot_m2 = meta.open_inv_tot_m2[o];
                }
                hoist_ptr = &hoist_ctx;
            }
            int cwf = -1;
            if (sample_open_yaku_constructive_tenpai(
                    tables_opt,
                    *root_opt,
                    *rules_opt,
                    opp_abs,
                    meta.opp_yaku[o],
                    rc[o],
                    meta.genb[o],
                    wb1[o],
                    wp_ptr,
                    ru,
                    w4[o],
                    rng,
                    cwf,
                    hoist_ptr
                )) {
                rc[o] = 0;
                ru_dirty = true;
                constructed_mask |= static_cast<u8>(1U << static_cast<u32>(o));
                if (sampled_waits_3_opt != nullptr) {
                    sampled_waits_3_opt[o] = static_cast<i8>(cwf);
                }
                continue;
            }
        }
        int wf = is_r ? first_ok : -1;
        if (wsum > 1.0e-8F) {
            float u = rng_u01(rng) * wsum;
            for (int f = 0; f < 34; ++f) {
                if (wp_ptr[f] > 0.0F) {
                    wf = f;
                    if ((u -= wp_ptr[f]) <= 0.0F) {
                        break;
                    }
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
            auto wb1_face = [&](int z, int f) noexcept -> float {
                const int rf = red_slot(f);
                if (rf >= 0) {
                    const int cb = ru[f];
                    const int cr = ru[rf];
                    if (cb + cr > 0) {
                        return (static_cast<float>(cb) * wb1[z][f] +
                                static_cast<float>(cr) * wb1[z][rf]) /
                            static_cast<float>(cb + cr);
                    }
                }
                return wb1[z][f];
            };
            auto add = [&](int a, int b) {
                if ((a == b) ? (av(a) >= 2) : (av(a) >= 1 && av(b) >= 1)) {
                    c1[nc] = a;
                    c2[nc] = b;
                    cs[nc] = wb1_face(o, a) * wb1_face(o, b);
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
                if (const int rf = red_slot(wf - 1); rf >= 0) {
                    wb1[o][rf] *= 1.8F;
                }
            }
            if (rk <= 7) {
                wb1[o][wf + 1] *= 1.8F;
                if (const int rf = red_slot(wf + 1); rf >= 0) {
                    wb1[o][rf] *= 1.8F;
                }
            }
        } else if (rc[o] >= 1 && av(wf) >= 1) {
            take_f(o, wf);
            if (wf >= 27) {
                wb1[o][wf] *= 2.0F;
            }
        }
    }
    if (out_constructed_mask != nullptr) {
        *out_constructed_mask = constructed_mask;
    }
    if (rc[0] <= 0 && rc[1] <= 0 && rc[2] <= 0) {
        int ru_tot = 0;
        for (int t = 0; t < 37; ++t) {
            ru_tot += (ru[t] > 0) ? ru[t] : 0;
        }
        if (rc[3] >= ru_tot) {
            for (int t = 0; t < 37; ++t) {
                if (ru[t] > 0) {
                    w4[3][t] = static_cast<u8>(static_cast<int>(w4[3][t]) + ru[t]);
                }
            }
            return;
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
    const RuleConfig& rules = RuleConfig::tenhou_houou(),
    bool enable_non_riichi_shanten_match = true,
    float b2_logit_bias = 0.0F,
    bool constructive_tenpai = false,
    bool b2_is_nwm = false
) {
    if (K < 0) {
        throw std::invalid_argument("sample_conserved_worlds_b1_b2: K must be >= 0");
    }
    SampledWorldsResult out{};
    out.K = K;
    out.worlds_4x37.assign(static_cast<std::size_t>(K) * 148U, 0U);
    out.world_valid.assign(static_cast<std::size_t>(K), 1U);
    out.sampled_waits.assign(static_cast<std::size_t>(K) * 3U, static_cast<i8>(-1));
    belief_detail::BeliefGameMeta meta{};
    belief_detail::build_belief_game_meta(state, rules, nullptr, nullptr, meta);
    if (K > 0) {
        belief_detail::hoist_belief_game_meta_caches(
            meta,
            b1_4x37,
            b2_3x34,
            b2_logit_bias,
            b2_is_nwm
        );
    }
    std::memcpy(out.unseen_37, meta.unseen_37, sizeof(out.unseen_37));
    std::memcpy(out.zone_sz, meta.zone_sz, sizeof(out.zone_sz));
    out.riichi_mask = meta.riichi_mask;
    const int def_n = (defensive_count < 0)
        ? ((K >= 4)
               ? clamp_int(static_cast<int>(std::lround(static_cast<float>(K) * 0.15F)), 1, K - 1)
               : 0)
        : clamp_int(defensive_count, 0, K);
    const float def_inv_t = 1.0F / std::max(defensive_temp, 1.0e-3F);
    const u8 rmask_u8 = static_cast<u8>(meta.riichi_mask & 7);

    for (int kw = 0; kw < K; ++kw) {
        const bool is_def = (kw >= K - def_n);
        u8 w4[4][37] = {};
        u8 constructed_mask = 0U;
        belief_detail::sample_one_conserved_world_raw(
            meta,
            b1_4x37,
            b2_3x34,
            seed,
            kw,
            is_def,
            def_inv_t,
            b2_logit_bias,
            w4,
            out.sampled_waits.data() + static_cast<std::size_t>(kw) * 3U,
            &tables,
            constructive_tenpai,
            b2_is_nwm,
            &state,
            &rules,
            &constructed_mask
        );
        const bool all_riichi_constructed =
            (rmask_u8 == 0U) || ((constructed_mask & rmask_u8) == rmask_u8);
        if (all_riichi_constructed) {
            out.world_valid[static_cast<std::size_t>(kw)] = 1U;
        } else {
            u8 mutated_opp_mask = 0U;
            out.world_valid[static_cast<std::size_t>(kw)] = belief_detail::repair_riichi_world_swar(
                                                                tables,
                                                                w4,
                                                                meta.riichi_mask,
                                                                meta.genb,
                                                                seed,
                                                                kw,
                                                                b1_4x37,
                                                                b2_3x34,
                                                                0.35F,
                                                                0.65F,
                                                                b2_logit_bias,
                                                                b2_is_nwm,
                                                                &mutated_opp_mask
                                                            )
                ? 1U
                : 0U;
            constructed_mask &= static_cast<u8>(~mutated_opp_mask);
        }
        if (enable_non_riichi_shanten_match) {
            belief_detail::refine_non_riichi_shanten_swar(
                tables,
                w4,
                meta,
                b1_4x37,
                b2_3x34,
                seed,
                kw,
                is_def,
                b2_logit_bias,
                &state,
                &rules,
                b2_is_nwm,
                constructed_mask
            );
        }
        std::memcpy(out.worlds_4x37.data() + static_cast<std::size_t>(kw) * 148U, w4, 148U);
    }
    return out;
}

inline bool inject_world_into_state_cpu(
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
        u64 rmask = 0ULL;
        for (int i = 0; i < std::min<int>(s.players.discard_counts[opp], kMaxRiverTiles); ++i) {
            const u16 e = s.players.river[opp][i];
            if (e != kEmptyRiver) {
                rmask |=
                    1ULL << static_cast<u32>(to_tile_type(static_cast<int>(e & kRiverTileMask)));
            }
        }
        belief_detail::for_each_river_overflow_discard(s, opp, [&](int t, bool /*claimed*/) {
            rmask |= 1ULL << static_cast<u32>(to_tile_type(t));
        });
        const u64 pr_disc = belief_detail::compute_opp_pass_furiten_mask(s, opp);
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
    // Scrub hidden Double-Ron decisions & pre-computed Ron payouts/ura-dora across all 4 seats.
    for (int p = 0; p < kPlayers; ++p) {
        s.pending_winners[p] = false;
        s.pending_rewards[p] = 0.0F;
    }

    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += s.players.n_kan[p];
    }
    tot_kan = std::min(tot_kan, kMaxKansPerRound);
    const int n_kan_doras = static_cast<int>(s.round.n_kan_doras);
    const int n_ind = revealed_omote_dora_count(n_kan_doras, rules.enable_kan_dora);
    const int next_ix = clamp_int(s.round.next_deck_ix, -1, kPhysicalTiles - 1);
    const bool psq = (s.round.per_seat_queues != 0U);
    const int hi_c = psq ? kFirstDrawIndex : next_ix;
    int slots[kPhysicalTiles], n_sl = 0;
    bool uix_in_slots[kMaxDoraIndicators] = {};
    for (int d = 0; d <= hi_c; ++d) {
        const bool drn =
            psq && d >= kDeadWallTiles && static_cast<u8>(s.round.deck[d]) == kDrawnDeckSentinel;
        if (!drn && deck_slot_is_unseen(d, hi_c, n_kan_doras, tot_kan, rules.enable_kan_dora)) {
            if ((d & 1) == 0 && d < kFirstDoraIndicatorIndex) {
                const int ui = (kFirstDoraIndicatorIndex - 1 - d) >> 1;
                if (ui >= 0 && ui < n_ind && ui < kMaxDoraIndicators) {
                    uix_in_slots[ui] = true;
                }
            }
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
    // Scrub every unwritten unseen slot so true root.round.deck tiles can never survive.
    for (int i = wr; i < n_sl; ++i) {
        s.round.deck[slots[i]] = static_cast<i8>(-1);
    }
    const bool wall_complete = (wr == n_sl);
    WallRng rng = wall_rng_init(wall_seed, 0U);
    for (int i = wr - 1; i > 0; --i) {
        std::swap(
            s.round.deck[slots[i]],
            s.round.deck[slots[rng_below(rng, static_cast<u32>(i + 1))]]
        );
    }
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int uix = kFirstDoraIndicatorIndex - 1 - 2 * i;
        s.round.ura_dora_indicators[i] =
            (wall_complete && i < n_ind && rules.enable_ura_dora && uix >= 0 && uix_in_slots[i])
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
    if (!has_tgt || last_p < 0 || last_p >= kPlayers) {
        return wall_complete;
    }
    const int dist_h = (hero - last_p + 4) & 3, left_p = (last_p + 1) & 3, tt = to_tile_type(tgt);
    const bool h_ron = s.legal_action_mask[kActionRon] != 0U;
    const bool h_pon = s.legal_action_mask[kActionPon] || s.legal_action_mask[kActionPonRed] ||
        s.legal_action_mask[kActionOpenKan];
    const bool special_abort_block = rules.enable_special_abortive_draw &&
        (mahcu::is_four_wind_draw(s) || mahcu::is_four_kan_draw(s));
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
        if (opp == last_p) {
            continue;
        }
        bool ank_ok = true;
        if (is_ankan) {
            u8 h34[34];
            belief_detail::fold34(w4x37 + static_cast<std::size_t>(rel - 1) * 37U, h34);
            ank_ok = rules.enable_kokushi_ankan_chankan && s.players.meld_counts[opp] == 0 &&
                ((belief_detail::kokushi_mask(h34) >> static_cast<u32>(tt)) & 1ULL) != 0ULL;
        }
        const bool ron_open = h_ron && (((opp - last_p + 4) & 3) > dist_h);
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
        if (!kan_decl && !s.round.is_haitei && !live_wall_is_empty(s) && !special_abort_block &&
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
    if (!kan_decl && !live_wall_is_empty(s)) {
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
    } else if (kan_decl && tot_kan < kMaxKansPerRound) {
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
    return wall_complete;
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
        u64 yak_m[3] = {};
        i32 p100[3][34] = {}, p100r[3][3] = {}, yak_fan[3][34] = {};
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
                if (yak) {
                    yak_m[o] |= 1ULL << static_cast<u32>(t);
                    yak_fan[o][t] = fan;
                }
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
                const int score_pts = (red5 && sr >= 0 ? p100r[o][sr] : p100[o][t]) * 100;
                const int hb_pts = (first || rules.multi_ron_all_honba) ? hb * 300 : 0;
                const int kyo_pts = first ? kyo * 1000 : 0;
                const bool is_yak = ((yak_m[o] & bit) != 0ULL);
                tot += belief_detail::apply_analytical_ron_payment(
                    st,
                    rules,
                    op,
                    hero,
                    dlr,
                    score_pts,
                    hb_pts,
                    kyo_pts,
                    is_yak,
                    is_yak ? yak_fan[o][t] : 0,
                    sc
                );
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

struct FlatBootLayout {
    int bsz = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;
    SliceU32 tok_pub_u16;
    SliceU32 tok_meta_u16;
    SliceU32 priv_extra_u16;
    SliceU32 tok_ext_u16;
    SliceU32 tok_tile_u32;
    SliceU32 ev_u32;
    SliceU32 meta_i32;  // [0..bsz): event_lens, [bsz..2*bsz): rel_hero
    std::size_t total_words = 0;

    [[nodiscard]] std::size_t split_tail_u32() const noexcept {
        return packed_tok_pub ? tok_tile_u32.start : ev_u32.start;
    }
};

inline FlatBootLayout compute_flat_boot_layout(
    int bsz,
    int wire_version = kWireVersionV72,
    bool packed_tok_pub = false
) {
    if (bsz <= 0) {
        throw std::invalid_argument("flat_boot_slices: bsz must be positive");
    }
    const int wv = validate_wire_version(wire_version);
    validate_packed_tok_pub(wv, packed_tok_pub);
    const int max_ev = max_events_for_wire(wv);
    FlatBootLayout L{};
    L.bsz = bsz;
    L.wire_version = wv;
    L.max_events = max_ev;
    L.packed_tok_pub = packed_tok_pub;
    const std::size_t bu = static_cast<std::size_t>(bsz);
    std::size_t cur = 0U;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    if (packed_tok_pub) {
        L.tok_pub_u16 = SliceU32{0U, 0U};
        L.tok_meta_u16 = take(bu * static_cast<std::size_t>(kTokMetaU32Words));
    } else {
        L.tok_pub_u16 = take(bu * 39U * 64U);
        L.tok_meta_u16 = SliceU32{0U, 0U};
    }
    L.priv_extra_u16 = take(bu * 39U * 8U);
    if (wire_has_tok_ext(wv)) {
        L.tok_ext_u16 = take(bu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
    } else {
        L.tok_ext_u16 = SliceU32{cur, cur};
    }
    if (packed_tok_pub) {
        L.tok_tile_u32 = take(bu * static_cast<std::size_t>(kTokTileU32Words));
    } else {
        L.tok_tile_u32 = SliceU32{cur, cur};
    }
    L.ev_u32 = take(bu * static_cast<std::size_t>(max_ev));
    L.meta_i32 = take(2U * bu);
    L.total_words = cur;
    return L;
}

struct FlatBootBuffer {
    FlatBootLayout layout{};
    AlignedSlab<u32> flat_u32;

    void init(int bsz, int wire_version = kWireVersionV72, bool packed_tok_pub = false) {
        layout = compute_flat_boot_layout(bsz, wire_version, packed_tok_pub);
        flat_u32.allocate(layout.total_words);
    }
};

struct SearchSlotBank {
    int capacity = 512, active_pub_bucket = 512, n_lanes = 0, n_active = 0, priv_dirty_lanes = 0;
    int n_compacted = 0;
    int n_roots = 0;
    bool compact_mode = false;
    bool packed_tok_pub = false;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    std::vector<State> states;
    std::vector<u64> seeds;
    std::vector<u32> deals;
    std::vector<int> work_gids;
    std::vector<i32> root_active_cnt;
    std::vector<u8> root_done_emitted;
    std::vector<i32> newly_done_roots;
    FlatPartBuffer flat_pub;
    FlatPartBuffer* cur_pub_buf = nullptr;
    std::vector<std::unique_ptr<FlatPartBuffer>> bucket_pub_cache;
    std::vector<std::unique_ptr<FlatBootBuffer>> bucket_boot_cache;
    AlignedSlab<u16> tok_pub_u16, tok_meta_u16, priv_extra_u16, tok_ext_u16, cand_feat_u16;
    AlignedSlab<u32> tok_tile_u32, events_u32;
    AlignedSlab<i8> desc_bk;
    AlignedSlab<i32> event_lens, legal_counts, cand_action_id_bk, root_seat, actor_seat;
    AlignedSlab<i32> max_ply, ply_done, scratch_act_ids, active_orig_idx, lane_root_local;
    AlignedSlab<u8> active, latched, latched_term;
    AlignedSlab<float> leaf_util, leaf_util4, leaf_rank4;

    void bind_pub_layout(int eff_bucket) {
        if (eff_bucket <= 0 || eff_bucket > capacity) {
            throw std::out_of_range("SearchSlotBank::bind_pub_layout: bucket out of range");
        }
        active_pub_bucket = eff_bucket;
        cur_pub_buf = &flat_pub;
        compact_mode = false;
        flat_pub.layout = compute_flat_part_layout(eff_bucket, 0, wire_version, packed_tok_pub);
        const auto& L = flat_pub.layout;
        const auto bu = static_cast<std::size_t>(eff_bucket);
        const auto evu = static_cast<std::size_t>(max_events);
        u32* base = flat_pub.flat_u32.ptr;
        if (packed_tok_pub) {
            tok_pub_u16.reset();
            tok_meta_u16.alias(
                flat_pub.flat_u32.owner,
                reinterpret_cast<u16*>(base + L.maj_tok_meta_u16.start),
                bu * static_cast<std::size_t>(kTokMetaU16Elems)
            );
            tok_tile_u32.alias(
                flat_pub.flat_u32.owner,
                base + L.maj_tok_tile_u32.start,
                bu * static_cast<std::size_t>(kTokTileU32Words)
            );
        } else {
            tok_meta_u16.reset();
            tok_tile_u32.reset();
            tok_pub_u16.alias(
                flat_pub.flat_u32.owner,
                reinterpret_cast<u16*>(base + L.maj_tok_u16.start),
                bu * 39U * 128U
            );
        }
        const bool has_ext = wire_has_tok_ext(wire_version);
        const bool has_cf = wire_has_cand_feat(wire_version);
        if (has_ext) {
            tok_ext_u16.alias(
                flat_pub.flat_u32.owner,
                reinterpret_cast<u16*>(base + L.maj_tok_ext_u16.start),
                bu * static_cast<std::size_t>(kTpuTokExtFloatsV73)
            );
        } else {
            tok_ext_u16.reset();
        }
        if (has_cf) {
            cand_feat_u16.alias(
                flat_pub.flat_u32.owner,
                reinterpret_cast<u16*>(base + L.maj_cand_feat_u16.start),
                bu * static_cast<std::size_t>(kTpuCandFeatFloatsV73)
            );
        } else {
            cand_feat_u16.reset();
        }
        events_u32.alias(flat_pub.flat_u32.owner, base + L.maj_ev_u32.start, bu * evu);
        desc_bk.alias(
            flat_pub.flat_u32.owner,
            reinterpret_cast<i8*>(base + L.maj_desc_bk_i8.start),
            bu * 32U * 16U
        );
        event_lens
            .alias(flat_pub.flat_u32.owner, reinterpret_cast<i32*>(base + L.meta_i32.start), bu);
        legal_counts.alias(
            flat_pub.flat_u32.owner,
            reinterpret_cast<i32*>(base + L.meta_i32.start + bu),
            bu
        );
        auto zero_pad = [&](SliceU32 sl, std::size_t raw_words) noexcept {
            if (sl.start + raw_words < sl.end) {
                std::memset(
                    base + sl.start + raw_words,
                    0,
                    (sl.end - (sl.start + raw_words)) * sizeof(u32)
                );
            }
        };
        if (packed_tok_pub) {
            zero_pad(L.maj_tok_meta_u16, bu * static_cast<std::size_t>(kTokMetaU32Words));
            zero_pad(L.maj_tok_tile_u32, bu * static_cast<std::size_t>(kTokTileU32Words));
        } else {
            zero_pad(L.maj_tok_u16, bu * 39U * 64U);
        }
        if (has_ext) {
            zero_pad(L.maj_tok_ext_u16, bu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
        }
        if (has_cf) {
            zero_pad(
                L.maj_cand_feat_u16,
                bu * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2)
            );
        }
        zero_pad(L.maj_ev_u32, bu * evu);
        zero_pad(L.maj_desc_bk_i8, bu * 32U * 4U);
        zero_pad(L.meta_i32, 2U * bu);
    }

    void init(int cap, int wv = kWireVersionV72, bool packed = false) {
        wire_version = validate_wire_version(wv);
        validate_packed_tok_pub(wire_version, packed);
        packed_tok_pub = packed;
        max_events = max_events_for_wire(wire_version);
        capacity = cap;
        n_lanes = 0;
        n_active = 0;
        n_compacted = 0;
        n_roots = 0;
        compact_mode = false;
        priv_dirty_lanes = 0;
        const auto cu = static_cast<std::size_t>(cap);
        states.resize(cu);
        seeds.assign(cu, 0ULL);
        deals.assign(cu, 0U);
        work_gids.resize(cu);
        root_active_cnt.clear();
        root_done_emitted.clear();
        newly_done_roots.clear();
        flat_pub.init(cap, 0, wire_version, packed_tok_pub);
        bucket_pub_cache.clear();
        bucket_boot_cache.clear();
        bind_pub_layout(cap);
        priv_extra_u16.allocate(cu * 39U * 16U);
        cand_action_id_bk.allocate(cu * 32U);
        root_seat.allocate(cu);
        actor_seat.allocate(cu);
        max_ply.allocate(cu);
        ply_done.allocate(cu);
        scratch_act_ids.allocate(cu);
        active_orig_idx.allocate(cu);
        lane_root_local.allocate(cu);
        std::fill_n(lane_root_local.ptr, cu, -1);
        active.allocate(cu);
        latched.allocate(cu);
        latched_term.allocate(cu);
        leaf_util.allocate(cu);
        leaf_util4.allocate(cu * 4U);
        leaf_rank4.allocate(cu * 4U);
    }

    FlatPartBuffer& get_bucket_pub_buf(int bucket) {
        for (auto& entry : bucket_pub_cache) {
            if (entry->layout.b_maj == bucket && entry->layout.b_min == 0 &&
                entry->layout.wire_version == wire_version &&
                entry->layout.packed_tok_pub == packed_tok_pub) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatPartBuffer>();
        buf->init(bucket, 0, wire_version, packed_tok_pub);
        // flat_u32 is zero-initialized by AlignedSlab::allocate; seed legal_counts[0..bucket) = 1
        // so all padded tail lanes [dirty_maj..bucket) already hold valid all-zero payloads with
        // legal_counts == 1 on first pack and after every shrinking dirty_maj repack.
        auto* lc_d = reinterpret_cast<i32*>(
            buf->flat_u32.ptr + buf->layout.meta_i32.start + static_cast<std::size_t>(bucket)
        );
        std::fill_n(lc_d, static_cast<std::size_t>(bucket), 1);
        buf->dirty_maj = 0;
        FlatPartBuffer& ref = *buf;
        bucket_pub_cache.push_back(std::move(buf));
        return ref;
    }

    FlatBootBuffer& get_bucket_boot_buf(int bucket) {
        for (auto& entry : bucket_boot_cache) {
            if (entry->layout.bsz == bucket && entry->layout.wire_version == wire_version &&
                entry->layout.packed_tok_pub == packed_tok_pub) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatBootBuffer>();
        buf->init(bucket, wire_version, packed_tok_pub);
        FlatBootBuffer& ref = *buf;
        bucket_boot_cache.push_back(std::move(buf));
        return ref;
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

struct Stage2WaveRaggedInput {
    const State* root_states = nullptr;
    int G = 0;
    int K = 0;
    int n_pairs = 0;
    const u8* worlds_g_k_4x37 = nullptr;
    const i32* pair_root_idx = nullptr;
    const i32* pair_cand_actions = nullptr;
    const u8* world_valid_g_k = nullptr;
    const i32* pair_max_ply = nullptr;
    const i32* src_kw_g_k = nullptr;
    const i32* copy_idx_g_k = nullptr;
    u64 wave_seed = 1ULL;
    const float* payoff = kDefaultPayoffPl120;
};

struct StepAndPackResult {
    int n_active = 0;
    int bucket = 0;
    bool is_indexed = false;
    FlatPartBuffer* flat_buf = nullptr;
    const i32* act_ids = nullptr;  // valid for [0..n_active) when is_indexed == true
    int n_newly_done_roots = 0;
};

struct FusedStepGroupResult {
    int n_active[3]{0, 0, 0};
    int slot_bucket[3]{0, 0, 0};
    int n_newly_done_roots[3]{0, 0, 0};
    int fused_bucket = 0;
    bool fused_ok = false;
};

class BeliefSearchPool {
public:
    static constexpr int kMaxSlots = 12;

    BeliefSearchPool(
        const std::string& tables_dir,
        int batch_size = 512,
        int num_threads = 0,
        const RuleConfig& rules = RuleConfig::tenhou_houou(),
        int wire_version = kWireVersionV72,
        int num_slots = 2,
        bool packed_tok_pub = false
    )
        : rules_(rules),
          batch_size_(batch_size > 0 ? batch_size : 512),
          wire_version_(validate_wire_version(wire_version)),
          max_events_(max_events_for_wire(wire_version_)),
          packed_tok_pub_(packed_tok_pub),
          pool_(num_threads > 0 ? num_threads : belief_detail::default_search_threads()) {
        validate_packed_tok_pub(wire_version_, packed_tok_pub_);
        if (num_slots < 1 || num_slots > kMaxSlots) {
            throw std::invalid_argument("BeliefSearchPool: num_slots must be in [1, 12]");
        }
        std::string err;
        if (!load_tables(tables_dir, table_set_, err)) {
            throw std::runtime_error("BeliefSearchPool: failed to load tables: " + err);
        }
        tables_ = table_set_.view;
        ecfg_.rules = rules_;
        ecfg_.fused_riichi = ecfg_.crn_round_wall_key = ecfg_.per_seat_draw_queues = true;
        ecfg_latch_ = ecfg_;
        ecfg_latch_.auto_round_end = false;
        meta_.privq_factorization_a = true;
        cert_rules_ =
            agari_cert_rules_from_rule_config(rules_, ecfg_.round_limit, kTargetScore * 100);
        for (int s = 0; s < num_slots; ++s) {
            slots_.emplace_back();
            slots_.back().init(batch_size_, wire_version_, packed_tok_pub_);
        }
    }

    static constexpr int kStepSerialMaxWork = 48;

    void configure_step_defaults(
        const std::vector<int>& buckets,
        const float payoff[4] = kDefaultPayoffPl120
    ) {
        if (buckets.empty()) {
            throw std::invalid_argument(
                "BeliefSearchPool::configure_step_defaults: buckets must not be empty"
            );
        }
        int prev_b = 0;
        for (const int b : buckets) {
            if (b <= 0) {
                throw std::invalid_argument(
                    "BeliefSearchPool::configure_step_defaults: buckets must be positive"
                );
            }
            if (b <= prev_b) {
                throw std::invalid_argument(
                    "BeliefSearchPool::configure_step_defaults: buckets must be strictly ascending"
                );
            }
            prev_b = b;
        }
        const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
        for (int i = 0; i < 4; ++i) {
            if (!std::isfinite(pf[i])) {
                throw std::invalid_argument(
                    "BeliefSearchPool::configure_step_defaults: payoff must be finite"
                );
            }
        }
        cached_step_buckets_ = buckets;
        std::memcpy(cached_step_payoff_, pf, 4U * sizeof(float));
    }

    [[nodiscard]] const std::vector<int>& cached_step_buckets() const noexcept {
        return cached_step_buckets_;
    }

    [[nodiscard]] const float* cached_step_payoff() const noexcept {
        return cached_step_payoff_;
    }

    [[nodiscard]] int step_chunk_for_work(int n_work) const noexcept {
        return compute_step_chunk(n_work);
    }

    std::vector<i32> pop_finished_roots(int slot) {
        auto& bk = slot_bank(slot);
        std::vector<i32> out;
        out.swap(bk.newly_done_roots);
        return out;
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

    int load_stage2_wave(
        int slot,
        const Stage2WaveInput& in,
        int active_bucket = 0,
        bool auto_step_forced = false
    ) {
        auto& bk = slot_bank(slot);
        if (!in.root_states || !in.worlds_g_k_4x37 || !in.cand_actions_g_m || in.G <= 0 ||
            in.m <= 0 || in.K <= 0 || in.G * in.m * in.K > batch_size_) {
            throw std::invalid_argument("BeliefSearchPool::load_stage2_wave: invalid wave shape");
        }
        const int total = in.G * in.m * in.K;
        int eff_bucket =
            (active_bucket > 0 && active_bucket <= bk.capacity) ? active_bucket : bk.capacity;
        if (eff_bucket < total) {
            eff_bucket = bk.capacity;
        }
        bk.bind_pub_layout(eff_bucket);
        const float* pf = in.payoff ? in.payoff : kDefaultPayoffPl120;
        bk.n_lanes = total;
        bk.n_compacted = total;
        bk.n_roots = in.G;
        bk.root_active_cnt.assign(static_cast<std::size_t>(in.G), 0);
        bk.root_done_emitted.assign(static_cast<std::size_t>(in.G), 0U);
        bk.newly_done_roots.clear();
        for (int i = 0; i < total; ++i) {
            bk.active_orig_idx.ptr[i] = i;
        }
        std::atomic<int> act_cnt{0};
        const int load_chunk = belief_detail::compute_chunk(
            eff_bucket,
            pool_.num_threads(),
            (eff_bucket <= 2048) ? 8 : 16
        );
        pool_.parallel_for_dynamic(eff_bucket, load_chunk, [&](int lo, int hi) {
            int loc = 0;
            for (int lane = lo; lane < hi; ++lane) {
                bk.latched.ptr[lane] = bk.latched_term.ptr[lane] = 0U;
                bk.leaf_util.ptr[lane] = 0.0F;
                bk.max_ply.ptr[lane] = 0;
                bk.ply_done.ptr[lane] = 0;
                std::memset(bk.leaf_util4.ptr + static_cast<std::size_t>(lane) * 4U, 0, 16U);
                std::memset(bk.leaf_rank4.ptr + static_cast<std::size_t>(lane) * 4U, 0, 16U);
                if (lane >= total) {
                    bk.active.ptr[lane] = 0U;
                    bk.root_seat.ptr[lane] = 0;
                    bk.lane_root_local.ptr[lane] = -1;
                    clear_lane_pub(bk, lane);
                    continue;
                }
                const int k = lane % in.K, gm = lane / in.K, ai = gm % in.m, g = gm / in.m;
                const int gk = g * in.K + k, hero = in.root_states[g].current_player & 3;
                const i32 act = in.cand_actions_g_m[g * in.m + ai];
                bk.root_seat.ptr[lane] = hero;
                bk.lane_root_local.ptr[lane] = g;
                if ((in.world_valid_g_k && in.world_valid_g_k[gk] == 0U) || act < 0) {
                    bk.active.ptr[lane] = 0U;
                    clear_lane_pub(bk, lane);
                    continue;
                }
                const int skw = in.src_kw_g_k ? in.src_kw_g_k[gk] : k;
                const int cix = in.copy_idx_g_k ? in.copy_idx_g_k[gk] : 0;
                const u64 salt = (static_cast<u64>(static_cast<u32>(skw)) << 16U) ^
                    static_cast<u64>(static_cast<u32>(cix));
                const u64 wseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0x574F524C44ULL));
                const u64 cseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0xC0271E5EEDULL));
                State& s = bk.states[static_cast<std::size_t>(lane)];
                s = in.root_states[g];
                bk.seeds[static_cast<std::size_t>(lane)] = cseed;
                bk.deals[static_cast<std::size_t>(lane)] = 1U;
                if (!inject_world_into_state_cpu(
                        tables_,
                        rules_,
                        s,
                        hero,
                        in.worlds_g_k_4x37 + static_cast<std::size_t>(gk) * 148U,
                        wseed,
                        true
                    )) {
                    bk.active.ptr[lane] = 0U;
                    clear_lane_pub(bk, lane);
                    continue;
                }
                if (step_and_check_latch(bk, lane, act, hero, pf, false, false, auto_step_forced)) {
                    ++loc;
                    std::atomic_ref<i32>(bk.root_active_cnt[static_cast<std::size_t>(g)])
                        .fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (loc != 0) {
                act_cnt.fetch_add(loc, std::memory_order_relaxed);
            }
        });
        if (eff_bucket < bk.capacity) {
            const auto eb = static_cast<std::size_t>(eff_bucket);
            const auto rem = static_cast<std::size_t>(bk.capacity - eff_bucket);
            std::memset(bk.active.ptr + eb, 0, rem);
            std::memset(bk.latched.ptr + eb, 0, rem);
            std::memset(bk.latched_term.ptr + eb, 0, rem);
            std::memset(bk.leaf_util.ptr + eb, 0, rem * sizeof(float));
            std::memset(bk.leaf_util4.ptr + eb * 4U, 0, rem * 4U * sizeof(float));
            std::memset(bk.leaf_rank4.ptr + eb * 4U, 0, rem * 4U * sizeof(float));
            std::memset(bk.root_seat.ptr + eb, 0, rem * sizeof(i32));
            std::memset(bk.actor_seat.ptr + eb, 0, rem * sizeof(i32));
            std::memset(bk.max_ply.ptr + eb, 0, rem * sizeof(i32));
            std::memset(bk.ply_done.ptr + eb, 0, rem * sizeof(i32));
            std::fill_n(bk.lane_root_local.ptr + eb, rem, -1);
            std::fill_n(bk.cand_action_id_bk.ptr + eb * 32U, rem * 32U, -1);
        }
        (void)collect_newly_done_roots(bk);
        bk.n_active = act_cnt.load(std::memory_order_relaxed);
        return bk.n_active;
    }

    int load_stage2_wave_ragged(
        int slot,
        const Stage2WaveRaggedInput& in,
        int active_bucket = 0,
        bool auto_step_forced = false,
        int min_bucket = 0
    ) {
        auto& bk = slot_bank(slot);
        if (!in.root_states || !in.worlds_g_k_4x37 || !in.pair_root_idx || !in.pair_cand_actions ||
            in.G <= 0 || in.K <= 0 || in.n_pairs <= 0 ||
            static_cast<std::int64_t>(in.n_pairs) * static_cast<std::int64_t>(in.K) >
                static_cast<std::int64_t>(batch_size_)) {
            throw std::invalid_argument(
                "BeliefSearchPool::load_stage2_wave_ragged: invalid wave shape"
            );
        }
        if (min_bucket < 0 || min_bucket > bk.capacity) {
            throw std::out_of_range(
                "BeliefSearchPool::load_stage2_wave_ragged: min_bucket out of range"
            );
        }
        for (int p = 0; p < in.n_pairs; ++p) {
            const int r = in.pair_root_idx[p];
            if (r < 0 || r >= in.G) {
                throw std::out_of_range(
                    "BeliefSearchPool::load_stage2_wave_ragged: pair_root_idx out of range"
                );
            }
        }
        const int total = in.n_pairs * in.K;
        int eff_bucket =
            (active_bucket > 0 && active_bucket <= bk.capacity) ? active_bucket : bk.capacity;
        if (eff_bucket < total) {
            eff_bucket = bk.capacity;
        }
        if (min_bucket > 0 && eff_bucket < min_bucket) {
            eff_bucket = min_bucket;
        }
        bk.bind_pub_layout(eff_bucket);
        const float* pf = in.payoff ? in.payoff : kDefaultPayoffPl120;
        bk.n_lanes = total;
        bk.n_compacted = total;
        bk.n_roots = in.G;
        bk.root_active_cnt.assign(static_cast<std::size_t>(in.G), 0);
        bk.root_done_emitted.assign(static_cast<std::size_t>(in.G), 0U);
        bk.newly_done_roots.clear();
        for (int i = 0; i < total; ++i) {
            bk.active_orig_idx.ptr[i] = i;
        }
        std::atomic<int> act_cnt{0};
        const int load_chunk = belief_detail::compute_chunk(
            eff_bucket,
            pool_.num_threads(),
            (eff_bucket <= 2048) ? 8 : 16
        );
        pool_.parallel_for_dynamic(eff_bucket, load_chunk, [&](int lo, int hi) {
            int loc = 0;
            for (int lane = lo; lane < hi; ++lane) {
                bk.latched.ptr[lane] = bk.latched_term.ptr[lane] = 0U;
                bk.leaf_util.ptr[lane] = 0.0F;
                bk.max_ply.ptr[lane] = 0;
                bk.ply_done.ptr[lane] = 0;
                std::memset(bk.leaf_util4.ptr + static_cast<std::size_t>(lane) * 4U, 0, 16U);
                std::memset(bk.leaf_rank4.ptr + static_cast<std::size_t>(lane) * 4U, 0, 16U);
                if (lane >= total) {
                    bk.active.ptr[lane] = 0U;
                    bk.root_seat.ptr[lane] = 0;
                    bk.lane_root_local.ptr[lane] = -1;
                    clear_lane_pub(bk, lane);
                    continue;
                }
                const int k = lane % in.K;
                const int p = lane / in.K;
                const int g = in.pair_root_idx[p];
                const int gk = g * in.K + k;
                const int hero = in.root_states[g].current_player & 3;
                const i32 act = in.pair_cand_actions[p];
                const i32 mp =
                    (in.pair_max_ply != nullptr && in.pair_max_ply[p] > 0) ? in.pair_max_ply[p] : 0;
                bk.root_seat.ptr[lane] = hero;
                bk.lane_root_local.ptr[lane] = g;
                bk.max_ply.ptr[lane] = mp;
                if ((in.world_valid_g_k && in.world_valid_g_k[gk] == 0U) || act < 0) {
                    bk.active.ptr[lane] = 0U;
                    clear_lane_pub(bk, lane);
                    continue;
                }
                const int skw = in.src_kw_g_k ? in.src_kw_g_k[gk] : k;
                const int cix = in.copy_idx_g_k ? in.copy_idx_g_k[gk] : 0;
                const u64 salt = (static_cast<u64>(static_cast<u32>(skw)) << 16U) ^
                    static_cast<u64>(static_cast<u32>(cix));
                const u64 wseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0x574F524C44ULL));
                const u64 cseed = splitmix64(in.wave_seed ^ splitmix64(salt ^ 0xC0271E5EEDULL));
                State& s = bk.states[static_cast<std::size_t>(lane)];
                s = in.root_states[g];
                bk.seeds[static_cast<std::size_t>(lane)] = cseed;
                bk.deals[static_cast<std::size_t>(lane)] = 1U;
                if (!inject_world_into_state_cpu(
                        tables_,
                        rules_,
                        s,
                        hero,
                        in.worlds_g_k_4x37 + static_cast<std::size_t>(gk) * 148U,
                        wseed,
                        true
                    )) {
                    bk.active.ptr[lane] = 0U;
                    clear_lane_pub(bk, lane);
                    continue;
                }
                if (step_and_check_latch(bk, lane, act, hero, pf, false, false, auto_step_forced)) {
                    ++loc;
                    std::atomic_ref<i32>(bk.root_active_cnt[static_cast<std::size_t>(g)])
                        .fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (loc != 0) {
                act_cnt.fetch_add(loc, std::memory_order_relaxed);
            }
        });
        if (eff_bucket < bk.capacity) {
            const auto eb = static_cast<std::size_t>(eff_bucket);
            const auto rem = static_cast<std::size_t>(bk.capacity - eff_bucket);
            std::memset(bk.active.ptr + eb, 0, rem);
            std::memset(bk.latched.ptr + eb, 0, rem);
            std::memset(bk.latched_term.ptr + eb, 0, rem);
            std::memset(bk.leaf_util.ptr + eb, 0, rem * sizeof(float));
            std::memset(bk.leaf_util4.ptr + eb * 4U, 0, rem * 4U * sizeof(float));
            std::memset(bk.leaf_rank4.ptr + eb * 4U, 0, rem * 4U * sizeof(float));
            std::memset(bk.root_seat.ptr + eb, 0, rem * sizeof(i32));
            std::memset(bk.actor_seat.ptr + eb, 0, rem * sizeof(i32));
            std::memset(bk.max_ply.ptr + eb, 0, rem * sizeof(i32));
            std::memset(bk.ply_done.ptr + eb, 0, rem * sizeof(i32));
            std::fill_n(bk.lane_root_local.ptr + eb, rem, -1);
            std::fill_n(bk.cand_action_id_bk.ptr + eb * 32U, rem * 32U, -1);
        }
        (void)collect_newly_done_roots(bk);
        bk.n_active = act_cnt.load(std::memory_order_relaxed);
        return bk.n_active;
    }

    int step_wave(
        int slot,
        const i32* actions,
        bool actions_are_cand_idx = true,
        const float payoff[4] = kDefaultPayoffPl120,
        bool skip_hero_turn = false,
        bool auto_step_forced = false
    ) {
        auto& bk = slot_bank(slot);
        if (bk.compact_mode) {
            throw std::logic_error(
                "BeliefSearchPool::step_wave: incompatible with compacted slot; reload wave first"
            );
        }
        if (!actions) {
            throw std::invalid_argument("BeliefSearchPool::step_wave: null actions");
        }
        const float* pf = payoff ? payoff : kDefaultPayoffPl120;
        int n_work = 0;
        int n_kept = 0;
        const int n_lanes = bk.n_lanes;
        int* wg = bk.work_gids.data();
        const u8* act_p = bk.active.ptr;
        if (skip_hero_turn) {
            const i32* actor_p = bk.actor_seat.ptr;
            const i32* root_p = bk.root_seat.ptr;
            for (int lane = 0; lane < n_lanes; ++lane) {
                if (act_p[lane] == 0U) {
                    continue;
                }
                if (actor_p[lane] == root_p[lane]) {
                    ++n_kept;
                } else {
                    wg[n_work++] = lane;
                }
            }
        } else {
            const i32* mp_p = bk.max_ply.ptr;
            const i32* pd_p = bk.ply_done.ptr;
            for (int lane = 0; lane < n_lanes; ++lane) {
                if (act_p[lane] == 0U) {
                    continue;
                }
                if (mp_p[lane] > 0 && pd_p[lane] >= mp_p[lane]) {
                    ++n_kept;
                } else {
                    wg[n_work++] = lane;
                }
            }
        }
        if (n_work == 0) {
            bk.n_active = n_kept;
            return bk.n_active;
        }
        std::atomic<int> act_cnt{0};
        auto run_range = [&](int lo, int hi) {
            int loc = 0;
            for (int wi = lo; wi < hi; ++wi) {
                const int lane = wg[wi];
                int act = actions[lane];
                if (actions_are_cand_idx) {
                    const i32* aids =
                        bk.cand_action_id_bk.ptr + static_cast<std::size_t>(lane) * 32U;
                    const int lc = bk.legal_counts.ptr[lane];
                    act =
                        (act >= 0 && act < lc && act < 32 && aids[act] >= 0) ? aids[act] : aids[0];
                }
                const int next_ply = bk.ply_done.ptr[lane] + 1;
                const bool final_leaf_ply = (!skip_hero_turn) && (bk.max_ply.ptr[lane] > 0) &&
                    (next_ply >= bk.max_ply.ptr[lane]);
                const bool still_active = step_and_check_latch(
                    bk,
                    lane,
                    act,
                    bk.root_seat.ptr[lane],
                    pf,
                    final_leaf_ply,
                    skip_hero_turn,
                    auto_step_forced,
                    false,
                    true
                );
                bk.ply_done.ptr[lane] = next_ply;
                loc += still_active ? 1 : 0;
            }
            if (loc != 0) {
                act_cnt.fetch_add(loc, std::memory_order_relaxed);
            }
        };
        if (n_work <= kStepSerialMaxWork) {
            run_range(0, n_work);
        } else {
            const int step_chunk = compute_step_chunk(n_work);
            pool_.parallel_for_dynamic(n_work, step_chunk, run_range);
        }
        (void)collect_newly_done_roots(bk);
        bk.n_active = n_kept + act_cnt.load(std::memory_order_relaxed);
        return bk.n_active;
    }

    [[nodiscard]] int count_steppable_active(int slot) const {
        const auto& bk = slot_bank(slot);
        int cnt = 0;
        for (int lane = 0; lane < bk.n_lanes; ++lane) {
            if (bk.active.ptr[lane] != 0U &&
                (bk.max_ply.ptr[lane] <= 0 || bk.ply_done.ptr[lane] < bk.max_ply.ptr[lane])) {
                ++cnt;
            }
        }
        return cnt;
    }

    [[nodiscard]] int count_nonhero_active(int slot) const {
        const auto& bk = slot_bank(slot);
        int cnt = 0;
        for (int lane = 0; lane < bk.n_lanes; ++lane) {
            if (bk.active.ptr[lane] != 0U && bk.actor_seat.ptr[lane] != bk.root_seat.ptr[lane]) {
                ++cnt;
            }
        }
        return cnt;
    }

    int eval_open_leaves_vgrp(int slot, const float payoff[4] = kDefaultPayoffPl120) {
        if (!vgrp_.is_loaded()) {
            throw std::runtime_error(
                "BeliefSearchPool::eval_open_leaves_vgrp: V_GRP oracle not loaded"
            );
        }
        auto& bk = slot_bank(slot);
        const float* pf = payoff ? payoff : kDefaultPayoffPl120;
        int n_work = 0;
        int* wg = bk.work_gids.data();
        const u8* act_p = bk.active.ptr;
        for (int lane = 0; lane < bk.n_lanes; ++lane) {
            if (act_p[lane] != 0U) {
                wg[n_work++] = lane;
            }
        }
        if (n_work == 0) {
            return 0;
        }
        const int eval_chunk =
            belief_detail::compute_chunk(n_work, pool_.num_threads(), (n_work <= 2048) ? 8 : 16);
        pool_.parallel_for_dynamic(n_work, eval_chunk, [&](int lo, int hi) {
            for (int wi = lo; wi < hi; ++wi) {
                const int lane = wg[wi];
                const auto lu = static_cast<std::size_t>(lane);
                const State& s = bk.states[lu];
                const int hero = bk.root_seat.ptr[lu] & 3;
                const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                    rules_,
                    static_cast<int>(s.round.round_limit),
                    kTargetScore * 100
                );
                const GrpEvalResult ev = vgrp_.eval_state(s, pf, lane_cr);
                bk.leaf_util.ptr[lu] = ev.util[hero];
                float* u4_dst = bk.leaf_util4.ptr + lu * 4U;
                for (int rel = 0; rel < 4; ++rel) {
                    u4_dst[rel] = ev.util[(hero + rel) & 3];
                }
                std::memcpy(bk.leaf_rank4.ptr + lu * 4U, ev.probs[hero], 4U * sizeof(float));
            }
        });
        return n_work;
    }

    // Pack first `bucket` lanes of `slot` into a 1D uint32 buffer matching flat_part_slices(bucket, 0).
    // Zero-copy whenever `bucket == bk.active_pub_bucket` (0 bytes copied across all Stage-2 buckets!);
    // parallelized fallback copy via WorkPool if caller requests a different bucket.
    FlatPartBuffer& pack_slot_flat_pub_u32(int slot, int bucket) {
        auto& bk = slot_bank(slot);
        if (bucket <= 0 || bucket > bk.capacity) {
            throw std::out_of_range("pack_slot_flat_pub_u32: bucket out of range");
        }
        if (bucket == bk.active_pub_bucket) {
            return *(bk.cur_pub_buf != nullptr ? bk.cur_pub_buf : &bk.flat_pub);
        }
        if (bk.compact_mode) {
            throw std::logic_error(
                "BeliefSearchPool::pack_slot_flat_pub_u32: incompatible with compacted slot; "
                "reload wave first"
            );
        }
        FlatPartBuffer& dst = bk.get_bucket_pub_buf(bucket);
        const auto& L = dst.layout;
        u32* base = dst.flat_u32.ptr;
        const auto bu = static_cast<std::size_t>(bucket);
        const auto evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool has_cf = wire_has_cand_feat(L.wire_version);
        const bool is_packed = L.packed_tok_pub;
        auto* tok_d = is_packed ? nullptr : reinterpret_cast<u16*>(base + L.maj_tok_u16.start);
        auto* tok_meta_d =
            is_packed ? reinterpret_cast<u16*>(base + L.maj_tok_meta_u16.start) : nullptr;
        u32* tok_tile_d = is_packed ? (base + L.maj_tok_tile_u32.start) : nullptr;
        auto* ext_d = has_ext ? reinterpret_cast<u16*>(base + L.maj_tok_ext_u16.start) : nullptr;
        auto* cf_d = has_cf ? reinterpret_cast<u16*>(base + L.maj_cand_feat_u16.start) : nullptr;
        u32* ev_d = base + L.maj_ev_u32.start;
        auto* db_d = reinterpret_cast<i8*>(base + L.maj_desc_bk_i8.start);
        auto* el_d = reinterpret_cast<i32*>(base + L.meta_i32.start);
        auto* lc_d = reinterpret_cast<i32*>(base + L.meta_i32.start + bu);
        const int n_copy = std::min(bucket, bk.active_pub_bucket);
        auto copy_range = [&](int lo, int hi) {
            const int copy_hi = std::min(hi, n_copy);
            if (lo < copy_hi) {
                const auto lo_u = static_cast<std::size_t>(lo);
                const auto cnt = static_cast<std::size_t>(copy_hi - lo);
                if (is_packed) {
                    std::memcpy(
                        tok_meta_d + lo_u * static_cast<std::size_t>(kTokMetaU16Elems),
                        bk.tok_meta_u16.ptr + lo_u * static_cast<std::size_t>(kTokMetaU16Elems),
                        cnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memcpy(
                        tok_tile_d + lo_u * static_cast<std::size_t>(kTokTileU32Words),
                        bk.tok_tile_u32.ptr + lo_u * static_cast<std::size_t>(kTokTileU32Words),
                        cnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memcpy(
                        tok_d + lo_u * 39U * 128U,
                        bk.tok_pub_u16.ptr + lo_u * 39U * 128U,
                        cnt * 39U * 128U * sizeof(u16)
                    );
                }
                if (has_ext) {
                    std::memcpy(
                        ext_d + lo_u * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        bk.tok_ext_u16.ptr + lo_u * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        cnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memcpy(
                        cf_d + lo_u * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        bk.cand_feat_u16.ptr +
                            lo_u * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        cnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::memcpy(
                    ev_d + lo_u * evu,
                    bk.events_u32.ptr + lo_u * evu,
                    cnt * evu * sizeof(u32)
                );
                std::memcpy(
                    db_d + lo_u * 32U * 16U,
                    bk.desc_bk.ptr + lo_u * 32U * 16U,
                    cnt * 32U * 16U
                );
                std::memcpy(el_d + lo_u, bk.event_lens.ptr + lo_u, cnt * sizeof(i32));
                std::memcpy(lc_d + lo_u, bk.legal_counts.ptr + lo_u, cnt * sizeof(i32));
            }
            const int pad_lo = std::max(lo, n_copy);
            if (pad_lo < hi) {
                const auto plo = static_cast<std::size_t>(pad_lo);
                const auto pcnt = static_cast<std::size_t>(hi - pad_lo);
                if (is_packed) {
                    std::memset(
                        tok_meta_d + plo * static_cast<std::size_t>(kTokMetaU16Elems),
                        0,
                        pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memset(
                        tok_tile_d + plo * static_cast<std::size_t>(kTokTileU32Words),
                        0,
                        pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memset(tok_d + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
                }
                if (has_ext) {
                    std::memset(
                        ext_d + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        0,
                        pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memset(
                        cf_d + plo * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        0,
                        pcnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::memset(ev_d + plo * evu, 0, pcnt * evu * sizeof(u32));
                std::memset(db_d + plo * 32U * 16U, 0, pcnt * 32U * 16U);
                std::memset(el_d + plo, 0, pcnt * sizeof(i32));
                for (int i = pad_lo; i < hi; ++i) {
                    lc_d[static_cast<std::size_t>(i)] = 1;
                }
            }
        };
        const int work_hi = std::max(n_copy, dst.dirty_maj);
        if (work_hi > 0) {
            if (work_hi <= 128) {
                copy_range(0, work_hi);
            } else {
                const int max_chunk = (work_hi <= 1024) ? 16 : 32;
                const int raw_chunk =
                    belief_detail::compute_chunk(work_hi, pool_.num_threads(), max_chunk);
                const int chunk = std::max(16, (raw_chunk / 16) * 16);
                pool_.parallel_for_dynamic(work_hi, chunk, copy_range);
            }
        }
        dst.dirty_maj = n_copy;
        return dst;
    }

    // Pack arbitrary selected `lane_ids[0..n_sel-1]` into a `bucket`-sized flat_part_slices(bucket, 0)
    // 1D uint32 buffer for 1.0x-FLOP Pluribus multi-style opponent rollouts across existing buckets.
    FlatPartBuffer& pack_slot_flat_pub_indexed_u32(
        int slot,
        const i32* lane_ids,
        int n_sel,
        int bucket
    ) {
        auto& bk = slot_bank(slot);
        if (bk.compact_mode) {
            throw std::logic_error(
                "BeliefSearchPool::pack_slot_flat_pub_indexed_u32: incompatible with compacted "
                "slot; reload wave first"
            );
        }
        if (bucket <= 0 || bucket > bk.capacity || n_sel < 0 || n_sel > bucket) {
            throw std::out_of_range("pack_slot_flat_pub_indexed_u32: invalid n_sel/bucket");
        }
        if (n_sel > 0 && lane_ids == nullptr) {
            throw std::invalid_argument("pack_slot_flat_pub_indexed_u32: null lane_ids");
        }
        for (int i = 0; i < n_sel; ++i) {
            const int src = lane_ids[i];
            if (src < 0 || src >= bk.active_pub_bucket) {
                throw std::out_of_range("pack_slot_flat_pub_indexed_u32: lane_id out of range");
            }
        }
        FlatPartBuffer& dst = bk.get_bucket_pub_buf(bucket);
        const auto& L = dst.layout;
        u32* base = dst.flat_u32.ptr;
        const auto bu = static_cast<std::size_t>(bucket);
        const auto evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool has_cf = wire_has_cand_feat(L.wire_version);
        const bool is_packed = L.packed_tok_pub;
        auto* tok_d = is_packed ? nullptr : reinterpret_cast<u16*>(base + L.maj_tok_u16.start);
        auto* tok_meta_d =
            is_packed ? reinterpret_cast<u16*>(base + L.maj_tok_meta_u16.start) : nullptr;
        u32* tok_tile_d = is_packed ? (base + L.maj_tok_tile_u32.start) : nullptr;
        auto* ext_d = has_ext ? reinterpret_cast<u16*>(base + L.maj_tok_ext_u16.start) : nullptr;
        auto* cf_d = has_cf ? reinterpret_cast<u16*>(base + L.maj_cand_feat_u16.start) : nullptr;
        u32* ev_d = base + L.maj_ev_u32.start;
        auto* db_d = reinterpret_cast<i8*>(base + L.maj_desc_bk_i8.start);
        auto* el_d = reinterpret_cast<i32*>(base + L.meta_i32.start);
        auto* lc_d = reinterpret_cast<i32*>(base + L.meta_i32.start + bu);
        auto copy_range = [&](int lo, int hi) {
            const int copy_hi = std::min(hi, n_sel);
            for (int i = lo; i < copy_hi; ++i) {
                const int src = lane_ids[i];
                const auto iu = static_cast<std::size_t>(i);
                const auto su = static_cast<std::size_t>(src);
                if (is_packed) {
                    std::memcpy(
                        tok_meta_d + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                        bk.tok_meta_u16.ptr + su * static_cast<std::size_t>(kTokMetaU16Elems),
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memcpy(
                        tok_tile_d + iu * static_cast<std::size_t>(kTokTileU32Words),
                        bk.tok_tile_u32.ptr + su * static_cast<std::size_t>(kTokTileU32Words),
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memcpy(
                        tok_d + iu * 39U * 128U,
                        bk.tok_pub_u16.ptr + su * 39U * 128U,
                        39U * 128U * sizeof(u16)
                    );
                }
                if (has_ext) {
                    std::memcpy(
                        ext_d + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        bk.tok_ext_u16.ptr + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memcpy(
                        cf_d + iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        bk.cand_feat_u16.ptr + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::memcpy(ev_d + iu * evu, bk.events_u32.ptr + su * evu, evu * sizeof(u32));
                std::memcpy(db_d + iu * 32U * 16U, bk.desc_bk.ptr + su * 32U * 16U, 32U * 16U);
                el_d[iu] = bk.event_lens.ptr[su];
                lc_d[iu] = std::max(bk.legal_counts.ptr[su], 1);
            }
            const int pad_lo = std::max(lo, n_sel);
            if (pad_lo < hi) {
                const auto plo = static_cast<std::size_t>(pad_lo);
                const auto pcnt = static_cast<std::size_t>(hi - pad_lo);
                if (is_packed) {
                    std::memset(
                        tok_meta_d + plo * static_cast<std::size_t>(kTokMetaU16Elems),
                        0,
                        pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memset(
                        tok_tile_d + plo * static_cast<std::size_t>(kTokTileU32Words),
                        0,
                        pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memset(tok_d + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
                }
                if (has_ext) {
                    std::memset(
                        ext_d + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        0,
                        pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memset(
                        cf_d + plo * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        0,
                        pcnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::memset(ev_d + plo * evu, 0, pcnt * evu * sizeof(u32));
                std::memset(db_d + plo * 32U * 16U, 0, pcnt * 32U * 16U);
                std::memset(el_d + plo, 0, pcnt * sizeof(i32));
                for (int i = pad_lo; i < hi; ++i) {
                    lc_d[static_cast<std::size_t>(i)] = 1;
                }
            }
        };
        const int work_hi = std::max(n_sel, dst.dirty_maj);
        if (work_hi > 0) {
            if (work_hi <= 128) {
                copy_range(0, work_hi);
            } else {
                const int max_chunk = (work_hi <= 1024) ? 16 : 32;
                const int raw_chunk =
                    belief_detail::compute_chunk(work_hi, pool_.num_threads(), max_chunk);
                const int chunk = std::max(16, (raw_chunk / 16) * 16);
                pool_.parallel_for_dynamic(work_hi, chunk, copy_range);
            }
        }
        dst.dirty_maj = n_sel;
        return dst;
    }

    // Fused step + in-place pub encoding + bucket-drop compact-swap under a single GIL release.
    // Fast path (same bucket): steps active compact lanes writing updated pub features directly
    // into *bk.cur_pub_buf in 1 barrier with zero copy and act_ids == nullptr.
    // Transition path (bucket drop): compacts surviving active slots from *bk.cur_pub_buf into a
    // distinct cached FlatPartBuffer for b_s (dirty-hi tail zeroed), swaps bk.cur_pub_buf, and
    // updates bk.active_orig_idx so subsequent plies remain zero-copy with act_ids == nullptr.
    StepAndPackResult step_wave_and_pack_pub(
        int slot,
        const i32* actions,
        int n_actions,
        bool actions_are_cand_idx = true,
        const int* buckets = nullptr,
        int n_buckets = 0,
        const float* payoff = kDefaultPayoffPl120,
        bool auto_step_forced = false
    ) {
        auto& bk = slot_bank(slot);
        if (!actions) {
            throw std::invalid_argument("BeliefSearchPool::step_wave_and_pack_pub: null actions");
        }
        const int n_comp = bk.n_compacted;
        if (n_actions < n_comp) {
            throw std::invalid_argument(
                "BeliefSearchPool::step_wave_and_pack_pub: actions length < n_compacted"
            );
        }
        if (!buckets || n_buckets <= 0) {
            throw std::invalid_argument("BeliefSearchPool::step_wave_and_pack_pub: empty buckets");
        }
        for (int i = 0; i < n_buckets; ++i) {
            if (buckets[i] <= 0) {
                throw std::invalid_argument(
                    "BeliefSearchPool::step_wave_and_pack_pub: bucket must be > 0"
                );
            }
        }
        const float* pf = payoff ? payoff : kDefaultPayoffPl120;
        FlatPartBuffer* cur_fb = (bk.cur_pub_buf != nullptr) ? bk.cur_pub_buf : &bk.flat_pub;
        bk.cur_pub_buf = cur_fb;
        const PubBufPtrs cur_pub = PubBufPtrs::from(*cur_fb);
        const bool compact = bk.compact_mode;
        const i32* orig_map = bk.active_orig_idx.ptr;
        const u8* act_p = bk.active.ptr;
        const i32* mp_p = bk.max_ply.ptr;
        const i32* pd_p = bk.ply_done.ptr;
        int* wg = bk.work_gids.data();
        int n_work = 0;
        int n_kept = 0;
        for (int i = 0; i < n_comp; ++i) {
            const int orig = compact ? orig_map[i] : i;
            if (act_p[orig] == 0U) {
                continue;
            }
            if (mp_p[orig] > 0 && pd_p[orig] >= mp_p[orig]) {
                ++n_kept;
            } else {
                wg[n_work++] = i;
            }
        }
        std::atomic<int> act_cnt{0};
        if (n_work > 0) {
            auto run_step = [&](int lo, int hi) {
                int loc = 0;
                for (int wi = lo; wi < hi; ++wi) {
                    const int pub_slot = wg[wi];
                    const int orig = compact ? orig_map[pub_slot] : pub_slot;
                    int act = actions[pub_slot];
                    if (actions_are_cand_idx) {
                        const i32* aids =
                            bk.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U;
                        const int lc = cur_pub.lc[static_cast<std::size_t>(pub_slot)];
                        act = (act >= 0 && act < lc && act < 32 && aids[act] >= 0) ? aids[act]
                                                                                   : aids[0];
                    }
                    const int next_ply = bk.ply_done.ptr[orig] + 1;
                    const bool final_leaf_ply =
                        (bk.max_ply.ptr[orig] > 0) && (next_ply >= bk.max_ply.ptr[orig]);
                    const bool still_active = step_and_check_latch_into(
                        bk,
                        orig,
                        cur_pub,
                        pub_slot,
                        act,
                        bk.root_seat.ptr[orig],
                        pf,
                        final_leaf_ply,
                        false,
                        auto_step_forced,
                        false,
                        true
                    );
                    bk.ply_done.ptr[orig] = next_ply;
                    loc += still_active ? 1 : 0;
                }
                if (loc != 0) {
                    act_cnt.fetch_add(loc, std::memory_order_relaxed);
                }
            };
            if (n_work <= kStepSerialMaxWork) {
                run_step(0, n_work);
            } else {
                const int step_chunk = compute_step_chunk(n_work);
                pool_.parallel_for_dynamic(n_work, step_chunk, run_step);
            }
        }
        const int n_act = n_kept + act_cnt.load(std::memory_order_relaxed);
        bk.n_active = n_act;
        const int n_done_roots = collect_newly_done_roots(bk);
        if (n_act <= 0) {
            return StepAndPackResult{0, 0, false, nullptr, nullptr, n_done_roots};
        }
        int b_s = -1;
        int max_b = 0;
        for (int i = 0; i < n_buckets; ++i) {
            const int bi = buckets[i];
            if (bi > max_b) {
                max_b = bi;
            }
            if (bi >= n_act && (b_s < 0 || bi < b_s)) {
                b_s = bi;
            }
        }
        if (b_s < 0) {
            b_s = max_b;
        }
        if (b_s == bk.active_pub_bucket) {
            return StepAndPackResult{n_act, b_s, false, cur_fb, nullptr, n_done_roots};
        }
        if (b_s <= 0 || b_s > bk.capacity || n_act > b_s) {
            throw std::out_of_range(
                "BeliefSearchPool::step_wave_and_pack_pub: selected bucket out of range"
            );
        }
        // Bucket transition: compact surviving active slots [0..n_comp) -> dst[0..w).
        // Because w <= i at every iteration, updating active_orig_idx[w] = orig is in-place safe.
        i32* src_slots = bk.scratch_act_ids.ptr;
        i32* orig_dst = bk.active_orig_idx.ptr;
        int w = 0;
        for (int i = 0; i < n_comp; ++i) {
            const int orig = compact ? orig_dst[i] : i;
            if (act_p[orig] != 0U) {
                src_slots[w] = i;
                orig_dst[w] = orig;
                ++w;
            }
        }
        // Guaranteed &dst != cur_fb because dst.layout.b_maj == b_s != bk.active_pub_bucket.
        FlatPartBuffer& dst = bk.get_bucket_pub_buf(b_s);
        const PubBufPtrs dst_pub = PubBufPtrs::from(dst);
        const auto evu = dst_pub.evu;
        const bool has_ext = dst_pub.has_ext;
        const bool has_cf = dst_pub.has_cf;
        const bool is_packed = dst_pub.packed_tok_pub;
        auto copy_range = [&](int lo, int hi) {
            const int copy_hi = std::min(hi, w);
            for (int i = lo; i < copy_hi; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const auto su = static_cast<std::size_t>(src_slots[i]);
                if (is_packed) {
                    std::memcpy(
                        dst_pub.tok_meta + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                        cur_pub.tok_meta + su * static_cast<std::size_t>(kTokMetaU16Elems),
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memcpy(
                        dst_pub.tok_tile + iu * static_cast<std::size_t>(kTokTileU32Words),
                        cur_pub.tok_tile + su * static_cast<std::size_t>(kTokTileU32Words),
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memcpy(
                        dst_pub.tok + iu * 39U * 128U,
                        cur_pub.tok + su * 39U * 128U,
                        39U * 128U * sizeof(u16)
                    );
                }
                if (has_ext) {
                    std::memcpy(
                        dst_pub.ext + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        cur_pub.ext + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memcpy(
                        dst_pub.cf + iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        cur_pub.cf + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::memcpy(dst_pub.ev + iu * evu, cur_pub.ev + su * evu, evu * sizeof(u32));
                std::memcpy(dst_pub.db + iu * 32U * 16U, cur_pub.db + su * 32U * 16U, 32U * 16U);
                dst_pub.el[iu] = cur_pub.el[su];
                dst_pub.lc[iu] = std::max(cur_pub.lc[su], 1);
            }
            const int pad_lo = std::max(lo, w);
            if (pad_lo < hi) {
                const auto plo = static_cast<std::size_t>(pad_lo);
                const auto pcnt = static_cast<std::size_t>(hi - pad_lo);
                if (is_packed) {
                    std::memset(
                        dst_pub.tok_meta + plo * static_cast<std::size_t>(kTokMetaU16Elems),
                        0,
                        pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memset(
                        dst_pub.tok_tile + plo * static_cast<std::size_t>(kTokTileU32Words),
                        0,
                        pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memset(dst_pub.tok + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
                }
                if (has_ext) {
                    std::memset(
                        dst_pub.ext + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        0,
                        pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memset(
                        dst_pub.cf + plo * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        0,
                        pcnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::memset(dst_pub.ev + plo * evu, 0, pcnt * evu * sizeof(u32));
                std::memset(dst_pub.db + plo * 32U * 16U, 0, pcnt * 32U * 16U);
                std::memset(dst_pub.el + plo, 0, pcnt * sizeof(i32));
                for (int i = pad_lo; i < hi; ++i) {
                    dst_pub.lc[static_cast<std::size_t>(i)] = 1;
                }
            }
        };
        const int work_hi = std::max(w, dst.dirty_maj);
        if (work_hi > 0) {
            if (work_hi <= 128) {
                copy_range(0, work_hi);
            } else {
                const int max_chunk = (work_hi <= 1024) ? 16 : 32;
                const int chunk = std::max(
                    8,
                    belief_detail::compute_chunk(work_hi, pool_.num_threads(), max_chunk)
                );
                pool_.parallel_for_dynamic(work_hi, chunk, copy_range);
            }
        }
        dst.dirty_maj = w;
        bk.cur_pub_buf = &dst;
        bk.active_pub_bucket = b_s;
        bk.n_compacted = w;
        bk.compact_mode = true;
        return StepAndPackResult{w, b_s, false, &dst, nullptr, n_done_roots};
    }

    StepAndPackResult step_wave_and_pack_pub_fast(
        int slot,
        const i32* actions,
        int n_actions,
        bool compact_mode = true,
        bool actions_are_cand_idx = true,
        bool auto_step_forced = true
    ) {
        if (cached_step_buckets_.empty()) {
            throw std::logic_error(
                "BeliefSearchPool::step_wave_and_pack_pub_fast: step defaults not configured"
            );
        }
        const int cur_b = slot_bank(slot).active_pub_bucket;
        const int* b_ptr = compact_mode ? cached_step_buckets_.data() : &cur_b;
        const int b_cnt = compact_mode ? static_cast<int>(cached_step_buckets_.size()) : 1;
        return step_wave_and_pack_pub(
            slot,
            actions,
            n_actions,
            actions_are_cand_idx,
            b_ptr,
            b_cnt,
            cached_step_payoff_,
            auto_step_forced
        );
    }

    // Unified single-pass parallel step + optional unified-bucket compaction across 1..3 fused
    // portfolio slots. Eliminates per-slot <=48 serial cliffs during S4W tails and prevents
    // asymmetric (11,11,10) world-split slots from independently dropping below fused_bucket.
    FusedStepGroupResult step_fused_group_and_pack_pub_fast(
        const int* slot_ids,
        int n_slots,
        const i32* actions_2d,
        int action_stride,
        bool actions_are_cand_idx = true,
        bool auto_step_forced = true,
        bool lock_unified_bucket = true
    ) {
        if (cached_step_buckets_.empty()) {
            throw std::logic_error(
                "BeliefSearchPool::step_fused_group_and_pack_pub_fast: step defaults not configured"
            );
        }
        if (n_slots < 1 || n_slots > 3) {
            throw std::invalid_argument(
                "BeliefSearchPool::step_fused_group_and_pack_pub_fast: n_slots must be in [1, 3]"
            );
        }
        if (slot_ids == nullptr) {
            throw std::invalid_argument(
                "BeliefSearchPool::step_fused_group_and_pack_pub_fast: null slot_ids"
            );
        }
        if (actions_2d == nullptr) {
            throw std::invalid_argument(
                "BeliefSearchPool::step_fused_group_and_pack_pub_fast: null actions_2d"
            );
        }
        if (action_stride < 0) {
            throw std::invalid_argument(
                "BeliefSearchPool::step_fused_group_and_pack_pub_fast: negative action_stride"
            );
        }

        SearchSlotBank* bks[3] = {nullptr, nullptr, nullptr};
        for (int k = 0; k < n_slots; ++k) {
            for (int j = 0; j < k; ++j) {
                if (slot_ids[j] == slot_ids[k]) {
                    throw std::invalid_argument(
                        "BeliefSearchPool::step_fused_group_and_pack_pub_fast: duplicate slot_id"
                    );
                }
            }
            SearchSlotBank& bk = slot_bank(slot_ids[k]);
            if (bk.n_lanes <= 0) {
                throw std::logic_error(
                    "BeliefSearchPool::step_fused_group_and_pack_pub_fast: slot is not loaded"
                );
            }
            const int req_cols = (bk.n_active > 0) ? bk.n_compacted : 0;
            if (action_stride < req_cols) {
                throw std::invalid_argument(
                    "BeliefSearchPool::step_fused_group_and_pack_pub_fast: action_stride < "
                    "n_compacted"
                );
            }
            bks[k] = &bk;
        }

        // Phase 1: Collect steppable lanes across all n_slots and run ONE unified parallel pass.
        PubBufPtrs cur_pubs[3]{};
        int work_off[3] = {0, 0, 0};
        int kept_cnt[3] = {0, 0, 0};
        int total_work = 0;
        for (int k = 0; k < n_slots; ++k) {
            SearchSlotBank& bk = *bks[k];
            FlatPartBuffer* cur_fb = (bk.cur_pub_buf != nullptr) ? bk.cur_pub_buf : &bk.flat_pub;
            bk.cur_pub_buf = cur_fb;
            cur_pubs[k] = PubBufPtrs::from(*cur_fb);

            const int n_comp = bk.n_compacted;
            const bool compact = bk.compact_mode;
            const i32* orig_map = bk.active_orig_idx.ptr;
            const u8* act_p = bk.active.ptr;
            const i32* mp_p = bk.max_ply.ptr;
            const i32* pd_p = bk.ply_done.ptr;
            int* wg = bk.work_gids.data();
            int nw = 0;
            int nk = 0;
            for (int i = 0; i < n_comp; ++i) {
                const int orig = compact ? orig_map[i] : i;
                if (act_p[orig] == 0U) {
                    continue;
                }
                if (mp_p[orig] > 0 && pd_p[orig] >= mp_p[orig]) {
                    ++nk;
                } else {
                    wg[nw++] = i;
                }
            }
            work_off[k] = total_work;
            kept_cnt[k] = nk;
            total_work += nw;
        }

        std::atomic<int> act_cnt[3];
        for (int k = 0; k < 3; ++k) {
            act_cnt[k].store(0, std::memory_order_relaxed);
        }
        const float* pf = cached_step_payoff_;
        if (total_work > 0) {
            auto run_step = [&](int lo, int hi) {
                int loc[3] = {0, 0, 0};
                for (int gidx = lo; gidx < hi; ++gidx) {
                    int k = 0;
                    while (k + 1 < n_slots && gidx >= work_off[k + 1]) {
                        ++k;
                    }
                    const int wi = gidx - work_off[k];
                    SearchSlotBank& bk = *bks[k];
                    const int pub_slot = bk.work_gids[static_cast<std::size_t>(wi)];
                    const int orig = bk.compact_mode ? bk.active_orig_idx.ptr[pub_slot] : pub_slot;
                    const i32* row_acts = actions_2d +
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(action_stride);
                    int act = row_acts[pub_slot];
                    if (actions_are_cand_idx) {
                        const i32* aids =
                            bk.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U;
                        const int lc = cur_pubs[k].lc[static_cast<std::size_t>(pub_slot)];
                        act = (act >= 0 && act < lc && act < 32 && aids[act] >= 0) ? aids[act]
                                                                                   : aids[0];
                    }
                    const int next_ply = bk.ply_done.ptr[orig] + 1;
                    const bool final_leaf_ply =
                        (bk.max_ply.ptr[orig] > 0) && (next_ply >= bk.max_ply.ptr[orig]);
                    const bool still_active = step_and_check_latch_into(
                        bk,
                        orig,
                        cur_pubs[k],
                        pub_slot,
                        act,
                        bk.root_seat.ptr[orig],
                        pf,
                        final_leaf_ply,
                        false,
                        auto_step_forced,
                        false,
                        true
                    );
                    bk.ply_done.ptr[orig] = next_ply;
                    loc[k] += still_active ? 1 : 0;
                }
                for (int k = 0; k < n_slots; ++k) {
                    if (loc[k] != 0) {
                        act_cnt[k].fetch_add(loc[k], std::memory_order_relaxed);
                    }
                }
            };
            if (total_work <= kStepSerialMaxWork) {
                run_step(0, total_work);
            } else {
                const int step_chunk = compute_step_chunk(total_work);
                pool_.parallel_for_dynamic(total_work, step_chunk, run_step);
            }
        }

        // Phase 2: Select target buckets BEFORE compaction.
        FusedStepGroupResult res{};
        int max_act = 0;
        for (int k = 0; k < n_slots; ++k) {
            SearchSlotBank& bk = *bks[k];
            const int n_act = kept_cnt[k] + act_cnt[k].load(std::memory_order_relaxed);
            bk.n_active = n_act;
            res.n_active[k] = n_act;
            res.n_newly_done_roots[k] = collect_newly_done_roots(bk);
            if (n_act > max_act) {
                max_act = n_act;
            }
            if (n_act <= 0) {
                bk.n_compacted = 0;
            }
        }

        int target_b[3] = {0, 0, 0};
        if (lock_unified_bucket) {
            const int unified_b = select_cached_bucket(max_act);
            res.fused_bucket = unified_b;
            res.fused_ok = (max_act > 0);
            for (int k = 0; k < n_slots; ++k) {
                target_b[k] = (res.n_active[k] > 0) ? unified_b : 0;
            }
        } else {
            int common_b = -1;
            bool all_eq = true;
            int n_nonempty = 0;
            for (int k = 0; k < n_slots; ++k) {
                target_b[k] = select_cached_bucket(res.n_active[k]);
                if (res.n_active[k] > 0) {
                    ++n_nonempty;
                    if (common_b < 0) {
                        common_b = target_b[k];
                    } else if (target_b[k] != common_b) {
                        all_eq = false;
                    }
                }
            }
            res.fused_ok = (n_nonempty > 0) && all_eq;
            res.fused_bucket = res.fused_ok ? common_b : 0;
        }
        for (int k = 0; k < n_slots; ++k) {
            if (res.n_active[k] > 0) {
                const int bs = target_b[k];
                if (bs <= 0 || bs > bks[k]->capacity || res.n_active[k] > bs) {
                    throw std::out_of_range(
                        "BeliefSearchPool::step_fused_group_and_pack_pub_fast: selected bucket out "
                        "of range"
                    );
                }
            }
            res.slot_bucket[k] = target_b[k];
        }

        // Phase 3: Unified single-pass parallel compaction + tail zeroing across transitioning
        // slots (slots staying on their existing active_pub_bucket require zero copy!).
        FlatPartBuffer* dst_fbs[3] = {nullptr, nullptr, nullptr};
        PubBufPtrs dst_pubs[3]{};
        int pack_w[3] = {0, 0, 0};
        int pack_off[3] = {0, 0, 0};
        int pack_wh[3] = {0, 0, 0};
        int total_pack = 0;
        for (int k = 0; k < n_slots; ++k) {
            SearchSlotBank& bk = *bks[k];
            const int bs = target_b[k];
            if (res.n_active[k] <= 0 || bs == bk.active_pub_bucket) {
                pack_off[k] = total_pack;
                continue;
            }
            i32* src_slots = bk.scratch_act_ids.ptr;
            i32* orig_dst = bk.active_orig_idx.ptr;
            const u8* act_p = bk.active.ptr;
            const int n_comp = bk.n_compacted;
            const bool compact = bk.compact_mode;
            int w = 0;
            for (int i = 0; i < n_comp; ++i) {
                const int orig = compact ? orig_dst[i] : i;
                if (act_p[orig] != 0U) {
                    src_slots[w] = i;
                    orig_dst[w] = orig;
                    ++w;
                }
            }
            FlatPartBuffer& dst = bk.get_bucket_pub_buf(bs);
            dst_fbs[k] = &dst;
            dst_pubs[k] = PubBufPtrs::from(dst);
            pack_w[k] = w;
            pack_wh[k] = std::max(w, dst.dirty_maj);
            pack_off[k] = total_pack;
            total_pack += pack_wh[k];
        }

        if (total_pack > 0) {
            auto pack_range = [&](int lo, int hi) {
                for (int k = 0; k < n_slots; ++k) {
                    if (dst_fbs[k] == nullptr || pack_wh[k] <= 0) {
                        continue;
                    }
                    const int s_lo = std::max(lo, pack_off[k]);
                    const int s_hi = std::min(hi, pack_off[k] + pack_wh[k]);
                    if (s_lo >= s_hi) {
                        continue;
                    }
                    const int loc_lo = s_lo - pack_off[k];
                    const int loc_hi = s_hi - pack_off[k];
                    const int w = pack_w[k];
                    const i32* src_slots = bks[k]->scratch_act_ids.ptr;
                    const int copy_hi = std::min(loc_hi, w);
                    for (int i = loc_lo; i < copy_hi; ++i) {
                        copy_pub_lane(dst_pubs[k], i, cur_pubs[k], src_slots[i]);
                    }
                    const int pad_lo = std::max(loc_lo, w);
                    if (pad_lo < loc_hi) {
                        zero_pub_lanes(dst_pubs[k], pad_lo, loc_hi);
                    }
                }
            };
            if (total_pack <= 128) {
                pack_range(0, total_pack);
            } else {
                const int max_chunk = (total_pack <= 1024) ? 16 : 32;
                const int chunk = std::max(
                    8,
                    belief_detail::compute_chunk(total_pack, pool_.num_threads(), max_chunk)
                );
                pool_.parallel_for_dynamic(total_pack, chunk, pack_range);
            }
        }

        for (int k = 0; k < n_slots; ++k) {
            if (dst_fbs[k] != nullptr) {
                SearchSlotBank& bk = *bks[k];
                dst_fbs[k]->dirty_maj = pack_w[k];
                bk.cur_pub_buf = dst_fbs[k];
                bk.active_pub_bucket = target_b[k];
                bk.n_compacted = pack_w[k];
                bk.compact_mode = true;
            }
        }
        return res;
    }

    // Parallel zero-malloc tail coalescer into a pool-owned cached FlatPartBuffer per dst_bucket.
    // Copies active/published rows [0..slot.n_compacted) of each slot sequentially into dst_buf
    // at dst_bucket (zeroing [sum..dst_bucket) via dirty_maj tracking) for both unpacked & packed.
    FlatPartBuffer& coalesce_slots_flat_pub_u32(const int* slot_ids, int n_slots, int dst_bucket) {
        if (n_slots < 1 || n_slots > kMaxSlots) {
            throw std::invalid_argument(
                "BeliefSearchPool::coalesce_slots_flat_pub_u32: n_slots must be in [1, kMaxSlots]"
            );
        }
        if (slot_ids == nullptr) {
            throw std::invalid_argument(
                "BeliefSearchPool::coalesce_slots_flat_pub_u32: null slot_ids"
            );
        }
        if (dst_bucket <= 0) {
            throw std::out_of_range(
                "BeliefSearchPool::coalesce_slots_flat_pub_u32: dst_bucket must be positive"
            );
        }

        PubBufPtrs src_pubs[kMaxSlots]{};
        int row_off[kMaxSlots]{};
        int row_cnt[kMaxSlots]{};
        int total_rows = 0;
        for (int k = 0; k < n_slots; ++k) {
            for (int j = 0; j < k; ++j) {
                if (slot_ids[j] == slot_ids[k]) {
                    throw std::invalid_argument(
                        "BeliefSearchPool::coalesce_slots_flat_pub_u32: duplicate slot_id"
                    );
                }
            }
            SearchSlotBank& bk = slot_bank(slot_ids[k]);
            if (bk.n_lanes <= 0) {
                throw std::logic_error(
                    "BeliefSearchPool::coalesce_slots_flat_pub_u32: slot is not loaded"
                );
            }
            FlatPartBuffer* src_fb = (bk.cur_pub_buf != nullptr) ? bk.cur_pub_buf : &bk.flat_pub;
            const int n_rows = (bk.n_active > 0) ? bk.n_compacted : 0;
            if (n_rows < 0 || n_rows > src_fb->layout.b_maj) {
                throw std::logic_error(
                    "BeliefSearchPool::coalesce_slots_flat_pub_u32: slot n_compacted exceeds "
                    "source bucket"
                );
            }
            src_pubs[k] = PubBufPtrs::from(*src_fb);
            row_off[k] = total_rows;
            row_cnt[k] = n_rows;
            total_rows += n_rows;
        }
        if (total_rows > dst_bucket) {
            throw std::out_of_range(
                "BeliefSearchPool::coalesce_slots_flat_pub_u32: total rows exceed dst_bucket"
            );
        }

        FlatPartBuffer& dst = get_coalesce_pub_buf(dst_bucket);
        const PubBufPtrs dst_pub = PubBufPtrs::from(dst);
        const int work_hi = std::max(total_rows, dst.dirty_maj);
        if (work_hi > 0) {
            auto copy_range = [&](int lo, int hi) {
                const int copy_hi = std::min(hi, total_rows);
                if (lo < copy_hi) {
                    for (int k = 0; k < n_slots; ++k) {
                        if (row_cnt[k] <= 0) {
                            continue;
                        }
                        const int seg_lo = std::max(lo, row_off[k]);
                        const int seg_hi = std::min(copy_hi, row_off[k] + row_cnt[k]);
                        if (seg_lo >= seg_hi) {
                            continue;
                        }
                        copy_pub_span(
                            dst_pub,
                            seg_lo,
                            src_pubs[k],
                            seg_lo - row_off[k],
                            seg_hi - seg_lo
                        );
                    }
                }
                const int pad_lo = std::max(lo, total_rows);
                if (pad_lo < hi) {
                    zero_pub_lanes(dst_pub, pad_lo, hi);
                }
            };
            if (work_hi <= 128) {
                copy_range(0, work_hi);
            } else {
                const int max_chunk = (work_hi <= 1024) ? 16 : 32;
                const int chunk = std::max(
                    8,
                    belief_detail::compute_chunk(work_hi, pool_.num_threads(), max_chunk)
                );
                pool_.parallel_for_dynamic(work_hi, chunk, copy_range);
            }
        }
        dst.dirty_maj = total_rows;
        return dst;
    }

    // Pack first `bucket` lanes of `slot` (including priv_extra_u16 + rel_hero) into a single 1D
    // uint32 buffer matching flat_boot_slices(bucket) in parallel across `pool_`.
    FlatBootBuffer& pack_slot_flat_boot_u32(int slot, int bucket) {
        auto& bk = slot_bank(slot);
        if (bk.compact_mode) {
            throw std::logic_error(
                "BeliefSearchPool::pack_slot_flat_boot_u32: incompatible with compacted slot; "
                "reload wave first"
            );
        }
        if (bucket <= 0 || bucket > bk.capacity) {
            throw std::out_of_range("pack_slot_flat_boot_u32: bucket out of range");
        }
        FlatBootBuffer& dst = bk.get_bucket_boot_buf(bucket);
        const auto& L = dst.layout;
        u32* base = dst.flat_u32.ptr;
        const auto bu = static_cast<std::size_t>(bucket);
        const auto evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool is_packed = L.packed_tok_pub;
        auto* tok_d = is_packed ? nullptr : reinterpret_cast<u16*>(base + L.tok_pub_u16.start);
        auto* tok_meta_d =
            is_packed ? reinterpret_cast<u16*>(base + L.tok_meta_u16.start) : nullptr;
        u32* tok_tile_d = is_packed ? (base + L.tok_tile_u32.start) : nullptr;
        auto* priv_d = reinterpret_cast<u16*>(base + L.priv_extra_u16.start);
        auto* ext_d = has_ext ? reinterpret_cast<u16*>(base + L.tok_ext_u16.start) : nullptr;
        u32* ev_d = base + L.ev_u32.start;
        auto* el_d = reinterpret_cast<i32*>(base + L.meta_i32.start);
        auto* rh_d = reinterpret_cast<i32*>(base + L.meta_i32.start + bu);
        const int n_pub = std::min(bucket, bk.active_pub_bucket);
        auto copy_range = [&](int lo, int hi) {
            const int copy_hi = std::min(hi, n_pub);
            if (lo < copy_hi) {
                const auto lo_u = static_cast<std::size_t>(lo);
                const auto cnt = static_cast<std::size_t>(copy_hi - lo);
                if (is_packed) {
                    std::memcpy(
                        tok_meta_d + lo_u * static_cast<std::size_t>(kTokMetaU16Elems),
                        bk.tok_meta_u16.ptr + lo_u * static_cast<std::size_t>(kTokMetaU16Elems),
                        cnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memcpy(
                        tok_tile_d + lo_u * static_cast<std::size_t>(kTokTileU32Words),
                        bk.tok_tile_u32.ptr + lo_u * static_cast<std::size_t>(kTokTileU32Words),
                        cnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memcpy(
                        tok_d + lo_u * 39U * 128U,
                        bk.tok_pub_u16.ptr + lo_u * 39U * 128U,
                        cnt * 39U * 128U * sizeof(u16)
                    );
                }
                std::memcpy(
                    priv_d + lo_u * 39U * 16U,
                    bk.priv_extra_u16.ptr + lo_u * 39U * 16U,
                    cnt * 39U * 16U * sizeof(u16)
                );
                if (has_ext) {
                    std::memcpy(
                        ext_d + lo_u * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        bk.tok_ext_u16.ptr + lo_u * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        cnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                std::memcpy(
                    ev_d + lo_u * evu,
                    bk.events_u32.ptr + lo_u * evu,
                    cnt * evu * sizeof(u32)
                );
                std::memcpy(el_d + lo_u, bk.event_lens.ptr + lo_u, cnt * sizeof(i32));
                for (int i = lo; i < copy_hi; ++i) {
                    const auto iu = static_cast<std::size_t>(i);
                    rh_d[iu] = (bk.root_seat.ptr[iu] - bk.actor_seat.ptr[iu]) & 3;
                }
            }
            const int pad_lo = std::max(lo, n_pub);
            if (pad_lo < hi) {
                const auto plo = static_cast<std::size_t>(pad_lo);
                const auto pcnt = static_cast<std::size_t>(hi - pad_lo);
                if (is_packed) {
                    std::memset(
                        tok_meta_d + plo * static_cast<std::size_t>(kTokMetaU16Elems),
                        0,
                        pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memset(
                        tok_tile_d + plo * static_cast<std::size_t>(kTokTileU32Words),
                        0,
                        pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memset(tok_d + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
                }
                std::memset(priv_d + plo * 39U * 16U, 0, pcnt * 39U * 16U * sizeof(u16));
                if (has_ext) {
                    std::memset(
                        ext_d + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        0,
                        pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                std::memset(ev_d + plo * evu, 0, pcnt * evu * sizeof(u32));
                std::memset(el_d + plo, 0, pcnt * sizeof(i32));
                std::memset(rh_d + plo, 0, pcnt * sizeof(i32));
            }
        };
        if (bucket <= 64) {
            copy_range(0, bucket);
        } else {
            const int max_chunk = (bucket <= 1024) ? 16 : 32;
            const int raw_chunk =
                belief_detail::compute_chunk(bucket, pool_.num_threads(), max_chunk);
            const int chunk = std::max(16, (raw_chunk / 16) * 16);
            pool_.parallel_for_dynamic(bucket, chunk, copy_range);
        }
        return dst;
    }

    // Pack arbitrary selected `lane_ids[0..n_sel-1]` (including priv_extra_u16 + rel_hero) into a
    // `bucket`-sized flat_boot_slices(bucket) 1D uint32 buffer for H6 active-lane boot compaction.
    FlatBootBuffer& pack_slot_flat_boot_indexed_u32(
        int slot,
        const i32* lane_ids,
        int n_sel,
        int bucket
    ) {
        auto& bk = slot_bank(slot);
        if (bk.compact_mode) {
            throw std::logic_error(
                "BeliefSearchPool::pack_slot_flat_boot_indexed_u32: incompatible with compacted "
                "slot; reload wave first"
            );
        }
        if (bucket <= 0 || bucket > bk.capacity || n_sel < 0 || n_sel > bucket) {
            throw std::out_of_range("pack_slot_flat_boot_indexed_u32: invalid n_sel/bucket");
        }
        if (n_sel > 0 && lane_ids == nullptr) {
            throw std::invalid_argument("pack_slot_flat_boot_indexed_u32: null lane_ids");
        }
        for (int i = 0; i < n_sel; ++i) {
            const int src = lane_ids[i];
            if (src < 0 || src >= bk.active_pub_bucket) {
                throw std::out_of_range("pack_slot_flat_boot_indexed_u32: lane_id out of range");
            }
        }
        FlatBootBuffer& dst = bk.get_bucket_boot_buf(bucket);
        const auto& L = dst.layout;
        u32* base = dst.flat_u32.ptr;
        const auto bu = static_cast<std::size_t>(bucket);
        const auto evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool is_packed = L.packed_tok_pub;
        auto* tok_d = is_packed ? nullptr : reinterpret_cast<u16*>(base + L.tok_pub_u16.start);
        auto* tok_meta_d =
            is_packed ? reinterpret_cast<u16*>(base + L.tok_meta_u16.start) : nullptr;
        u32* tok_tile_d = is_packed ? (base + L.tok_tile_u32.start) : nullptr;
        auto* priv_d = reinterpret_cast<u16*>(base + L.priv_extra_u16.start);
        auto* ext_d = has_ext ? reinterpret_cast<u16*>(base + L.tok_ext_u16.start) : nullptr;
        u32* ev_d = base + L.ev_u32.start;
        auto* el_d = reinterpret_cast<i32*>(base + L.meta_i32.start);
        auto* rh_d = reinterpret_cast<i32*>(base + L.meta_i32.start + bu);
        auto copy_range = [&](int lo, int hi) {
            const int copy_hi = std::min(hi, n_sel);
            for (int i = lo; i < copy_hi; ++i) {
                const int src = lane_ids[i];
                const auto iu = static_cast<std::size_t>(i);
                const auto su = static_cast<std::size_t>(src);
                if (is_packed) {
                    std::memcpy(
                        tok_meta_d + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                        bk.tok_meta_u16.ptr + su * static_cast<std::size_t>(kTokMetaU16Elems),
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memcpy(
                        tok_tile_d + iu * static_cast<std::size_t>(kTokTileU32Words),
                        bk.tok_tile_u32.ptr + su * static_cast<std::size_t>(kTokTileU32Words),
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memcpy(
                        tok_d + iu * 39U * 128U,
                        bk.tok_pub_u16.ptr + su * 39U * 128U,
                        39U * 128U * sizeof(u16)
                    );
                }
                std::memcpy(
                    priv_d + iu * 39U * 16U,
                    bk.priv_extra_u16.ptr + su * 39U * 16U,
                    39U * 16U * sizeof(u16)
                );
                if (has_ext) {
                    std::memcpy(
                        ext_d + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        bk.tok_ext_u16.ptr + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                std::memcpy(ev_d + iu * evu, bk.events_u32.ptr + su * evu, evu * sizeof(u32));
                el_d[iu] = bk.event_lens.ptr[su];
                rh_d[iu] = (bk.root_seat.ptr[su] - bk.actor_seat.ptr[su]) & 3;
            }
            const int pad_lo = std::max(lo, n_sel);
            if (pad_lo < hi) {
                const auto plo = static_cast<std::size_t>(pad_lo);
                const auto pcnt = static_cast<std::size_t>(hi - pad_lo);
                if (is_packed) {
                    std::memset(
                        tok_meta_d + plo * static_cast<std::size_t>(kTokMetaU16Elems),
                        0,
                        pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memset(
                        tok_tile_d + plo * static_cast<std::size_t>(kTokTileU32Words),
                        0,
                        pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memset(tok_d + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
                }
                std::memset(priv_d + plo * 39U * 16U, 0, pcnt * 39U * 16U * sizeof(u16));
                if (has_ext) {
                    std::memset(
                        ext_d + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        0,
                        pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                std::memset(ev_d + plo * evu, 0, pcnt * evu * sizeof(u32));
                std::memset(el_d + plo, 0, pcnt * sizeof(i32));
                std::memset(rh_d + plo, 0, pcnt * sizeof(i32));
            }
        };
        if (bucket <= 64) {
            copy_range(0, bucket);
        } else {
            const int max_chunk = (bucket <= 1024) ? 16 : 32;
            const int raw_chunk =
                belief_detail::compute_chunk(bucket, pool_.num_threads(), max_chunk);
            const int chunk = std::max(16, (raw_chunk / 16) * 16);
            pool_.parallel_for_dynamic(bucket, chunk, copy_range);
        }
        return dst;
    }

    void encode_open_leaves_priv(int slot) {
        auto& bk = slot_bank(slot);
        const int lim = std::min(batch_size_, std::max(bk.active_pub_bucket, bk.priv_dirty_lanes));
        const int priv_chunk = belief_detail::compute_chunk(
            lim,
            pool_.num_threads(),
            (bk.n_active <= 1024 || lim <= 1024) ? 8 : 16
        );
        pool_.parallel_for_dynamic(lim, priv_chunk, [&](int lo, int hi) {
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
        bk.priv_dirty_lanes = bk.n_lanes;
    }

    SearchSlotBank& slot_bank(int slot) {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            throw std::out_of_range("BeliefSearchPool: slot out of range");
        }
        return slots_[static_cast<std::size_t>(slot)];
    }

    [[nodiscard]] const SearchSlotBank& slot_bank(int slot) const {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            throw std::out_of_range("BeliefSearchPool: slot out of range");
        }
        return slots_[static_cast<std::size_t>(slot)];
    }

    [[nodiscard]] int num_slots() const noexcept {
        return static_cast<int>(slots_.size());
    }

    [[nodiscard]] const Tables& tables() const noexcept {
        return tables_;
    }

    [[nodiscard]] const RuleConfig& rules() const noexcept {
        return rules_;
    }

    [[nodiscard]] const V72EncodeMeta& meta() const noexcept {
        return meta_;
    }

    [[nodiscard]] int batch_size() const noexcept {
        return batch_size_;
    }

    [[nodiscard]] int num_threads() const noexcept {
        return pool_.num_threads();
    }

    [[nodiscard]] int wire_version() const noexcept {
        return wire_version_;
    }

    [[nodiscard]] int max_events() const noexcept {
        return max_events_;
    }

    [[nodiscard]] bool packed_tok_pub() const noexcept {
        return packed_tok_pub_;
    }

    [[nodiscard]] WorkPool& pool() noexcept {
        return pool_;
    }

    // Reproduces start_next_round_or_end_game's exact metadata updates (score, rewards,
    // terminated, round, honba, dealer, seat_wind, current_player, step_count) on round end
    // without shuffling the next wall or dealing 4 hands that kyoku-latch immediately discards.
    static void finalize_kyoku_metadata_for_latch(State& s, const RuleConfig& rules) noexcept {
        if (s.terminated || !s.round.terminated_round) {
            return;
        }
        i32 final[kPlayers];
        final_score(s.round, final);
        const bool dealer_continues = will_dealer_continue(s);
        const bool game_end = is_game_end(s, dealer_continues, rules);
        if (game_end) {
            for (int player = 0; player < kPlayers; ++player) {
                const i32 old_score = s.round.score[player];
                s.round.score[player] = final[player];
                s.rewards[player] = static_cast<float>(
                    static_cast<double>(s.rewards[player]) +
                    static_cast<double>(final[player] - old_score)
                );
            }
            s.terminated = 1;
            return;
        }
        const int dealer = s.round.dealer;
        const int next_dealer = dealer_continues ? dealer : next_seat(dealer);
        bool any_won = false;
        for (int player = 0; player < kPlayers; ++player) {
            any_won = any_won || s.players.has_won[player] != 0;
        }
        s.current_player = static_cast<i8>(next_dealer);
        s.round.dealer = static_cast<i8>(next_dealer);
        for (int player = 0; player < kPlayers; ++player) {
            s.round.seat_wind[player] =
                static_cast<i8>((player - next_dealer + kPlayers) % kPlayers);
        }
        s.round.round = dealer_continues ? s.round.round : static_cast<i8>(s.round.round + 1);
        s.round.honba = (!any_won || dealer_continues) ? (s.round.honba + 1) : 0;
        s.round.terminated_round = false;
    }

private:
    [[nodiscard]] int compute_step_chunk(int n_work) const noexcept {
        if (n_work <= kStepSerialMaxWork) {
            return std::max(1, n_work);
        }
        const int n_threads = pool_.num_threads();
        const int eff_t = std::max(1, std::min(n_threads, (n_work + 15) / 16));
        if (eff_t < n_threads) {
            // WorkPool::parallel_for_dynamic caps woken workers to ceil(n_work / chunk) - 1.
            // Sizing chunk = ceil(n_work / eff_t) caps active threads to <= eff_t so tail plies
            // (e.g. 49..272 lanes on an 18T pool) never thrash idle workers on tiny chunks.
            return std::max(1, (n_work + eff_t - 1) / eff_t);
        }
        if (n_work <= 384) {
            return 2;
        }
        if (n_work <= 1024) {
            return 4;
        }
        return std::max(
            4,
            belief_detail::compute_chunk(n_work, n_threads, (n_work <= 2048) ? 8 : 16)
        );
    }

    // Executes one engine step. For East 1 - South 3 (round < round_limit), steps with
    // auto_round_end=false and intercepts legal kActionKyuushu abortive draws so kyoku-end
    // latch never pays for wasted next-wall shuffle or dealing. For South-4 / West
    // (round >= round_limit), steps with auto_round_end=true so renchan & West sudden-death
    // play out to exact hanchan termination (zero V_GRP approximation error on Oorasu/West).
    // Returns true iff the lane should latch.
    bool step_one_for_latch(State& s, int act, u64 seed, u32& deal) const noexcept {
        if (s.round.round >= s.round.round_limit) {
            step_with_seed(tables_, s, act, seed, deal, ecfg_);
            return s.terminated || s.truncated;
        }
        if (act == kActionKyuushu && !s.terminated && !s.truncated &&
            s.legal_action_mask[kActionKyuushu] != 0U) {
            for (int player = 0; player < kPlayers; ++player) {
                s.rewards[player] = 0.0F;
            }
            s.current_player = s.round.dealer;
            s.round.honba += 1;
            s.step_count += 1;
            return true;
        }
        const int pr = s.round.round;
        const int ph = s.round.honba;
        const int plw = vr2_detail::compute_live_wall(s);
        step_with_seed(tables_, s, act, seed, deal, ecfg_latch_);
        if (s.round.terminated_round && !s.terminated) {
            finalize_kyoku_metadata_for_latch(s, rules_);
            return true;
        }
        return vr2_detail::detect_kyoku_boundary(
            s.terminated,
            pr,
            ph,
            plw,
            s.round.round,
            s.round.honba,
            vr2_detail::compute_live_wall(s)
        );
    }

    struct RiichiUraRbPre {
        bool eligible = false;
        bool is_tsumo = false;
        int winner = -1;
        int loser = -1;
        int win_tile = -1;
        int u_sampled = -1;
        int pre_dealer = 0;
        int pre_round = 0;
        int pre_round_limit = 7;
        int pre_honba = 0;
        int pre_kyotaku = 0;
        int pre_n_kan_doras = 0;
        int pre_tot_kan = 0;
        i32 total_fan_sampled = 0;
        i32 fu = 0;
        i32 pre_score[kPlayers] = {};
    };

    // Captures minimal pre-step scoring metadata for East 1 - South 3 single-winner non-yakuman
    // non-pao Riichi wins with 1 ura-dora indicator so exact ura-dora Rao-Blackwellization can
    // average V_GRP / tobi terminal payoff over the exact unseen deck pool without touching non-win
    // plies.
    [[nodiscard]] RiichiUraRbPre capture_riichi_ura_rb_pre(const State& s, int act) const noexcept {
        RiichiUraRbPre pre{};
        if (!rules_.enable_ura_dora || s.terminated || s.truncated ||
            s.round.round >= s.round.round_limit || act < 0 || act >= kMaxActions ||
            s.legal_action_mask[act] == 0U) {
            return pre;
        }
        int w = -1;
        bool is_tsumo = false;
        if (act == kActionTsumo) {
            w = static_cast<int>(s.current_player) & 3;
            is_tsumo = true;
        } else if (act == kActionRon) {
            for (int p = 0; p < kPlayers; ++p) {
                if (s.pending_winners[p]) {
                    return pre;
                }
            }
            w = static_cast<int>(s.current_player) & 3;
        } else if (act == kActionPass) {
            int n_pend = 0;
            for (int p = 0; p < kPlayers; ++p) {
                if (s.pending_winners[p]) {
                    w = p;
                    ++n_pend;
                }
            }
            if (n_pend != 1) {
                return pre;
            }
        } else {
            return pre;
        }
        if (!s.players.riichi[w] ||
            revealed_omote_dora_count(s.round.n_kan_doras, rules_.enable_kan_dora) != 1) {
            return pre;
        }
        const int u_sampled = static_cast<int>(s.round.ura_dora_indicators[0]);
        if (u_sampled < 0 || u_sampled >= kTileTypesWithRed ||
            s.round.deck[kFirstDoraIndicatorIndex - 1] != s.round.ura_dora_indicators[0]) {
            return pre;
        }
        for (int i = 1; i < kMaxDoraIndicators; ++i) {
            if (s.round.ura_dora_indicators[i] >= 0) {
                return pre;
            }
        }
        const i32 fu = s.players.fu[w][kWinCurrentTile];
        if (fu <= 0 || (is_tsumo && is_uninterrupted_first_turn(s, s.round.next_deck_ix)) ||
            (rules_.enable_pao && pao_info(s, w, rules_).active)) {
            return pre;
        }
        const int loser = is_tsumo ? -1 : static_cast<int>(s.round.last_player);
        const int win_tile = is_tsumo ? -1 : static_cast<int>(s.round.target);
        if (!is_tsumo &&
            (loser < 0 || loser >= kPlayers || loser == w || win_tile < 0 ||
             win_tile >= kTileTypesWithRed)) {
            return pre;
        }
        const bool ippatsu = s.players.ippatsu[w] && s.players.riichi[w];
        const bool double_riichi = s.players.double_riichi[w];
        i32 total_fan = s.players.fan[w][kWinCurrentTile];
        if (is_tsumo) {
            const bool can_after_kan = s.round.can_after_kan;
            const bool is_haitei = s.round.is_haitei && !can_after_kan;
            total_fan += (can_after_kan ? 1 : 0) + (ippatsu ? 1 : 0) + (double_riichi ? 1 : 0) +
                (is_haitei ? 1 : 0);
        } else {
            const bool robbing = s.round.kan_declared;
            const bool houtei = s.round.is_haitei && !robbing;
            total_fan +=
                (ippatsu ? 1 : 0) + (double_riichi ? 1 : 0) + (robbing ? 1 : 0) + (houtei ? 1 : 0);
        }
        int tot_kan = 0;
        for (int p = 0; p < kPlayers; ++p) {
            tot_kan += static_cast<int>(s.players.n_kan[p]);
            pre.pre_score[p] = s.round.score[p];
        }
        pre.eligible = true;
        pre.is_tsumo = is_tsumo;
        pre.winner = w;
        pre.loser = loser;
        pre.win_tile = win_tile;
        pre.u_sampled = u_sampled;
        pre.pre_dealer = static_cast<int>(s.round.dealer) & 3;
        pre.pre_round = static_cast<int>(s.round.round);
        pre.pre_round_limit = static_cast<int>(s.round.round_limit);
        pre.pre_honba = s.round.honba;
        pre.pre_kyotaku = static_cast<int>(s.round.kyotaku);
        pre.pre_n_kan_doras = static_cast<int>(s.round.n_kan_doras);
        pre.pre_tot_kan = tot_kan;
        pre.total_fan_sampled = total_fan;
        pre.fu = fu;
        return pre;
    }

    // Exact analytical expectation E_u[U(scores_after(u))] over every unseen tile in s.round.deck
    // (live wall U dead wall excluding revealed omote dora & drawn rinshans, including deck[8]).
    // Falls back cleanly (returns false) on any edge-case or consistency mismatch.
    [[nodiscard]] bool try_eval_riichi_ura_rb(
        const State& s,
        const RiichiUraRbPre& pre,
        int hero,
        const float pf[4],
        float out_util4[4],
        float out_rank4[4]
    ) const noexcept {
        if (!pre.eligible) {
            return false;
        }
        int n_won = 0;
        for (int p = 0; p < kPlayers; ++p) {
            n_won += s.players.has_won[p] ? 1 : 0;
        }
        if (n_won != 1 || !s.players.has_won[pre.winner]) {
            return false;
        }
        int winner_cnt[kTileTypes] = {};
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            const int c = static_cast<int>(s.players.hand_with_red[pre.winner][t]);
            if (c > 0) {
                winner_cnt[to_tile_type(t)] += c;
            }
        }
        if (!pre.is_tsumo) {
            winner_cnt[to_tile_type(pre.win_tile)] += 1;
        }
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            const u16 meld = s.players.melds[pre.winner][slot];
            if (meld_is_empty(meld)) {
                continue;
            }
            const int target = meld_target_type(meld);
            if (meld_is_pon(meld)) {
                winner_cnt[target] += 3;
            } else if (meld_is_kan(meld)) {
                winner_cnt[target] += 4;
            } else if (meld_is_chi(meld)) {
                const int start = clamp_int(target - chi_index(meld_action(meld)), 0, 31);
                for (int off = 0; off < 3; ++off) {
                    winner_cnt[start + off] += 1;
                }
            }
        }
        const int u_hits =
            clamp_int(winner_cnt[dora_of_indicator(to_tile_type(pre.u_sampled))], 0, 4);
        const i32 base_fan = pre.total_fan_sampled - u_hits;
        if (base_fan < 1) {
            return false;
        }
        auto compute_post_scores_100 = [&](i32 basic, i32 out_sc100[kPlayers]) noexcept {
            if (pre.is_tsumo) {
                i32 pay100[kPlayers] = {};
                tsumo_payments(
                    pre.winner,
                    pre.pre_dealer,
                    basic,
                    pre.pre_honba * kHonbaPerPayer,
                    pay100
                );
                pay100[pre.winner] += kRiichiBetScore * pre.pre_kyotaku;
                for (int p = 0; p < kPlayers; ++p) {
                    out_sc100[p] = pre.pre_score[p] + pay100[p];
                }
            } else {
                const i32 pay100 =
                    win_score(basic, pre.winner == pre.pre_dealer) + pre.pre_honba * kHonbaScore;
                for (int p = 0; p < kPlayers; ++p) {
                    out_sc100[p] = pre.pre_score[p];
                }
                out_sc100[pre.loser] -= pay100;
                out_sc100[pre.winner] += pay100 + kRiichiBetScore * pre.pre_kyotaku;
            }
        };
        i32 chk_sc100[kPlayers];
        compute_post_scores_100(
            yaku_score(pre.total_fan_sampled, pre.fu, rules_.enable_kiriage_mangan),
            chk_sc100
        );
        if (!s.terminated) {
            for (int p = 0; p < kPlayers; ++p) {
                if (chk_sc100[p] != s.round.score[p]) {
                    return false;
                }
            }
        } else {
            bool any_neg = false;
            for (int p = 0; p < kPlayers; ++p) {
                any_neg = any_neg || (chk_sc100[p] < 0);
            }
            if (!rules_.enable_tobi || !any_neg) {
                return false;
            }
        }
        const bool psq = (s.round.per_seat_queues != 0U);
        const int hi_c = psq ? kFirstDrawIndex
                             : clamp_int(
                                   static_cast<int>(s.round.next_deck_ix),
                                   kDeadWallTiles - 1,
                                   kFirstDrawIndex
                               );
        int hits_cnt[5] = {};
        int total_unseen = 0;
        for (int ix = 0; ix <= hi_c; ++ix) {
            const bool drn = psq && ix >= kDeadWallTiles &&
                static_cast<u8>(s.round.deck[ix]) == kDrawnDeckSentinel;
            if (drn ||
                !deck_slot_is_unseen(
                    ix,
                    hi_c,
                    pre.pre_n_kan_doras,
                    pre.pre_tot_kan,
                    rules_.enable_kan_dora
                )) {
                continue;
            }
            const int tile = static_cast<int>(s.round.deck[ix]);
            if (tile < 0 || tile >= kTileTypesWithRed) {
                return false;
            }
            const int d = clamp_int(winner_cnt[dora_of_indicator(to_tile_type(tile))], 0, 4);
            ++hits_cnt[d];
            ++total_unseen;
        }
        if (total_unseen <= 0) {
            return false;
        }
        i32 uniq_basic[5];
        int uniq_cnt[5];
        int n_uniq = 0;
        for (int d = 0; d <= 4; ++d) {
            if (hits_cnt[d] == 0) {
                continue;
            }
            const i32 b = yaku_score(base_fan + d, pre.fu, rules_.enable_kiriage_mangan);
            if (n_uniq > 0 && uniq_basic[n_uniq - 1] == b) {
                uniq_cnt[n_uniq - 1] += hits_cnt[d];
            } else {
                uniq_basic[n_uniq] = b;
                uniq_cnt[n_uniq] = hits_cnt[d];
                ++n_uniq;
            }
        }
        const bool dealer_cont = (pre.winner == pre.pre_dealer);
        const int next_honba = dealer_cont ? (pre.pre_honba + 1) : 0;
        u8 iw[4];
        for (int p = 0; p < kPlayers; ++p) {
            iw[p] = static_cast<u8>(s.round.init_wind[p] & 3);
        }
        const AgariCertRuleParams lane_cr =
            agari_cert_rules_from_rule_config(rules_, pre.pre_round_limit, kTargetScore * 100);
        const int hero_idx = hero & 3;
        const double inv_tot = 1.0 / static_cast<double>(total_unseen);
        double exp_u4[4] = {};
        double exp_r4[4] = {};
        for (int i = 0; i < n_uniq; ++i) {
            i32 sc100[kPlayers];
            compute_post_scores_100(uniq_basic[i], sc100);
            i32 sc_pts[kPlayers];
            for (int p = 0; p < kPlayers; ++p) {
                sc_pts[p] = sc100[p] * 100;
            }
            const GrpEvalResult ev_d = vgrp_.eval_post_kyoku(
                sc_pts,
                iw,
                pre.pre_dealer,
                pre.pre_round,
                dealer_cont,
                next_honba,
                0,
                pf,
                lane_cr
            );
            const double prob = static_cast<double>(uniq_cnt[i]) * inv_tot;
            for (int rel = 0; rel < 4; ++rel) {
                exp_u4[rel] += prob * static_cast<double>(ev_d.util[(hero_idx + rel) & 3]);
            }
            for (int r = 0; r < 4; ++r) {
                exp_r4[r] += prob * static_cast<double>(ev_d.probs[hero_idx][r]);
            }
        }
        for (int rel = 0; rel < 4; ++rel) {
            out_util4[rel] = static_cast<float>(exp_u4[rel]);
        }
        for (int r = 0; r < 4; ++r) {
            out_rank4[r] = static_cast<float>(exp_r4[r]);
        }
        return true;
    }

    struct PubBufPtrs {
        u16* tok = nullptr;
        u32* tok_tile = nullptr;
        u16* tok_meta = nullptr;
        u16* ext = nullptr;
        u16* cf = nullptr;
        u32* ev = nullptr;
        i8* db = nullptr;
        i32* el = nullptr;
        i32* lc = nullptr;
        std::size_t evu = 0;
        int wire_version = kWireVersionV72;
        bool packed_tok_pub = false;
        bool has_ext = false;
        bool has_cf = false;

        static PubBufPtrs from(FlatPartBuffer& fb) noexcept {
            const auto& L = fb.layout;
            u32* base = fb.flat_u32.ptr;
            const auto bu = static_cast<std::size_t>(L.b_maj);
            const bool he = wire_has_tok_ext(L.wire_version);
            const bool hcf = wire_has_cand_feat(L.wire_version);
            PubBufPtrs p{};
            p.packed_tok_pub = L.packed_tok_pub;
            if (L.packed_tok_pub) {
                p.tok_tile = base + L.maj_tok_tile_u32.start;
                p.tok_meta = reinterpret_cast<u16*>(base + L.maj_tok_meta_u16.start);
            } else {
                p.tok = reinterpret_cast<u16*>(base + L.maj_tok_u16.start);
            }
            p.ext = he ? reinterpret_cast<u16*>(base + L.maj_tok_ext_u16.start) : nullptr;
            p.cf = hcf ? reinterpret_cast<u16*>(base + L.maj_cand_feat_u16.start) : nullptr;
            p.ev = base + L.maj_ev_u32.start;
            p.db = reinterpret_cast<i8*>(base + L.maj_desc_bk_i8.start);
            p.el = reinterpret_cast<i32*>(base + L.meta_i32.start);
            p.lc = reinterpret_cast<i32*>(base + L.meta_i32.start + bu);
            p.evu = static_cast<std::size_t>(L.max_events);
            p.wire_version = L.wire_version;
            p.has_ext = he;
            p.has_cf = hcf;
            return p;
        }
    };

    // Returns the unique legal action id in [0, kMaxActions) when the state is non-terminal,
    // non-truncated, kActionRiichi is NOT legal (the sole action that expands in
    // encode_action_descriptors_v71), and exactly one bit is set in s.legal_action_mask.
    // Every other action in [0, kMaxActions) maps 1-to-1 to a single candidate row with
    // row[kActionId] == act, guaranteeing 100% bit-exact parity with NN selection at lc == 1.
    static int single_forced_action(const State& s) noexcept {
        if (s.terminated != 0 || s.truncated != 0 || s.legal_action_mask[kActionRiichi] != 0U) {
            return -1;
        }
        int only_act = -1;
        for (int a = 0; a < kMaxActions; ++a) {
            if (s.legal_action_mask[a] != 0U) {
                if (only_act >= 0) {
                    return -1;
                }
                only_act = a;
            }
        }
        return only_act;
    }

    static int collect_newly_done_roots(SearchSlotBank& bk) {
        const int n_r =
            std::min<int>(std::max(0, bk.n_roots), static_cast<int>(bk.root_active_cnt.size()));
        for (int r = 0; r < n_r; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            if (bk.root_active_cnt[ru] == 0 && bk.root_done_emitted[ru] == 0U) {
                bk.newly_done_roots.push_back(r);
                bk.root_done_emitted[ru] = 1U;
            }
        }
        return static_cast<int>(bk.newly_done_roots.size());
    }

    bool step_and_check_latch_into(
        SearchSlotBank& bk,
        int orig_lane,
        const PubBufPtrs& pub,
        int pub_slot,
        int act,
        int hero,
        const float pf[4],
        bool final_leaf_ply = false,
        bool skip_hero_cleanup = false,
        bool auto_step_forced = false,
        bool zero_latch_payload = true,
        bool track_root_latch = false
    ) noexcept {
        static_assert(alignof(i32) >= std::atomic_ref<i32>::required_alignment);
        const auto lu = static_cast<std::size_t>(orig_lane);
        const int hero_idx = hero & 3;
        State& s = bk.states[lu];
        auto finish_latch = [&](const float u4_rel[4], const float r4_val[4]) noexcept {
            bk.active.ptr[lu] = 0U;
            bk.latched.ptr[lu] = 1U;
            bk.latched_term.ptr[lu] = s.terminated ? 1U : 0U;
            bk.leaf_util.ptr[lu] = u4_rel[0];
            std::memcpy(bk.leaf_util4.ptr + lu * 4U, u4_rel, 4U * sizeof(float));
            std::memcpy(bk.leaf_rank4.ptr + lu * 4U, r4_val, 4U * sizeof(float));
            if (track_root_latch) {
                const i32 rl = bk.lane_root_local.ptr[lu];
                if (rl >= 0 && rl < bk.n_roots) {
                    std::atomic_ref<i32>(bk.root_active_cnt[static_cast<std::size_t>(rl)])
                        .fetch_sub(1, std::memory_order_relaxed);
                }
            }
            clear_lane_pub_into(bk, orig_lane, pub, pub_slot, zero_latch_payload);
        };
        auto finish_latch_ev = [&](const GrpEvalResult& ev) noexcept {
            const float u4_rel[4] = {
                ev.util[hero_idx],
                ev.util[(hero_idx + 1) & 3],
                ev.util[(hero_idx + 2) & 3],
                ev.util[(hero_idx + 3) & 3],
            };
            finish_latch(u4_rel, ev.probs[hero_idx]);
        };
        auto step_and_maybe_latch = [&](int step_act) noexcept -> bool {
            const bool maybe_win =
                (step_act == kActionTsumo || step_act == kActionRon ||
                 (step_act == kActionPass &&
                  (s.pending_winners[0] || s.pending_winners[1] || s.pending_winners[2] ||
                   s.pending_winners[3])));
            if (!maybe_win) {
                if (!step_one_for_latch(s, step_act, bk.seeds[lu], bk.deals[lu])) {
                    return false;
                }
                const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                    rules_,
                    static_cast<int>(s.round.round_limit),
                    kTargetScore * 100
                );
                const GrpEvalResult ev = vgrp_.eval_state(s, pf, lane_cr);
                finish_latch_ev(ev);
                return true;
            }
            const RiichiUraRbPre rb_pre = capture_riichi_ura_rb_pre(s, step_act);
            if (!step_one_for_latch(s, step_act, bk.seeds[lu], bk.deals[lu])) {
                return false;
            }
            float u4_out[4] = {};
            float r4_out[4] = {};
            if (try_eval_riichi_ura_rb(s, rb_pre, hero_idx, pf, u4_out, r4_out)) {
                finish_latch(u4_out, r4_out);
            } else {
                const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                    rules_,
                    static_cast<int>(s.round.round_limit),
                    kTargetScore * 100
                );
                const GrpEvalResult ev = vgrp_.eval_state(s, pf, lane_cr);
                finish_latch_ev(ev);
            }
            return true;
        };
        if (step_and_maybe_latch(act)) {
            return false;
        }
        if (auto_step_forced && bk.max_ply.ptr[lu] <= 0) {
            for (int fstep = 0; fstep < 128; ++fstep) {
                if (skip_hero_cleanup && (s.current_player & 3) == (hero & 3)) {
                    break;
                }
                const int only_act = single_forced_action(s);
                if (only_act < 0) {
                    break;
                }
                if (step_and_maybe_latch(only_act)) {
                    return false;
                }
            }
        }
        bk.active.ptr[lu] = 1U;
        // Hero-turn discard leaves are never fed to the Actor again (cleanup freezes Hero turns,
        // final-ply Hero leaves go straight to V_pub/PrivQ/V_GRP), and discard nodes never write
        // tok_ext from the candidate loop. Keep desc_bk/legal_counts on final_leaf_ply for
        // rectangular-vs-ragged C++ parity tests while skipping O(32) v7.3 cand_feat work; during
        // Path C4 skip_hero_turn cleanup skip both desc_bk and cand_feat on newly landed Hero turns.
        const bool on_hero_discard =
            ((s.current_player & 3) == (hero & 3)) && (s.round.target < 0) && !s.round.kan_declared;
        const bool encode_desc = !(skip_hero_cleanup && on_hero_discard);
        const bool encode_cand_feat = encode_desc && !(final_leaf_ply && on_hero_discard);
        encode_lane_pub_into(bk, orig_lane, pub, pub_slot, encode_desc, encode_cand_feat);
        return true;
    }

    bool step_and_check_latch(
        SearchSlotBank& bk,
        int lane,
        int act,
        int hero,
        const float pf[4],
        bool final_leaf_ply = false,
        bool skip_hero_cleanup = false,
        bool auto_step_forced = false,
        bool zero_latch_payload = true,
        bool track_root_latch = false
    ) noexcept {
        return step_and_check_latch_into(
            bk,
            lane,
            PubBufPtrs::from(bk.flat_pub),
            lane,
            act,
            hero,
            pf,
            final_leaf_ply,
            skip_hero_cleanup,
            auto_step_forced,
            zero_latch_payload,
            track_root_latch
        );
    }

    static void clear_lane_pub_into(
        SearchSlotBank& bk,
        int orig_lane,
        const PubBufPtrs& pub,
        int pub_slot,
        bool zero_payload = true
    ) noexcept {
        const auto lu = static_cast<std::size_t>(orig_lane);
        const auto pu = static_cast<std::size_t>(pub_slot);
        if (zero_payload) {
            if (pub.packed_tok_pub) {
                std::memset(
                    pub.tok_tile + pu * static_cast<std::size_t>(kTokTileU32Words),
                    0,
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
                std::memset(
                    pub.tok_meta + pu * static_cast<std::size_t>(kTokMetaU16Elems),
                    0,
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
            } else {
                std::memset(pub.tok + pu * 39U * 128U, 0, 39U * 128U * sizeof(u16));
            }
            if (pub.has_ext) {
                std::memset(
                    pub.ext + pu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    0,
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (pub.has_cf) {
                std::memset(
                    pub.cf + pu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    0,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memset(pub.ev + pu * pub.evu, 0, pub.evu * sizeof(u32));
            std::memset(pub.db + pu * 32U * 16U, 0, 32U * 16U);
        }
        std::fill_n(bk.cand_action_id_bk.ptr + lu * 32U, 32U, -1);
        pub.el[pu] = 0;
        pub.lc[pu] = 1;
        bk.actor_seat.ptr[lu] = 0;
    }

    static void clear_lane_pub(SearchSlotBank& bk, int lane) noexcept {
        clear_lane_pub_into(bk, lane, PubBufPtrs::from(bk.flat_pub), lane);
    }

    void encode_lane_pub_into(
        SearchSlotBank& bk,
        int orig_lane,
        const PubBufPtrs& pub,
        int pub_slot,
        bool encode_desc = true,
        bool encode_cand_feat = true
    ) const noexcept {
        const auto lu = static_cast<std::size_t>(orig_lane);
        const auto pu = static_cast<std::size_t>(pub_slot);
        const State& s = bk.states[lu];
        bk.actor_seat.ptr[lu] = s.current_player & 3;
        const bool is_v73 = (pub.wire_version == kWireVersionV73);
        const bool is_v8 = (pub.wire_version == kTpuWireVersionV8);
        ShantenOutV71 sh{};
        V72SharedForV73 v73_shared{};
        V72SharedForV73* v73_shared_ptr = is_v73 ? &v73_shared : nullptr;
        u16* v8_ext_dst = (is_v8 && pub.ext != nullptr)
            ? (pub.ext + pu * static_cast<std::size_t>(kTpuTokExtFloatsV8))
            : nullptr;
        if (pub.packed_tok_pub) {
            encode_actor_tokens_v72_packed(
                tables_,
                s,
                rules_,
                meta_,
                false,
                pub.tok_tile + pu * static_cast<std::size_t>(kTokTileU32Words),
                pub.tok_meta + pu * static_cast<std::size_t>(kTokMetaU16Elems),
                &sh,
                nullptr,
                v8_ext_dst
            );
        } else {
            encode_actor_tokens_v72_fast(
                tables_,
                s,
                rules_,
                meta_,
                false,
                pub.tok + pu * 39U * 128U,
                &sh,
                v73_shared_ptr,
                v8_ext_dst
            );
        }
        u32* ev_dst = pub.ev + pu * pub.evu;
        int el = 0;
        static_assert(sizeof(PublicEventV72) == sizeof(u32), "PublicEventV72 must be 4 bytes");
        if (is_v73) {
            PublicEventV72 ev_tmp[kMaxEventsV73];
            el = encode_public_events_v73(s, ev_tmp);
            if (el > 0) {
                std::memcpy(ev_dst, ev_tmp, static_cast<std::size_t>(el) * sizeof(u32));
            }
            if (el < kMaxEventsV73) {
                std::memset(
                    ev_dst + el,
                    0,
                    static_cast<std::size_t>(kMaxEventsV73 - el) * sizeof(u32)
                );
            }
        } else {
            PublicEventV72 ev_tmp[kMaxEventsV72];
            el = encode_public_events_v72(s, ev_tmp);
            if (el > 0) {
                std::memcpy(ev_dst, ev_tmp, static_cast<std::size_t>(el) * sizeof(u32));
            }
            if (el < kMaxEventsV72) {
                std::memset(
                    ev_dst + el,
                    0,
                    static_cast<std::size_t>(kMaxEventsV72 - el) * sizeof(u32)
                );
            }
        }
        pub.el[pu] = el;
        i8* bk_d = pub.db + pu * 32U * 16U;
        i32* aids = bk.cand_action_id_bk.ptr + lu * 32U;
        int lcc = 0;
        if (encode_desc) {
            i8 d_tmp[125 * 16];
            lcc = clamp_int(
                encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp),
                0,
                32
            );
            pub.lc[pu] = std::max(lcc, 1);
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
            for (int i = 0; i < lcc; ++i) {
                aids[i] = static_cast<i32>(static_cast<u8>(d_tmp[i * 16]));
            }
            for (int i = lcc; i < 32; ++i) {
                aids[i] = -1;
            }
        } else {
            pub.lc[pu] = 1;
            std::memset(bk_d, 0, 32U * 16U);
            std::fill_n(aids, 32U, -1);
        }
        if (is_v73) {
            encode_v73_ext_and_cand_feat(
                tables_,
                s,
                rules_,
                meta_,
                sh,
                encode_cand_feat ? bk_d : nullptr,
                encode_cand_feat ? lcc : 0,
                el,
                false,
                pub.ext + pu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                pub.cf + pu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                v73_shared_ptr
            );
        }
    }

    [[nodiscard]] int select_cached_bucket(int n_act) const noexcept {
        if (n_act <= 0) {
            return 0;
        }
        int b_s = -1;
        int max_b = 0;
        for (const int bi : cached_step_buckets_) {
            if (bi > max_b) {
                max_b = bi;
            }
            if (bi >= n_act && (b_s < 0 || bi < b_s)) {
                b_s = bi;
            }
        }
        return (b_s >= 0) ? b_s : max_b;
    }

    FlatPartBuffer& get_coalesce_pub_buf(int dst_bucket) {
        for (auto& entry : coalesce_pub_cache_) {
            if (entry->layout.b_maj == dst_bucket && entry->layout.b_min == 0 &&
                entry->layout.wire_version == wire_version_ &&
                entry->layout.packed_tok_pub == packed_tok_pub_) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatPartBuffer>();
        buf->init(dst_bucket, 0, wire_version_, packed_tok_pub_);
        auto* lc_d = reinterpret_cast<i32*>(
            buf->flat_u32.ptr + buf->layout.meta_i32.start + static_cast<std::size_t>(dst_bucket)
        );
        std::fill_n(lc_d, static_cast<std::size_t>(dst_bucket), 1);
        buf->dirty_maj = 0;
        FlatPartBuffer& ref = *buf;
        coalesce_pub_cache_.push_back(std::move(buf));
        return ref;
    }

    static void copy_pub_lane(
        const PubBufPtrs& dst_pub,
        int dst_idx,
        const PubBufPtrs& src_pub,
        int src_idx
    ) noexcept {
        const auto du = static_cast<std::size_t>(dst_idx);
        const auto su = static_cast<std::size_t>(src_idx);
        if (dst_pub.packed_tok_pub) {
            copy_packed_row_256b<static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)>(
                dst_pub.tok_meta + du * static_cast<std::size_t>(kTokMetaU16Elems),
                src_pub.tok_meta + su * static_cast<std::size_t>(kTokMetaU16Elems)
            );
            copy_packed_row_256b<static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)>(
                dst_pub.tok_tile + du * static_cast<std::size_t>(kTokTileU32Words),
                src_pub.tok_tile + su * static_cast<std::size_t>(kTokTileU32Words)
            );
        } else {
            std::memcpy(
                dst_pub.tok + du * 39U * 128U,
                src_pub.tok + su * 39U * 128U,
                39U * 128U * sizeof(u16)
            );
        }
        if (dst_pub.has_ext) {
            std::memcpy(
                dst_pub.ext + du * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                src_pub.ext + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (dst_pub.has_cf) {
            std::memcpy(
                dst_pub.cf + du * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                src_pub.cf + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memcpy(
            dst_pub.ev + du * dst_pub.evu,
            src_pub.ev + su * src_pub.evu,
            dst_pub.evu * sizeof(u32)
        );
        std::memcpy(dst_pub.db + du * 32U * 16U, src_pub.db + su * 32U * 16U, 32U * 16U);
        dst_pub.el[du] = src_pub.el[su];
        dst_pub.lc[du] = std::max(src_pub.lc[su], 1);
    }

    static void copy_pub_span(
        const PubBufPtrs& dst_pub,
        int dst_lo,
        const PubBufPtrs& src_pub,
        int src_lo,
        int count
    ) noexcept {
        const auto du = static_cast<std::size_t>(dst_lo);
        const auto su = static_cast<std::size_t>(src_lo);
        const auto cnt = static_cast<std::size_t>(count);
        if (dst_pub.packed_tok_pub) {
            std::memcpy(
                dst_pub.tok_meta + du * static_cast<std::size_t>(kTokMetaU16Elems),
                src_pub.tok_meta + su * static_cast<std::size_t>(kTokMetaU16Elems),
                cnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
            std::memcpy(
                dst_pub.tok_tile + du * static_cast<std::size_t>(kTokTileU32Words),
                src_pub.tok_tile + su * static_cast<std::size_t>(kTokTileU32Words),
                cnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
        } else {
            std::memcpy(
                dst_pub.tok + du * 39U * 128U,
                src_pub.tok + su * 39U * 128U,
                cnt * 39U * 128U * sizeof(u16)
            );
        }
        if (dst_pub.has_ext) {
            std::memcpy(
                dst_pub.ext + du * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                src_pub.ext + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                cnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (dst_pub.has_cf) {
            std::memcpy(
                dst_pub.cf + du * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                src_pub.cf + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                cnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memcpy(
            dst_pub.ev + du * dst_pub.evu,
            src_pub.ev + su * src_pub.evu,
            cnt * dst_pub.evu * sizeof(u32)
        );
        std::memcpy(dst_pub.db + du * 32U * 16U, src_pub.db + su * 32U * 16U, cnt * 32U * 16U);
        std::memcpy(dst_pub.el + du, src_pub.el + su, cnt * sizeof(i32));
        for (int i = 0; i < count; ++i) {
            dst_pub.lc[du + static_cast<std::size_t>(i)] =
                std::max(src_pub.lc[su + static_cast<std::size_t>(i)], 1);
        }
    }

    static void zero_pub_lanes(const PubBufPtrs& dst_pub, int pad_lo, int pad_hi) noexcept {
        const auto plo = static_cast<std::size_t>(pad_lo);
        const auto pcnt = static_cast<std::size_t>(pad_hi - pad_lo);
        if (dst_pub.packed_tok_pub) {
            std::memset(
                dst_pub.tok_meta + plo * static_cast<std::size_t>(kTokMetaU16Elems),
                0,
                pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
            std::memset(
                dst_pub.tok_tile + plo * static_cast<std::size_t>(kTokTileU32Words),
                0,
                pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
        } else {
            std::memset(dst_pub.tok + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
        }
        if (dst_pub.has_ext) {
            std::memset(
                dst_pub.ext + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                0,
                pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (dst_pub.has_cf) {
            std::memset(
                dst_pub.cf + plo * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                0,
                pcnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memset(dst_pub.ev + plo * dst_pub.evu, 0, pcnt * dst_pub.evu * sizeof(u32));
        std::memset(dst_pub.db + plo * 32U * 16U, 0, pcnt * 32U * 16U);
        std::memset(dst_pub.el + plo, 0, pcnt * sizeof(i32));
        for (int i = pad_lo; i < pad_hi; ++i) {
            dst_pub.lc[static_cast<std::size_t>(i)] = 1;
        }
    }

    TableSet table_set_;
    Tables tables_;
    RuleConfig rules_;
    EngineConfig ecfg_;
    EngineConfig ecfg_latch_;
    V72EncodeMeta meta_;
    AgariCertRuleParams cert_rules_;
    H3Grp2Mlp vgrp_;
    int batch_size_ = 512;
    int wire_version_ = kWireVersionV72;
    int max_events_ = kMaxEventsV72;
    bool packed_tok_pub_ = false;
    WorkPool pool_;
    std::deque<SearchSlotBank> slots_;
    std::vector<std::unique_ptr<FlatPartBuffer>> coalesce_pub_cache_;
    std::vector<int> cached_step_buckets_;
    float cached_step_payoff_[4] = {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F};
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
    u64 seed = 0ULL,
    const float* b1_g_4x37 = nullptr,
    const float* b2_g_3x34 = nullptr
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
                const auto gu = static_cast<std::size_t>(g);
                const auto idx_u = static_cast<std::size_t>(idx);
                const auto& meta = metas[gu];
                const float* b1_g = b1_g_4x37 ? (b1_g_4x37 + gu * 148U) : nullptr;
                const float* b2_g = b2_g_3x34 ? (b2_g_3x34 + gu * 102U) : nullptr;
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
                        k,
                        b1_g,
                        b2_g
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

namespace belief_detail {

struct FastPrivExtraRootCtx {
    int hero = 0;
    int wall_rem = 0;
    int n_ind = 1;
    int n_sl = 0;
    int slots[kPhysicalTiles] = {};
    int ura_slot_pos[kMaxDoraIndicators] = {-1, -1, -1, -1, -1};
    int dora_mult[kTileTypes] = {};
    i8 omote_dora_i8[kTileTypes] = {};
    i8 root_omote_dora[kTileTypes] = {};
    int hero_hand[kTileTypes] = {};
    int opp_mc[3] = {};
    int opp_meld_dora[3] = {};
    int opp_meld_red[3] = {};
    u64 opp_base_fur_mask[3] = {};
    bool opp_riichi[3] = {};
    bool opp_riichi_eff[3] = {};
    bool opp_conc[3] = {};
    bool has_claim_fur_check[3] = {};
    bool claim_ron_open[3] = {};
    bool claim_is_ankan = false;
    bool claim_auto_yaku = false;
    bool is_houtei = false;
    bool any_opp_riichi = false;
    int claim_tgt = -1;
    int claim_tt = -1;
};

inline void build_fast_priv_extra_root_ctx(
    const State& root,
    const RuleConfig& rules,
    FastPrivExtraRootCtx& ctx
) noexcept {
    ctx = FastPrivExtraRootCtx{};
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        ctx.ura_slot_pos[i] = -1;
    }
    const int hero = static_cast<int>(root.current_player) & 3;
    ctx.hero = hero;
    const int ld = static_cast<int>(root.round.last_deck_ix);
    const int nd = static_cast<int>(root.round.next_deck_ix);
    ctx.wall_rem = clamp_int(nd - ld + 1, 0, 70);
    ctx.is_houtei = root.round.is_haitei || live_wall_is_empty(root);

    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(root.players.n_kan[p]);
    }
    tot_kan = std::min(tot_kan, kMaxKansPerRound);
    const int n_kan_doras = static_cast<int>(root.round.n_kan_doras);
    const int n_dora = revealed_omote_dora_count(n_kan_doras, rules.enable_kan_dora);
    ctx.n_ind = n_dora;
    const int next_ix = clamp_int(nd, -1, kPhysicalTiles - 1);
    const bool psq = (root.round.per_seat_queues != 0U);
    const int hi_c = psq ? kFirstDrawIndex : next_ix;
    int n_sl = 0;
    for (int d = 0; d <= hi_c; ++d) {
        const bool drn =
            psq && d >= kDeadWallTiles && static_cast<u8>(root.round.deck[d]) == kDrawnDeckSentinel;
        if (!drn && deck_slot_is_unseen(d, hi_c, n_kan_doras, tot_kan, rules.enable_kan_dora)) {
            if ((d & 1) == 0 && d < kFirstDoraIndicatorIndex) {
                const int ui = (kFirstDoraIndicatorIndex - 1 - d) >> 1;
                if (ui >= 0 && ui < n_dora && ui < kMaxDoraIndicators) {
                    ctx.ura_slot_pos[ui] = n_sl;
                }
            }
            ctx.slots[n_sl++] = d;
        }
    }
    ctx.n_sl = n_sl;

    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(root.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int df = v72_detail::dora_next_face(to_tile_type(di));
            ++ctx.dora_mult[df];
            ++ctx.omote_dora_i8[df];
        }
    }
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(root.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++ctx.root_omote_dora[dora_of_indicator(to_tile_type(di))];
        }
    }
    for (int f = 0; f < kTileTypes; ++f) {
        ctx.hero_hand[f] = static_cast<int>(root.players.hand[hero][f]);
    }

    const int tgt = root.round.target;
    const bool has_tgt = (tgt >= 0 && tgt < kTileTypesWithRed);
    const bool kan_decl = root.round.kan_declared;
    const int last_p = root.round.last_player;
    const bool claim_valid = has_tgt && last_p >= 0 && last_p < kPlayers;
    const int dist_h = claim_valid ? ((hero - last_p + 4) & 3) : 0;
    const int tt = has_tgt ? to_tile_type(tgt) : -1;
    const bool h_ron = (root.legal_action_mask[kActionRon] != 0U);
    ctx.claim_tgt = tgt;
    ctx.claim_tt = tt;
    ctx.claim_auto_yaku = root.round.is_haitei || kan_decl;
    if (claim_valid && kan_decl) {
        for (int m = 0; m < std::min<int>(root.players.meld_counts[last_p], kMaxMelds); ++m) {
            const u16 mw = root.players.melds[last_p][m];
            ctx.claim_is_ankan |=
                (!meld_is_empty(mw) && meld_target_type(mw) == tt && meld_is_closed_kan(mw));
        }
    }

    const bool use_red = rules.use_red_fives;
    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        const int op_mc = static_cast<int>(root.players.meld_counts[op]);
        ctx.opp_mc[o] = op_mc;
        ctx.opp_riichi[o] = root.players.riichi[op];
        ctx.opp_riichi_eff[o] = root.players.riichi[op] || root.players.riichi_declared[op];
        ctx.any_opp_riichi |= ctx.opp_riichi[o];
        ctx.opp_conc[o] = root.players.is_hand_concealed[op];
        int meld_dora = 0;
        int meld_red = 0;
        for (int m = 0; m < op_mc && m < kMaxMelds; ++m) {
            const u16 mw = root.players.melds[op][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                meld_dora += ctx.dora_mult[lo] + ctx.dora_mult[lo + 1] + ctx.dora_mult[lo + 2];
            } else if (tf >= 0 && tf < kTileTypes) {
                const int mult = meld_is_kan(mw) ? 4 : 3;
                meld_dora += mult * ctx.dora_mult[tf];
            }
            if (use_red && meld_contains_red(mw)) {
                ++meld_red;
            }
        }
        ctx.opp_meld_dora[o] = meld_dora;
        ctx.opp_meld_red[o] = meld_red;

        u64 rmask = 0ULL;
        for (int i = 0; i < std::min<int>(root.players.discard_counts[op], kMaxRiverTiles); ++i) {
            const u16 e = root.players.river[op][i];
            if (e != kEmptyRiver) {
                rmask |=
                    1ULL << static_cast<u32>(to_tile_type(static_cast<int>(e & kRiverTileMask)));
            }
        }
        for_each_river_overflow_discard(root, op, [&](int t, bool /*claimed*/) {
            rmask |= 1ULL << static_cast<u32>(to_tile_type(t));
        });
        const u64 pr_disc = compute_opp_pass_furiten_mask(root, op);
        ctx.opp_base_fur_mask[o] = rmask | pr_disc;
        ctx.has_claim_fur_check[o] = claim_valid && op != last_p;
        ctx.claim_ron_open[o] = h_ron && (((op - last_p + 4) & 3) > dist_h);
    }
}

// 100% bit-exact fast path for inject_world_into_state_cpu + encode_priv_extra_v72
// when privq_factorization_a=true and !compute_dealin (zero State copy, zero deck shuffle).
inline void encode_priv_extra_from_world_fast(
    const Tables& tables,
    const RuleConfig& rules,
    const State& root,
    const FastPrivExtraRootCtx& ctx,
    const u8* w4x37,
    u16* out_extra_39x16
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    std::memset(
        out_extra_39x16,
        0,
        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
    );
    auto put = [&](int row, int col16, float v) {
        out_extra_39x16[row * kTpuPrivExtraColsV72 + col16] = float_to_bfloat16_bits(v);
    };

    int wall_bag[kTileTypes] = {};
    u32 unseen_red_mask = 0U;
    const u8* wbag = w4x37 + 111U;
    int wr = 0;
    const int n_sl = ctx.n_sl;
    for (int t = 0; t < kTileTypesWithRed && wr < n_sl; ++t) {
        const int take = std::min<int>(static_cast<int>(wbag[t]), n_sl - wr);
        if (take > 0) {
            wall_bag[to_tile_type(t)] += take;
            if (is_red_tile(t)) {
                unseen_red_mask |= static_cast<u32>(1U << static_cast<u32>(t - 34));
            }
            wr += take;
        }
    }
    const int wall_red5 = ((unseen_red_mask & 1U) ? 1 : 0) + ((unseen_red_mask & 2U) ? 1 : 0) +
        ((unseen_red_mask & 4U) ? 1 : 0);

    i8 opp_h34[3][kTileTypes] = {};
    u64 opp_waits[3] = {};
    int opp_sh_arr[3] = {};
    int opp_dora_arr[3] = {};
    int opp_red_arr[3] = {};
    int opp_wait_live_arr[3] = {};
    bool opp_fur_arr[3] = {};
    bool opp_tenpai_arr[3] = {};
    int hero_deal_in_to_opp[3] = {};
    int total_opp_tenpai = 0;
    int n_opps_iishanten = 0;
    int n_opps_dama_tenpai = 0;
    bool any_opp_furiten_tenpai = false;
    int sum_opp_dora_plus_red = 0;
    int max_opp_dora_plus_red = 0;
    int min_opp_shanten = 14;
    int sum_opp_live_waits = 0;
    int sum_opp_red5 = 0;

    for (int o = 0; o < 3; ++o) {
        const u8* src = w4x37 + static_cast<std::size_t>(o) * 37U;
        i8 h37[kTileTypesWithRed];
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            h37[t] = static_cast<i8>(src[t]);
        }
        int opp_dora = ctx.opp_meld_dora[o];
        for (int f = 0; f < kTileTypes; ++f) {
            const int rf = red_slot(f);
            const int cnt = static_cast<int>(src[f]) + ((rf >= 0) ? static_cast<int>(src[rf]) : 0);
            opp_h34[o][f] = static_cast<i8>(cnt);
            opp_dora += cnt * ctx.dora_mult[f];
        }
        const int red_cnt = ctx.opp_meld_red[o] + static_cast<int>(src[34]) +
            static_cast<int>(src[35]) + static_cast<int>(src[36]);

        u64 wmask = 0ULL;
        u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        int tot = 0;
        const bool packed = swar::pack_hand37(h37, hm, hp, hs, hz, tot);
        const bool plausibly_13 = (tot == 1 || tot == 4 || tot == 7 || tot == 10 || tot == 13);
        if (tables.hand_bits != nullptr && tables.suit_flags != nullptr && packed && plausibly_13 &&
            !swar::fast_kokushi_candidate(hm, hp, hs)) {
            wmask = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        } else {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, h37, cw);
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        opp_waits[o] = wmask;

        const int opp_sh = vr2_detail::shanten_counts34_fast(tables, opp_h34[o], ctx.opp_mc[o]);
        const bool tenpai = (wmask != 0ULL);
        bool fur = ((wmask & ctx.opp_base_fur_mask[o]) != 0ULL);
        if (!fur && ctx.has_claim_fur_check[o] &&
            ((wmask >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL) {
            bool ank_ok = true;
            if (ctx.claim_is_ankan) {
                u8 h34_u8[34];
                for (int f = 0; f < 34; ++f) {
                    h34_u8[f] = static_cast<u8>(opp_h34[o][f]);
                }
                ank_ok = rules.enable_kokushi_ankan_chankan && ctx.opp_mc[o] == 0 &&
                    ((kokushi_mask(h34_u8) >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL;
            }
            if (ank_ok) {
                if (!ctx.claim_ron_open[o]) {
                    fur = true;
                } else if (!ctx.claim_auto_yaku) {
                    const int op = (ctx.hero + 1 + o) & 3;
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37,
                        ctx.claim_tgt,
                        true,
                        ctx.omote_dora_i8
                    );
                    if (!yv.has_yaku) {
                        fur = true;
                    }
                }
            }
        }

        int opp_wait_live = 0;
        int deal_in_o = 0;
        for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
            const int f = std::countr_zero(m);
            opp_wait_live += wall_bag[f];
            if (!fur) {
                deal_in_o += ctx.hero_hand[f];
            }
        }

        opp_sh_arr[o] = opp_sh;
        opp_dora_arr[o] = opp_dora;
        opp_red_arr[o] = red_cnt;
        opp_wait_live_arr[o] = opp_wait_live;
        opp_fur_arr[o] = fur;
        opp_tenpai_arr[o] = tenpai;
        hero_deal_in_to_opp[o] = deal_in_o;

        if (tenpai) {
            ++total_opp_tenpai;
            if (!ctx.opp_riichi[o] && ctx.opp_conc[o]) {
                ++n_opps_dama_tenpai;
            }
            if (fur) {
                any_opp_furiten_tenpai = true;
            }
        }
        if (opp_sh == 1) {
            ++n_opps_iishanten;
        }
        const int dr = opp_dora + red_cnt;
        sum_opp_dora_plus_red += dr;
        if (dr > max_opp_dora_plus_red) {
            max_opp_dora_plus_red = dr;
        }
        if (opp_sh < min_opp_shanten) {
            min_opp_shanten = opp_sh;
        }
        sum_opp_live_waits += opp_wait_live;
        sum_opp_red5 += red_cnt;
    }

    int hero_deal_in_cnt = 0;
    int hero_nonfuriten_deal_in_cnt = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        bool any_opp_wait = false;
        bool any_nf_danger = false;
        bool any_rii_wait = false;
        bool any_dama_wait = false;
        int max_dora_wait = 0;
        for (int o = 0; o < 3; ++o) {
            put(f, o, static_cast<float>(opp_h34[o][f]) * 0.25F);
            const bool w = ((opp_waits[o] >> static_cast<u32>(f)) & 1ULL) != 0ULL;
            put(f, 4 + o, w ? 1.0F : 0.0F);
            const bool nfd = w && !opp_fur_arr[o];
            put(f, 8 + o, nfd ? 1.0F : 0.0F);
            if (w) {
                any_opp_wait = true;
                if (ctx.opp_riichi[o]) {
                    any_rii_wait = true;
                } else if (ctx.opp_conc[o]) {
                    any_dama_wait = true;
                }
            }
            if (nfd) {
                any_nf_danger = true;
                const int dr = opp_dora_arr[o] + opp_red_arr[o];
                if (dr > max_dora_wait) {
                    max_dora_wait = dr;
                }
            }
        }
        put(f, 3, static_cast<float>(wall_bag[f]) * 0.25F);
        put(f, 11, any_nf_danger ? 1.0F : 0.0F);
        put(f, 12, clampf(static_cast<float>(max_dora_wait) * 0.125F, 0.0F, 1.0F));
        put(f, 13, any_rii_wait ? 1.0F : 0.0F);
        put(f, 14, any_dama_wait ? 1.0F : 0.0F);
        if (any_opp_wait) {
            hero_deal_in_cnt += ctx.hero_hand[f];
        }
        if (any_nf_danger) {
            hero_nonfuriten_deal_in_cnt += ctx.hero_hand[f];
        }
    }

    for (int o = 0; o < 3; ++o) {
        const int row = 35 + o;
        put(row, 0, clampf(fdiv_exact(static_cast<float>(opp_sh_arr[o]), 7.0F), 0.0F, 1.0F));
        put(row, 1, clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F));
        put(row, 2, opp_tenpai_arr[o] ? 1.0F : 0.0F);
        put(row, 3, opp_fur_arr[o] ? 1.0F : 0.0F);
        put(row, 4, clampf(fdiv_exact(static_cast<float>(opp_red_arr[o]), 3.0F), 0.0F, 1.0F));
        put(row, 5, clampf(static_cast<float>(opp_dora_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row, 7, clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
        put(row,
            8,
            clampf(fdiv_exact(static_cast<float>(hero_deal_in_to_opp[o]), 14.0F), 0.0F, 1.0F));
        put(row, 9, opp_sh_arr[o] == 1 ? 1.0F : 0.0F);
        put(row, 10, (opp_tenpai_arr[o] && !ctx.opp_riichi[o] && ctx.opp_conc[o]) ? 1.0F : 0.0F);
        put(row,
            11,
            clampf(static_cast<float>(opp_dora_arr[o] + opp_red_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row,
            12,
            !opp_fur_arr[o]
                ? clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F)
                : 0.0F);
    }

    put(34, 0, clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
    put(34, 4, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(34, 8, hero_nonfuriten_deal_in_cnt > 0 ? 1.0F : 0.0F);
    put(34, 9, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put(34, 10, clampf(static_cast<float>(sum_opp_dora_plus_red) * 0.125F, 0.0F, 1.0F));
    put(34, 11, clampf(fdiv_exact(static_cast<float>(max_opp_dora_plus_red), 6.0F), 0.0F, 1.0F));
    put(34, 12, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(34, 13, any_opp_furiten_tenpai ? 1.0F : 0.0F);

    put(38, 0, clampf(fdiv_exact(static_cast<float>(wall_red5), 3.0F), 0.0F, 1.0F));
    put(38, 1, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(38, 2, fdiv_exact(static_cast<float>(ctx.wall_rem), 70.0F));
    put(38, 8, clampf(fdiv_exact(static_cast<float>(min_opp_shanten), 7.0F), 0.0F, 1.0F));
    put(38, 9, clampf(static_cast<float>(sum_opp_live_waits) * (1.0F / 32.0F), 0.0F, 1.0F));
    put(38, 10, clampf(fdiv_exact(static_cast<float>(sum_opp_red5), 3.0F), 0.0F, 1.0F));
    put(38, 11, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(38, 12, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put(38, 13, any_opp_furiten_tenpai ? 1.0F : 0.0F);
}

struct FastDealInGameCtx {
    const H3Grp2Mlp* vgrp = nullptr;
    const float* pf = nullptr;
    AgariCertRuleParams cr_g{};
    u8 iw[4] = {};
    float bu_g = 0.0F;
    bool do_ron_u = false;
};

struct FastDealInAccum {
    int* hits_34 = nullptr;
    float* pts_34 = nullptr;
    float* du_34 = nullptr;
    float* up_34 = nullptr;
    float* dur_3 = nullptr;
};

// Bit-exact zero-copy SWAR DealIn evaluator (skips State copy, full deck rewrite, and
// encode_priv_extra_v72; computes world ura-dora on stack only when a live Riichi wait scores).
inline u64 eval_world_dealin_swar(
    const Tables& tables,
    const RuleConfig& rules,
    const State& root,
    const FastPrivExtraRootCtx& ctx,
    const FastDealInGameCtx& gctx,
    const u8* w4x37,
    u64 wseed,
    const FastDealInAccum& acc
) noexcept {
    i8 h37[3][kTileTypesWithRed];
    u64 wmask[3] = {};
    bool opp_live[3] = {};
    bool any_live = false;
    bool need_ura = false;
    for (int o = 0; o < 3; ++o) {
        const u8* src = w4x37 + static_cast<std::size_t>(o) * 37U;
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            h37[o][t] = static_cast<i8>(src[t]);
        }
        u64 wm = 0ULL;
        u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        int tot = 0;
        const bool packed = swar::pack_hand37(h37[o], hm, hp, hs, hz, tot);
        const bool plausibly_13 = (tot == 1 || tot == 4 || tot == 7 || tot == 10 || tot == 13);
        if (tables.hand_bits != nullptr && tables.suit_flags != nullptr && packed && plausibly_13 &&
            !swar::fast_kokushi_candidate(hm, hp, hs)) {
            wm = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        } else {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, h37[o], cw);
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wm |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        wmask[o] = wm;
        if (wm == 0ULL) {
            continue;
        }
        bool fur = ((wm & ctx.opp_base_fur_mask[o]) != 0ULL);
        if (!fur && ctx.has_claim_fur_check[o] &&
            ((wm >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL) {
            bool ank_ok = true;
            if (ctx.claim_is_ankan) {
                u8 h34_u8[34];
                fold34(src, h34_u8);
                ank_ok = rules.enable_kokushi_ankan_chankan && ctx.opp_mc[o] == 0 &&
                    ((kokushi_mask(h34_u8) >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL;
            }
            if (ank_ok) {
                if (!ctx.claim_ron_open[o]) {
                    fur = true;
                } else if (!ctx.claim_auto_yaku) {
                    const int op = (ctx.hero + 1 + o) & 3;
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37[o],
                        ctx.claim_tgt,
                        true,
                        ctx.root_omote_dora
                    );
                    if (!yv.has_yaku) {
                        fur = true;
                    }
                }
            }
        }
        if (!fur) {
            opp_live[o] = true;
            any_live = true;
            if (ctx.opp_riichi_eff[o]) {
                need_ura = true;
            }
        }
    }
    if (!any_live) {
        return 0ULL;
    }

    const int hero = ctx.hero;
    if (!gctx.do_ron_u) {
        u64 rm_any = 0ULL;
        for (int o = 0; o < 3; ++o) {
            if (!opp_live[o]) {
                continue;
            }
            const int op = (hero + 1 + o) & 3;
            for (u64 wm = wmask[o] & ~rm_any; wm != 0ULL; wm &= wm - 1ULL) {
                const int t = std::countr_zero(wm);
                if (!ctx.is_houtei && !ctx.opp_riichi_eff[o]) {
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37[o],
                        t,
                        true,
                        ctx.root_omote_dora
                    );
                    if (!yv.has_yaku) {
                        continue;
                    }
                }
                rm_any |= 1ULL << static_cast<u32>(t);
            }
        }
        if (acc.hits_34 != nullptr) {
            for (u64 m = rm_any; m != 0ULL; m &= m - 1ULL) {
                ++acc.hits_34[std::countr_zero(m)];
            }
        }
        return rm_any;
    }

    i8 dora_riichi[kTileTypes];
    if (need_ura) {
        std::memcpy(dora_riichi, ctx.root_omote_dora, kTileTypes);
        if (rules.enable_ura_dora) {
            i8 deck_sl[kPhysicalTiles];
            const u8* wbag = w4x37 + 111U;
            int wr = 0;
            const int n_sl = std::clamp(ctx.n_sl, 0, kPhysicalTiles);
            for (int t = 0; t < kTileTypesWithRed && wr < n_sl; ++t) {
                const int cnt = std::min(static_cast<int>(wbag[t]), n_sl - wr);
                for (int j = 0; j < cnt; ++j) {
                    deck_sl[wr + j] = static_cast<i8>(t);
                }
                wr += cnt;
            }
            if (wr == n_sl) {
                WallRng rng = wall_rng_init(wseed, 0U);
                for (int i = wr - 1; i > 0; --i) {
                    std::swap(deck_sl[i], deck_sl[rng_below(rng, static_cast<u32>(i + 1))]);
                }
                for (int i = 0; i < ctx.n_ind; ++i) {
                    const int pos = ctx.ura_slot_pos[i];
                    if (pos < 0 || pos >= wr) {
                        continue;
                    }
                    const int ura_t = static_cast<int>(deck_sl[pos]);
                    if (ura_t >= 0 && ura_t < kTileTypesWithRed) {
                        dora_riichi[dora_of_indicator(to_tile_type(ura_t))] += 1;
                    }
                }
            }
        }
    }

    const int dlr = root.round.dealer & 3;
    const int rnd = root.round.round;
    const int hb = root.round.honba;
    const int kyo = root.round.kyotaku;
    u64 rm[3] = {};
    u64 yak_m[3] = {};
    i32 p100[3][34] = {};
    i32 p100r[3][3] = {};
    i32 yak_fan[3][34] = {};
    for (int o = 0; o < 3; ++o) {
        if (!opp_live[o]) {
            continue;
        }
        const int op = (hero + 1 + o) & 3;
        const bool rii = ctx.opp_riichi_eff[o];
        const bool dr = root.players.double_riichi[op];
        const bool ipp = root.players.ippatsu[op] && rii;
        const bool op_dlr = (op == dlr);
        const i8* dora = rii ? dora_riichi : ctx.root_omote_dora;
        for (u64 wm = wmask[o]; wm != 0ULL; wm &= wm - 1ULL) {
            const int t = std::countr_zero(wm);
            const YakuValue yv =
                eval_seat_yaku(tables, rules, root, op, h37[o], t, true, dora, rii);
            if (!yv.has_yaku && !ctx.is_houtei) {
                continue;
            }
            const bool yak = (yv.has_yaku && yv.fu == 0);
            const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
            const i32 fan = yv.fan + (yak ? 0 : (ipp + dr + (ctx.is_houtei ? 1 : 0)));
            p100[o][t] = win_score(yaku_score(fan, fu, rules.enable_kiriage_mangan), op_dlr);
            rm[o] |= 1ULL << static_cast<u32>(t);
            if (yak) {
                yak_m[o] |= 1ULL << static_cast<u32>(t);
                yak_fan[o][t] = fan;
            }
            if (const int sr = red_suit(t); sr >= 0) {
                const i32 fr = yak ? fan : (fan + (rules.use_red_fives ? 1 : 0));
                p100r[o][sr] = win_score(yaku_score(fr, fu, rules.enable_kiriage_mangan), op_dlr);
            }
        }
    }

    const u64 any_rm = rm[0] | rm[1] | rm[2];
    if (any_rm == 0ULL) {
        return 0ULL;
    }

    auto eval_ron = [&](int t, bool red5, int sr, float& paid, float& u_post) {
        const u64 bit = 1ULL << static_cast<u32>(t);
        const int nw = ((rm[0] & bit) != 0ULL) + ((rm[1] & bit) != 0ULL) + ((rm[2] & bit) != 0ULL);
        i32 sc[4];
        for (int p = 0; p < 4; ++p) {
            sc[p] = root.round.score[p] * 100;
        }
        if (nw >= 3 && rules.allow_double_ron && rules.enable_special_abortive_draw &&
            rules.enable_triple_ron_abort) {
            paid = 0.0F;
            u_post = gctx.vgrp->eval_mlp_only(sc, gctx.iw, rnd, hb + 1, kyo, gctx.pf, gctx.cr_g)
                         .util[hero];
            return;
        }
        bool first = true;
        bool dw = false;
        int tot = 0;
        for (int o = 0; o < 3; ++o) {
            if ((rm[o] & bit) == 0ULL) {
                continue;
            }
            const int op = (hero + 1 + o) & 3;
            const int score_pts = (red5 && sr >= 0 ? p100r[o][sr] : p100[o][t]) * 100;
            const int hb_pts = (first || rules.multi_ron_all_honba) ? hb * 300 : 0;
            const int kyo_pts = first ? kyo * 1000 : 0;
            const bool is_yak = ((yak_m[o] & bit) != 0ULL);
            tot += apply_analytical_ron_payment(
                root,
                rules,
                op,
                hero,
                dlr,
                score_pts,
                hb_pts,
                kyo_pts,
                is_yak,
                is_yak ? yak_fan[o][t] : 0,
                sc
            );
            dw = dw || (op == dlr);
            first = false;
            if (!rules.allow_double_ron) {
                break;
            }
        }
        paid = static_cast<float>(tot);
        u_post = gctx.vgrp
                     ->eval_post_kyoku(
                         sc,
                         gctx.iw,
                         dlr,
                         rnd,
                         dw,
                         dw ? (hb + 1) : 0,
                         0,
                         gctx.pf,
                         gctx.cr_g
                     )
                     .util[hero];
    };

    const bool accum_mode = (acc.hits_34 != nullptr);
    for (u64 m = any_rm; m != 0ULL; m &= m - 1ULL) {
        const int t = std::countr_zero(m);
        float paid = 0.0F, up = 0.0F;
        eval_ron(t, false, -1, paid, up);
        if (accum_mode) {
            ++acc.hits_34[t];
            acc.pts_34[t] += paid;
            acc.up_34[t] += up;
            acc.du_34[t] += (up - gctx.bu_g);
        } else {
            acc.pts_34[t] = paid;
            acc.up_34[t] = up;
            acc.du_34[t] = up - gctx.bu_g;
        }
        if (const int sr = red_suit(t); sr >= 0) {
            float pr = 0.0F, upr = 0.0F;
            eval_ron(t, true, sr, pr, upr);
            if (accum_mode) {
                acc.dur_3[sr] += (upr - gctx.bu_g);
            } else {
                acc.dur_3[sr] = upr - gctx.bu_g;
            }
        }
    }
    return any_rm;
}

// Exact omote-only Ron base-point packing in world_phys_u32 word[3]:
//   bits  0.. 1: max_ron_tier   (0=none, 1=<800bp, 2=800..1999bp, 3=>=2000bp Mangan+)
//   bits  2.. 3: mean_ron_tier  (tier of integer mean_bp = sum_bp / n_lr)
//   bits  4..13: max_ron_bp_10  (min(max_bp / 10, 1023U); Yakuman 8000 -> 800 exact)
//   bits 14..23: mean_ron_bp_10 (min(mean_bp / 10, 1023U))
//   bits 24..27: n_lr_waits     (min(n_lr, 15U))
//   bit  28:     has_yakuman    (1U if max_bp >= 8000)
//   bits 29..31: reserved (0U)
inline constexpr u32 kWorldPhysW3MaxTierShift = 0U;
inline constexpr u32 kWorldPhysW3MeanTierShift = 2U;
inline constexpr u32 kWorldPhysW3MaxBp10Shift = 4U;
inline constexpr u32 kWorldPhysW3MeanBp10Shift = 14U;
inline constexpr u32 kWorldPhysW3NLrWaitsShift = 24U;
inline constexpr u32 kWorldPhysW3HasYakumanShift = 28U;
inline constexpr u32 kWorldPhysW3TierMask = 0x3U;
inline constexpr u32 kWorldPhysW3Bp10Mask = 0x3FFU;
inline constexpr u32 kWorldPhysW3NLrMask = 0xFU;
inline constexpr i32 kRonTier2MinBp = 800;
inline constexpr i32 kRonTier3MinBp = 2000;
inline constexpr i32 kRonYakumanMinBp = 8000;

[[nodiscard]] constexpr u8 ron_bp_to_tier(i32 bp) noexcept {
    if (bp <= 0) {
        return 0U;
    }
    if (bp < kRonTier2MinBp) {
        return 1U;
    }
    if (bp < kRonTier3MinBp) {
        return 2U;
    }
    return 3U;
}

[[nodiscard]] constexpr u32 pack_world_phys_word3(i32 max_bp, i32 sum_bp, u32 n_lr) noexcept {
    if (n_lr == 0U || max_bp <= 0) {
        return 0U;
    }
    const i32 mean_bp = sum_bp / static_cast<i32>(n_lr);
    const u32 max_t = static_cast<u32>(ron_bp_to_tier(max_bp));
    const u32 mean_t = static_cast<u32>(ron_bp_to_tier(mean_bp));
    const u32 max_bp10 =
        std::min<u32>(static_cast<u32>(std::max<i32>(0, max_bp) / 10), kWorldPhysW3Bp10Mask);
    const u32 mean_bp10 =
        std::min<u32>(static_cast<u32>(std::max<i32>(0, mean_bp) / 10), kWorldPhysW3Bp10Mask);
    const u32 n_lr_clamped = std::min<u32>(n_lr, kWorldPhysW3NLrMask);
    const u32 has_yak = (max_bp >= kRonYakumanMinBp) ? 1U : 0U;
    return (max_t << kWorldPhysW3MaxTierShift) | (mean_t << kWorldPhysW3MeanTierShift) |
        (max_bp10 << kWorldPhysW3MaxBp10Shift) | (mean_bp10 << kWorldPhysW3MeanBp10Shift) |
        (n_lr_clamped << kWorldPhysW3NLrWaitsShift) | (has_yak << kWorldPhysW3HasYakumanShift);
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_max_tier(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3MaxTierShift) & kWorldPhysW3TierMask;
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_mean_tier(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3MeanTierShift) & kWorldPhysW3TierMask;
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_max_bp10(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3MaxBp10Shift) & kWorldPhysW3Bp10Mask;
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_mean_bp10(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3MeanBp10Shift) & kWorldPhysW3Bp10Mask;
}

[[nodiscard]] constexpr u32 unpack_world_phys_w3_n_lr_waits(u32 w3) noexcept {
    return (w3 >> kWorldPhysW3NLrWaitsShift) & kWorldPhysW3NLrMask;
}

[[nodiscard]] constexpr bool unpack_world_phys_w3_has_yakuman(u32 w3) noexcept {
    return ((w3 >> kWorldPhysW3HasYakumanShift) & 1U) != 0U;
}

// Compute exact omote-only Ron basic points for opponent `op` winning on normal tile `face`
// (zero ura-dora dependence; returns 0 when hand lacks a legal Ron yaku).
inline i32 eval_omote_ron_bp(
    const mahcu::Tables& tables,
    const mahcu::RuleConfig& rules,
    const mahcu::State& root,
    int op,
    const i8* h37,
    int face,
    bool rii_eff,
    bool is_houtei,
    const i8* omote_dora_i8,
    YakuValue* out_yv = nullptr
) noexcept {
    const YakuValue yv =
        eval_seat_yaku(tables, rules, root, op, h37, face, true, omote_dora_i8, rii_eff);
    if (out_yv != nullptr) {
        *out_yv = yv;
    }
    if (!yv.has_yaku && !is_houtei) {
        return 0;
    }
    const bool yak = (yv.has_yaku && yv.fu == 0);
    const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
    const bool dr = (root.players.double_riichi[op] != 0) && rii_eff;
    const bool ipp = (root.players.ippatsu[op] != 0) && rii_eff;
    const i32 bonus_fan = (ipp ? 1 : 0) + (dr ? 1 : 0) + (is_houtei ? 1 : 0);
    const i32 fan = yv.fan + (yak ? 0 : bonus_fan);
    return yaku_score(fan, fu, rules.enable_kiriage_mangan);
}

// Zero-copy SWAR per-world opponent physics extractor for InfoNCE belief supervision.
// Packs 3 opponents x 4 u32 words (12 u32 total) into out_3x4:
//   word[0]: can_win_34 low 32 bits (faces 0..31)
//   word[1]: legal_ron_34 low 32 bits (faces 0..31; 0 when furiten or yakuless)
//   word[2]: bit0..1=can_win_34[32..33], bit2..3=legal_ron_34[32..33], bit4=tenpai,
//            bit5=furiten, bit6=has_ron_yaku, bit7=riichi, bits8..15=shanten[0..8],
//            bits16..23=wait_live[0..32], bits24..31=(dora+red)[0..16]
//   word[3]: exact omote-only Ron base-point packing (pack_world_phys_word3; 0 if no legal Ron)
inline void compute_world_physics_one(
    const mahcu::Tables& tables,
    const mahcu::RuleConfig& rules,
    const mahcu::State& root,
    const FastPrivExtraRootCtx& ctx,
    const u8* w4x37,
    u32* out_3x4
) noexcept {
    int wall_bag[kTileTypes] = {};
    const u8* wbag = w4x37 + 111U;
    int wr = 0;
    const int n_sl = ctx.n_sl;
    for (int t = 0; t < kTileTypesWithRed && wr < n_sl; ++t) {
        const int take = std::min<int>(static_cast<int>(wbag[t]), n_sl - wr);
        if (take > 0) {
            wall_bag[to_tile_type(t)] += take;
            wr += take;
        }
    }

    for (int o = 0; o < 3; ++o) {
        const int op = (ctx.hero + 1 + o) & 3;
        const u8* src = w4x37 + static_cast<std::size_t>(o) * 37U;
        i8 h37[kTileTypesWithRed];
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            const int lim = (t >= kTileTypes) ? 1 : 4;
            h37[t] = static_cast<i8>(std::clamp(static_cast<int>(src[t]), 0, lim));
        }
        i8 opp_h34[kTileTypes] = {};
        int opp_dora = ctx.opp_meld_dora[o];
        for (int f = 0; f < kTileTypes; ++f) {
            const int rf = red_slot(f);
            const int red = (rf >= 0) ? static_cast<int>(h37[rf]) : 0;
            const int cnt = std::clamp(static_cast<int>(h37[f]) + red, 0, 4);
            h37[f] = static_cast<i8>(cnt - red);
            opp_h34[f] = static_cast<i8>(cnt);
            opp_dora += cnt * ctx.dora_mult[f];
        }
        const int red_cnt = ctx.opp_meld_red[o] + static_cast<int>(h37[34]) +
            static_cast<int>(h37[35]) + static_cast<int>(h37[36]);

        u64 wmask = 0ULL;
        u32 hm = 0U;
        u32 hp = 0U;
        u32 hs = 0U;
        u32 hz = 0U;
        int tot = 0;
        const bool packed = swar::pack_hand37(h37, hm, hp, hs, hz, tot);
        const bool plausibly_13 = (tot == 1 || tot == 4 || tot == 7 || tot == 10 || tot == 13);
        if (tables.hand_bits != nullptr && tables.suit_flags != nullptr && packed && plausibly_13 &&
            !swar::fast_kokushi_candidate(hm, hp, hs)) {
            wmask = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        } else {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, h37, cw);
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
        }

        const int opp_sh = vr2_detail::shanten_counts34_fast(tables, opp_h34, ctx.opp_mc[o]);
        const bool tenpai = (wmask != 0ULL);
        bool fur = ((wmask & ctx.opp_base_fur_mask[o]) != 0ULL);
        if (!fur && ctx.has_claim_fur_check[o] &&
            ((wmask >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL) {
            bool ank_ok = true;
            if (ctx.claim_is_ankan) {
                u8 h34_u8[34];
                for (int f = 0; f < 34; ++f) {
                    h34_u8[f] = static_cast<u8>(opp_h34[f]);
                }
                ank_ok = rules.enable_kokushi_ankan_chankan && ctx.opp_mc[o] == 0 &&
                    ((kokushi_mask(h34_u8) >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL;
            }
            if (ank_ok) {
                if (!ctx.claim_ron_open[o]) {
                    fur = true;
                } else if (!ctx.claim_auto_yaku) {
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37,
                        ctx.claim_tgt,
                        true,
                        ctx.omote_dora_i8
                    );
                    if (!yv.has_yaku) {
                        fur = true;
                    }
                }
            }
        }

        int opp_wait_live = 0;
        for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
            const int f = std::countr_zero(m);
            opp_wait_live += wall_bag[f];
        }

        u64 ron_yaku_wmask = 0ULL;
        i32 max_ron_bp = 0;
        i32 sum_ron_bp = 0;
        u32 n_lr_waits = 0U;
        if (tenpai) {
            const bool rii = ctx.opp_riichi_eff[o];
            if (rii || ctx.is_houtei) {
                ron_yaku_wmask = wmask;
                if (!fur) {
                    for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
                        const int f = std::countr_zero(m);
                        const i32 bp = eval_omote_ron_bp(
                            tables,
                            rules,
                            root,
                            op,
                            h37,
                            f,
                            rii,
                            ctx.is_houtei,
                            ctx.omote_dora_i8
                        );
                        if (bp > max_ron_bp) {
                            max_ron_bp = bp;
                        }
                        sum_ron_bp += bp;
                        ++n_lr_waits;
                    }
                }
            } else {
                for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
                    const int f = std::countr_zero(m);
                    YakuValue yv{};
                    const i32 bp = eval_omote_ron_bp(
                        tables,
                        rules,
                        root,
                        op,
                        h37,
                        f,
                        false,
                        false,
                        ctx.omote_dora_i8,
                        &yv
                    );
                    if (yv.has_yaku) {
                        ron_yaku_wmask |= 1ULL << static_cast<u32>(f);
                        if (!fur) {
                            if (bp > max_ron_bp) {
                                max_ron_bp = bp;
                            }
                            sum_ron_bp += bp;
                            ++n_lr_waits;
                        }
                    }
                }
            }
        }
        const u64 legal_ron_wmask = fur ? 0ULL : ron_yaku_wmask;

        u32* dst = out_3x4 + static_cast<std::size_t>(o) * 4U;
        dst[0] = static_cast<u32>(wmask & 0xFFFFFFFFULL);
        dst[1] = static_cast<u32>(legal_ron_wmask & 0xFFFFFFFFULL);
        dst[2] = static_cast<u32>((wmask >> 32U) & 1ULL) |
            (static_cast<u32>((wmask >> 33U) & 1ULL) << 1U) |
            (static_cast<u32>((legal_ron_wmask >> 32U) & 1ULL) << 2U) |
            (static_cast<u32>((legal_ron_wmask >> 33U) & 1ULL) << 3U) | (tenpai ? (1U << 4U) : 0U) |
            (fur ? (1U << 5U) : 0U) | ((ron_yaku_wmask != 0ULL) ? (1U << 6U) : 0U) |
            (ctx.opp_riichi_eff[o] ? (1U << 7U) : 0U) |
            (static_cast<u32>(std::clamp(opp_sh, 0, 8)) << 8U) |
            (static_cast<u32>(std::clamp(opp_wait_live, 0, 32)) << 16U) |
            (static_cast<u32>(std::clamp(opp_dora + red_cnt, 0, 16)) << 24U);
        dst[3] = pack_world_phys_word3(max_ron_bp, sum_ron_bp, n_lr_waits);
    }
}

inline void compute_true_ron_settlement_one(
    const mahcu::Tables& tables,
    const mahcu::RuleConfig& rules,
    const mahcu::State& root,
    u8* out_tier_3x34,
    float* out_pts_3x34,
    u8* out_opp_dlr_3,
    u8* out_opp_rii_3,
    u8& out_valid
) noexcept {
    std::memset(out_tier_3x34, 0, 102U * sizeof(u8));
    std::memset(out_pts_3x34, 0, 102U * sizeof(float));
    out_opp_dlr_3[0] = out_opp_dlr_3[1] = out_opp_dlr_3[2] = 0U;
    out_opp_rii_3[0] = out_opp_rii_3[1] = out_opp_rii_3[2] = 0U;
    out_valid = 0U;
    if (root.terminated != 0) {
        return;
    }

    const int hero = static_cast<int>(root.current_player) & 3;
    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            if (static_cast<int>(root.players.hand_with_red[op][t]) < 0) {
                return;
            }
        }
    }

    FastPrivExtraRootCtx ctx{};
    build_fast_priv_extra_root_ctx(root, rules, ctx);
    out_valid = 1U;

    const int dlr = static_cast<int>(root.round.dealer) & 3;
    const int honba_pts = std::max<int>(0, static_cast<int>(root.round.honba)) * 300;

    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        const bool op_dlr = (op == dlr);
        const bool rii = ctx.opp_riichi_eff[o];
        out_opp_dlr_3[o] = op_dlr ? 1U : 0U;
        out_opp_rii_3[o] = rii ? 1U : 0U;

        i8 h37[kTileTypesWithRed];
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            const int lim = (t >= kTileTypes) ? 1 : 4;
            h37[t] = static_cast<i8>(
                std::clamp(static_cast<int>(root.players.hand_with_red[op][t]), 0, lim)
            );
        }
        i8 opp_h34[kTileTypes] = {};
        for (int f = 0; f < kTileTypes; ++f) {
            const int rf = red_slot(f);
            const int red = (rf >= 0) ? static_cast<int>(h37[rf]) : 0;
            const int cnt = std::clamp(static_cast<int>(h37[f]) + red, 0, 4);
            h37[f] = static_cast<i8>(cnt - red);
            opp_h34[f] = static_cast<i8>(cnt);
        }

        u64 wmask = 0ULL;
        u32 hm = 0U;
        u32 hp = 0U;
        u32 hs = 0U;
        u32 hz = 0U;
        int tot = 0;
        const bool packed = swar::pack_hand37(h37, hm, hp, hs, hz, tot);
        const bool plausibly_13 = (tot == 1 || tot == 4 || tot == 7 || tot == 10 || tot == 13);
        if (tables.hand_bits != nullptr && tables.suit_flags != nullptr && packed && plausibly_13 &&
            !swar::fast_kokushi_candidate(hm, hp, hs)) {
            wmask = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        } else {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, h37, cw);
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        if (wmask == 0ULL) {
            continue;
        }

        bool fur = (root.players.furiten_by_discard[op] != 0) ||
            (root.players.furiten_by_pass[op] != 0) || ((wmask & ctx.opp_base_fur_mask[o]) != 0ULL);
        if (!fur && ctx.has_claim_fur_check[o] &&
            ((wmask >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL) {
            bool ank_ok = true;
            if (ctx.claim_is_ankan) {
                u8 h34_u8[34];
                for (int f = 0; f < 34; ++f) {
                    h34_u8[f] = static_cast<u8>(opp_h34[f]);
                }
                ank_ok = rules.enable_kokushi_ankan_chankan && ctx.opp_mc[o] == 0 &&
                    ((kokushi_mask(h34_u8) >> static_cast<u32>(ctx.claim_tt)) & 1ULL) != 0ULL;
            }
            if (ank_ok) {
                if (!ctx.claim_ron_open[o]) {
                    fur = true;
                } else if (!ctx.claim_auto_yaku) {
                    const YakuValue yv = eval_seat_yaku(
                        tables,
                        rules,
                        root,
                        op,
                        h37,
                        ctx.claim_tgt,
                        true,
                        ctx.omote_dora_i8
                    );
                    if (!yv.has_yaku) {
                        fur = true;
                    }
                }
            }
        }
        if (fur) {
            continue;
        }

        const std::size_t row_off = static_cast<std::size_t>(o) * 34U;
        for (u64 m = wmask; m != 0ULL; m &= m - 1ULL) {
            const int f = std::countr_zero(m);
            const i32 bp = eval_omote_ron_bp(
                tables,
                rules,
                root,
                op,
                h37,
                f,
                rii,
                ctx.is_houtei,
                ctx.omote_dora_i8
            );
            if (bp <= 0) {
                continue;
            }
            const std::size_t idx = row_off + static_cast<std::size_t>(f);
            out_tier_3x34[idx] = ron_bp_to_tier(bp);
            out_pts_3x34[idx] = static_cast<float>(win_score(bp, op_dlr) * 100 + honba_pts);
        }
    }
}

}  // namespace belief_detail

using belief_detail::compute_world_physics_one;
using belief_detail::kRonTier2MinBp;
using belief_detail::kRonTier3MinBp;
using belief_detail::kRonYakumanMinBp;
using belief_detail::kWorldPhysW3Bp10Mask;
using belief_detail::kWorldPhysW3HasYakumanShift;
using belief_detail::kWorldPhysW3MaxBp10Shift;
using belief_detail::kWorldPhysW3MaxTierShift;
using belief_detail::kWorldPhysW3MeanBp10Shift;
using belief_detail::kWorldPhysW3MeanTierShift;
using belief_detail::kWorldPhysW3NLrMask;
using belief_detail::kWorldPhysW3NLrWaitsShift;
using belief_detail::kWorldPhysW3TierMask;
using belief_detail::pack_world_phys_word3;
using belief_detail::ron_bp_to_tier;
using belief_detail::unpack_world_phys_w3_has_yakuman;
using belief_detail::unpack_world_phys_w3_max_bp10;
using belief_detail::unpack_world_phys_w3_max_tier;
using belief_detail::unpack_world_phys_w3_mean_bp10;
using belief_detail::unpack_world_phys_w3_mean_tier;
using belief_detail::unpack_world_phys_w3_n_lr_waits;

struct WorldPhysicsBatchResult {
    int G = 0;
    int K = 0;
    AlignedSlab<u32> phys_u32;
};

struct TrueRonSettlementBatchResult {
    int G = 0;
    AlignedSlab<u8> ron_tier_u8;  // [G, 3, 34]
    AlignedSlab<float> ron_pts_f32;  // [G, 3, 34]
    AlignedSlab<u8> opp_is_dealer_u8;  // [G, 3]
    AlignedSlab<u8> opp_is_riichi_u8;  // [G, 3]
    AlignedSlab<u8> valid_u8;  // [G]
};

// Offline supervised label & diagnostic extractor over full ground-truth MahCu states.
// Evaluates exact omote-only Ron settlement (zero ura-dora shuffle) for each relative
// opponent o in {0,1,2} and normal discard face f in {0..33}. NEVER call at inference!
inline TrueRonSettlementBatchResult compute_true_ron_settlement_batch(
    BeliefSearchPool& sp,
    const mahcu::State* roots,
    int G,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) {
    if (G < 0) {
        throw std::invalid_argument("compute_true_ron_settlement_batch: G must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("compute_true_ron_settlement_batch: null roots");
    }
    TrueRonSettlementBatchResult out{};
    out.G = G;
    if (G == 0) {
        return out;
    }
    const auto gu_tot = static_cast<std::size_t>(G);
    out.ron_tier_u8.allocate(gu_tot * 102U);
    out.ron_pts_f32.allocate(gu_tot * 102U);
    out.opp_is_dealer_u8.allocate(gu_tot * 3U);
    out.opp_is_riichi_u8.allocate(gu_tot * 3U);
    out.valid_u8.allocate(gu_tot);

    const Tables& tables = sp.tables();
    auto run_range = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            belief_detail::compute_true_ron_settlement_one(
                tables,
                rules,
                roots[g],
                out.ron_tier_u8.ptr + gu * 102U,
                out.ron_pts_f32.ptr + gu * 102U,
                out.opp_is_dealer_u8.ptr + gu * 3U,
                out.opp_is_riichi_u8.ptr + gu * 3U,
                out.valid_u8.ptr[gu]
            );
        }
    };
    if (G >= 8) {
        sp.pool().parallel_for_dynamic(
            G,
            belief_detail::compute_chunk(G, sp.num_threads(), 4),
            run_range
        );
    } else {
        run_range(0, G);
    }
    return out;
}

inline TrueRonSettlementBatchResult compute_true_ron_settlement_batch(
    BeliefSearchPool& sp,
    const std::vector<mahcu::State>& roots,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) {
    return compute_true_ron_settlement_batch(
        sp,
        roots.data(),
        static_cast<int>(roots.size()),
        rules
    );
}

inline WorldPhysicsBatchResult compute_world_physics_batch(
    BeliefSearchPool& sp,
    const mahcu::State* roots,
    int G,
    const u8* worlds_4x37,
    int K,
    const u8* world_valid = nullptr,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument("compute_world_physics_batch: G and K must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("compute_world_physics_batch: null roots");
    }
    if (G > 0 && K > 0 && worlds_4x37 == nullptr) {
        throw std::invalid_argument("compute_world_physics_batch: null worlds_4x37");
    }
    WorldPhysicsBatchResult out{};
    out.G = G;
    out.K = K;
    if (G == 0 || K == 0) {
        return out;
    }
    const auto gu_tot = static_cast<std::size_t>(G);
    const std::size_t total_u = gu_tot * static_cast<std::size_t>(K);
    out.phys_u32.allocate(total_u * 12U);

    const Tables& tables = sp.tables();
    std::vector<belief_detail::FastPrivExtraRootCtx> root_ctxs(gu_tot);
    auto build_ctxs = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            belief_detail::build_fast_priv_extra_root_ctx(
                roots[g],
                rules,
                root_ctxs[static_cast<std::size_t>(g)]
            );
        }
    };
    if (G >= 8) {
        sp.pool().parallel_for_dynamic(
            G,
            belief_detail::compute_chunk(G, sp.num_threads(), 4),
            build_ctxs
        );
    } else {
        build_ctxs(0, G);
    }

    const int total = G * K;
    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), (total <= 1024) ? 8 : 16),
        [&](int lo, int hi) {
            for (int idx = lo; idx < hi; ++idx) {
                const auto idx_u = static_cast<std::size_t>(idx);
                u32* dst = out.phys_u32.ptr + idx_u * 12U;
                if (world_valid != nullptr && world_valid[idx_u] == 0U) {
                    std::memset(dst, 0, 12U * sizeof(u32));
                    continue;
                }
                const int g = idx / K;
                const auto gu = static_cast<std::size_t>(g);
                compute_world_physics_one(
                    tables,
                    rules,
                    roots[g],
                    root_ctxs[gu],
                    worlds_4x37 + idx_u * 148U,
                    dst
                );
            }
        }
    );
    return out;
}

struct InjectWorldsBatchResult {
    int G = 0;
    int K = 0;
    AlignedSlab<u16> priv_extra_u16;
    AlignedSlab<float> deal_in_prob;
    AlignedSlab<float> expected_ron_pts;
    AlignedSlab<float> ron_util_delta;
    AlignedSlab<float> ron_util_delta_red5;
    AlignedSlab<float> oorasu_ron_ev;
};

inline InjectWorldsBatchResult inject_worlds_priv_extra_and_dealin_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const u8* worlds_g_k_4x37,
    const u8* world_valid_g_k,
    int K,
    u64 seed = 0ULL,
    bool compute_dealin = true,
    const float payoff[4] = kDefaultPayoffPl120,
    bool compute_ron_util = true,
    bool encode_priv_extra = true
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
    const auto gu_tot = static_cast<std::size_t>(G);
    out.deal_in_prob.allocate(gu_tot * 34U);
    out.expected_ron_pts.allocate(gu_tot * 34U);
    out.ron_util_delta.allocate(gu_tot * 34U);
    out.ron_util_delta_red5.allocate(gu_tot * 3U);
    out.oorasu_ron_ev.allocate(gu_tot * 34U);
    if (K == 0 || (!compute_dealin && !encode_priv_extra)) {
        return out;
    }
    const std::size_t total_u = gu_tot * static_cast<std::size_t>(K);
    if (encode_priv_extra) {
        out.priv_extra_u16.allocate(total_u * 39U * 16U);
    }

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    const int total = G * K;
    if (!compute_dealin) {
        std::vector<belief_detail::FastPrivExtraRootCtx> root_ctxs(gu_tot);
        auto build_ctxs = [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                belief_detail::build_fast_priv_extra_root_ctx(
                    roots[g],
                    rules,
                    root_ctxs[static_cast<std::size_t>(g)]
                );
            }
        };
        if (G >= 8) {
            sp.pool().parallel_for_dynamic(
                G,
                belief_detail::compute_chunk(G, sp.num_threads(), 4),
                build_ctxs
            );
        } else {
            build_ctxs(0, G);
        }
        sp.pool().parallel_for_dynamic(
            total,
            belief_detail::compute_chunk(total, sp.num_threads(), (total <= 1024) ? 8 : 16),
            [&](int lo, int hi) {
                for (int idx = lo; idx < hi; ++idx) {
                    const int g = idx / K;
                    const auto gu = static_cast<std::size_t>(g);
                    const auto idx_u = static_cast<std::size_t>(idx);
                    u16* const dst_u16 = out.priv_extra_u16.ptr + idx_u * 39U * 16U;
                    if (world_valid_g_k != nullptr && world_valid_g_k[idx_u] == 0U) {
                        std::memset(
                            dst_u16,
                            0,
                            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                                sizeof(u16)
                        );
                        continue;
                    }
                    belief_detail::encode_priv_extra_from_world_fast(
                        tables,
                        rules,
                        roots[g],
                        root_ctxs[gu],
                        worlds_g_k_4x37 + idx_u * 148U,
                        dst_u16
                    );
                }
            }
        );
        return out;
    }

    const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
    const H3Grp2Mlp& vgrp = sp.vgrp();
    const bool do_ron_u = compute_ron_util;

    if (!encode_priv_extra) {
        const auto ku = static_cast<std::size_t>(K);
        if (G >= std::max(8, sp.num_threads() * 4)) {
            sp.pool().parallel_for_dynamic(
                G,
                belief_detail::compute_chunk(G, sp.num_threads(), 4),
                [&](int lo, int hi) {
                    belief_detail::FastPrivExtraRootCtx ctx;
                    for (int g = lo; g < hi; ++g) {
                        const auto gu = static_cast<std::size_t>(g);
                        const State& root = roots[g];
                        const int hero = root.current_player & 3;
                        belief_detail::build_fast_priv_extra_root_ctx(root, rules, ctx);

                        int nv = 0;
                        bool filt = false;
                        const u8* wv_g = world_valid_g_k ? (world_valid_g_k + gu * ku) : nullptr;
                        if (wv_g != nullptr) {
                            for (int k = 0; k < K; ++k) {
                                nv += (wv_g[k] != 0U) ? 1 : 0;
                            }
                            if (nv > 0) {
                                filt = true;
                            }
                        }
                        const int vcnt = filt ? nv : K;

                        belief_detail::FastDealInGameCtx gctx{};
                        gctx.vgrp = &vgrp;
                        gctx.pf = pf;
                        gctx.do_ron_u = do_ron_u;
                        if (do_ron_u) {
                            gctx.cr_g = agari_cert_rules_from_rule_config(
                                rules,
                                static_cast<int>(root.round.round_limit),
                                kTargetScore * 100
                            );
                            for (int p = 0; p < 4; ++p) {
                                gctx.iw[p] = static_cast<u8>(root.round.init_wind[p] & 3);
                            }
                            gctx.bu_g = vgrp.eval_state(root, pf, gctx.cr_g).util[hero];
                        }

                        int hits[34] = {};
                        float pts_sum[34] = {};
                        float du_sum[34] = {};
                        float up_sum[34] = {};
                        float dur_sum[3] = {};
                        const belief_detail::FastDealInAccum
                            acc{hits, pts_sum, du_sum, up_sum, dur_sum};
                        const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                        const std::size_t base = gu * ku;
                        for (int k = 0; k < K; ++k) {
                            if (filt && wv_g[k] == 0U) {
                                continue;
                            }
                            const u64 wseed =
                                splitmix64(g_seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL));
                            (void)belief_detail::eval_world_dealin_swar(
                                tables,
                                rules,
                                root,
                                ctx,
                                gctx,
                                worlds_g_k_4x37 + (base + static_cast<std::size_t>(k)) * 148U,
                                wseed,
                                acc
                            );
                        }

                        const float inv_k = 1.0F / static_cast<float>(std::max(1, vcnt));
                        float* dst_di = out.deal_in_prob.ptr + gu * 34U;
                        float* dst_pts = out.expected_ron_pts.ptr + gu * 34U;
                        float* dst_du = out.ron_util_delta.ptr + gu * 34U;
                        float* dst_ev = out.oorasu_ron_ev.ptr + gu * 34U;
                        float* dst_dur = out.ron_util_delta_red5.ptr + gu * 3U;
                        for (int t = 0; t < 34; ++t) {
                            dst_di[t] = static_cast<float>(hits[t]) * inv_k;
                            if (do_ron_u) {
                                dst_pts[t] = (hits[t] > 0)
                                    ? (pts_sum[t] / static_cast<float>(hits[t]))
                                    : 0.0F;
                                dst_du[t] = du_sum[t] * inv_k;
                                dst_ev[t] = (hits[t] > 0)
                                    ? (up_sum[t] / static_cast<float>(hits[t]))
                                    : gctx.bu_g;
                            } else {
                                dst_pts[t] = 0.0F;
                                dst_du[t] = 0.0F;
                                dst_ev[t] = 0.0F;
                            }
                        }
                        for (int sr = 0; sr < 3; ++sr) {
                            dst_dur[sr] = do_ron_u ? (dur_sum[sr] * inv_k) : 0.0F;
                        }
                    }
                }
            );
            return out;
        }

        std::vector<belief_detail::FastPrivExtraRootCtx> root_ctxs(gu_tot);
        std::vector<belief_detail::FastDealInGameCtx> game_ctxs(gu_tot);
        std::vector<int> valid_cnt(gu_tot, K);
        std::vector<u8> use_filt(gu_tot, 0U);
        for (int g = 0; g < G; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const State& r = roots[g];
            const int hero = r.current_player & 3;
            belief_detail::build_fast_priv_extra_root_ctx(r, rules, root_ctxs[gu]);
            if (world_valid_g_k != nullptr) {
                int nv = 0;
                const u8* wv_g = world_valid_g_k + gu * ku;
                for (int k = 0; k < K; ++k) {
                    nv += (wv_g[k] != 0U) ? 1 : 0;
                }
                if (nv > 0) {
                    use_filt[gu] = 1U;
                    valid_cnt[gu] = nv;
                }
            }
            auto& gctx = game_ctxs[gu];
            gctx.vgrp = &vgrp;
            gctx.pf = pf;
            gctx.do_ron_u = do_ron_u;
            if (do_ron_u) {
                gctx.cr_g = agari_cert_rules_from_rule_config(
                    rules,
                    static_cast<int>(r.round.round_limit),
                    kTargetScore * 100
                );
                for (int p = 0; p < 4; ++p) {
                    gctx.iw[p] = static_cast<u8>(r.round.init_wind[p] & 3);
                }
                gctx.bu_g = vgrp.eval_state(r, pf, gctx.cr_g).util[hero];
            }
        }
        std::vector<u64> world_dealin_mask(total_u, 0ULL);
        std::vector<float> world_pts;
        std::vector<float> world_du;
        std::vector<float> world_upost;
        std::vector<float> world_du_r5;
        if (do_ron_u) {
            world_pts.assign(total_u * 34U, 0.0F);
            world_du.assign(total_u * 34U, 0.0F);
            world_upost.assign(total_u * 34U, 0.0F);
            world_du_r5.assign(total_u * 3U, 0.0F);
        }
        sp.pool().parallel_for_dynamic(
            total,
            belief_detail::compute_chunk(total, sp.num_threads(), (total <= 1024) ? 8 : 16),
            [&](int lo, int hi) {
                for (int idx = lo; idx < hi; ++idx) {
                    const int g = idx / K;
                    const int k = idx % K;
                    const auto gu = static_cast<std::size_t>(g);
                    const auto idx_u = static_cast<std::size_t>(idx);
                    if (world_valid_g_k != nullptr && use_filt[gu] != 0U &&
                        world_valid_g_k[idx_u] == 0U) {
                        continue;
                    }
                    const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                    const u64 wseed =
                        splitmix64(g_seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL));
                    const belief_detail::FastDealInAccum acc{
                        nullptr,
                        do_ron_u ? (world_pts.data() + idx_u * 34U) : nullptr,
                        do_ron_u ? (world_du.data() + idx_u * 34U) : nullptr,
                        do_ron_u ? (world_upost.data() + idx_u * 34U) : nullptr,
                        do_ron_u ? (world_du_r5.data() + idx_u * 3U) : nullptr
                    };
                    world_dealin_mask[idx_u] = belief_detail::eval_world_dealin_swar(
                        tables,
                        rules,
                        roots[g],
                        root_ctxs[gu],
                        game_ctxs[gu],
                        worlds_g_k_4x37 + idx_u * 148U,
                        wseed,
                        acc
                    );
                }
            }
        );
        for (int g = 0; g < G; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            int hits[34] = {};
            float pts_sum[34] = {};
            float du_sum[34] = {};
            float up_sum[34] = {};
            float dur_sum[3] = {};
            const std::size_t base = gu * ku;
            for (int k = 0; k < K; ++k) {
                const std::size_t wk = base + static_cast<std::size_t>(k);
                const u64 mask = world_dealin_mask[wk];
                for (u64 m = mask; m != 0ULL; m &= m - 1ULL) {
                    const int t = std::countr_zero(m);
                    ++hits[t];
                    if (do_ron_u) {
                        pts_sum[t] += world_pts[wk * 34U + static_cast<std::size_t>(t)];
                        du_sum[t] += world_du[wk * 34U + static_cast<std::size_t>(t)];
                        up_sum[t] += world_upost[wk * 34U + static_cast<std::size_t>(t)];
                        if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                            dur_sum[sr] += world_du_r5[wk * 3U + static_cast<std::size_t>(sr)];
                        }
                    }
                }
            }
            const float inv_k = 1.0F / static_cast<float>(std::max(1, valid_cnt[gu]));
            float* dst_di = out.deal_in_prob.ptr + gu * 34U;
            float* dst_pts = out.expected_ron_pts.ptr + gu * 34U;
            float* dst_du = out.ron_util_delta.ptr + gu * 34U;
            float* dst_ev = out.oorasu_ron_ev.ptr + gu * 34U;
            float* dst_dur = out.ron_util_delta_red5.ptr + gu * 3U;
            for (int t = 0; t < 34; ++t) {
                dst_di[t] = static_cast<float>(hits[t]) * inv_k;
                if (do_ron_u) {
                    dst_pts[t] = (hits[t] > 0) ? (pts_sum[t] / static_cast<float>(hits[t])) : 0.0F;
                    dst_du[t] = du_sum[t] * inv_k;
                    dst_ev[t] = (hits[t] > 0) ? (up_sum[t] / static_cast<float>(hits[t]))
                                              : game_ctxs[gu].bu_g;
                } else {
                    dst_pts[t] = 0.0F;
                    dst_du[t] = 0.0F;
                    dst_ev[t] = 0.0F;
                }
            }
            for (int sr = 0; sr < 3; ++sr) {
                dst_dur[sr] = do_ron_u ? (dur_sum[sr] * inv_k) : 0.0F;
            }
        }
        return out;
    }

    std::vector<int> valid_cnt(gu_tot, K);
    std::vector<u8> use_filt(gu_tot, 0U);
    std::vector<float> base_u(gu_tot, 0.0F);
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        if (world_valid_g_k != nullptr) {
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
        if (do_ron_u) {
            const State& r = roots[g];
            const int hero = r.current_player & 3;
            const AgariCertRuleParams cr_g = agari_cert_rules_from_rule_config(
                rules,
                static_cast<int>(r.round.round_limit),
                kTargetScore * 100
            );
            base_u[gu] = vgrp.eval_state(r, pf, cr_g).util[hero];
        }
    }

    std::vector<u64> world_dealin_mask(total_u, 0ULL);
    std::vector<float> world_pts;
    std::vector<float> world_du;
    std::vector<float> world_upost;
    std::vector<float> world_du_r5;
    if (do_ron_u) {
        world_pts.assign(total_u * 34U, 0.0F);
        world_du.assign(total_u * 34U, 0.0F);
        world_upost.assign(total_u * 34U, 0.0F);
        world_du_r5.assign(total_u * 3U, 0.0F);
    }

    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), 8),
        [&](int lo, int hi) {
            for (int idx = lo; idx < hi; ++idx) {
                const int g = idx / K;
                const int k = idx % K;
                const auto gu = static_cast<std::size_t>(g);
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

                if (world_valid_g_k != nullptr && use_filt[gu] != 0U &&
                    world_valid_g_k[idx_u] == 0U) {
                    continue;
                }
                i8 ind[kMaxDoraIndicators];
                i8 ura[kMaxDoraIndicators];
                i8 drows[2][kTileTypes] = {};
                dora_indicators_for_state(st, ind, ura);
                dora_rows(rules, ind, ura, drows);
                const bool is_houtei = root.round.is_haitei || live_wall_is_empty(root);
                if (!do_ron_u) {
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
                    continue;
                }

                const int dlr = root.round.dealer & 3;
                const int rnd = root.round.round;
                const int hb = root.round.honba;
                const int kyo = root.round.kyotaku;
                const AgariCertRuleParams cr_g = agari_cert_rules_from_rule_config(
                    rules,
                    static_cast<int>(root.round.round_limit),
                    kTargetScore * 100
                );
                u8 iw[4];
                for (int p = 0; p < 4; ++p) {
                    iw[p] = static_cast<u8>(root.round.init_wind[p] & 3);
                }
                u64 rm[3] = {};
                u64 yak_m[3] = {};
                i32 p100[3][34] = {};
                i32 p100r[3][3] = {};
                i32 yak_fan[3][34] = {};
                for (int o = 0; o < 3; ++o) {
                    const int op = (hero + 1 + o) & 3;
                    if (is_furiten(st.players, op)) {
                        continue;
                    }
                    const bool rii = st.players.riichi[op];
                    const bool dr = st.players.double_riichi[op];
                    const bool ipp = st.players.ippatsu[op] && rii;
                    const bool op_dlr = (op == dlr);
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
                        p100[o][t] =
                            win_score(yaku_score(fan, fu, rules.enable_kiriage_mangan), op_dlr);
                        rm[o] |= 1ULL << static_cast<u32>(t);
                        if (yak) {
                            yak_m[o] |= 1ULL << static_cast<u32>(t);
                            yak_fan[o][t] = fan;
                        }
                        if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                            const i32 fr = yak ? fan : (fan + (rules.use_red_fives ? 1 : 0));
                            p100r[o][sr] =
                                win_score(yaku_score(fr, fu, rules.enable_kiriage_mangan), op_dlr);
                        }
                    }
                }
                const u64 any_rm = rm[0] | rm[1] | rm[2];
                world_dealin_mask[idx_u] = any_rm;
                auto eval_ron = [&](int t, bool red5, int sr, float& paid, float& u_post) {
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
                        u_post = vgrp.eval_mlp_only(sc, iw, rnd, hb + 1, kyo, pf, cr_g).util[hero];
                        return;
                    }
                    bool first = true;
                    bool dw = false;
                    int tot = 0;
                    for (int o = 0; o < 3; ++o) {
                        if ((rm[o] & bit) == 0ULL) {
                            continue;
                        }
                        const int op = (hero + 1 + o) & 3;
                        const int score_pts = (red5 && sr >= 0 ? p100r[o][sr] : p100[o][t]) * 100;
                        const int hb_pts = (first || rules.multi_ron_all_honba) ? hb * 300 : 0;
                        const int kyo_pts = first ? kyo * 1000 : 0;
                        const bool is_yak = ((yak_m[o] & bit) != 0ULL);
                        tot += belief_detail::apply_analytical_ron_payment(
                            st,
                            rules,
                            op,
                            hero,
                            dlr,
                            score_pts,
                            hb_pts,
                            kyo_pts,
                            is_yak,
                            is_yak ? yak_fan[o][t] : 0,
                            sc
                        );
                        dw = dw || (op == dlr);
                        first = false;
                        if (!rules.allow_double_ron) {
                            break;
                        }
                    }
                    paid = static_cast<float>(tot);
                    u_post =
                        vgrp.eval_post_kyoku(sc, iw, dlr, rnd, dw, dw ? (hb + 1) : 0, 0, pf, cr_g)
                            .util[hero];
                };
                const float bu_g = base_u[gu];
                float* w_pts = world_pts.data() + idx_u * 34U;
                float* w_du = world_du.data() + idx_u * 34U;
                float* w_up = world_upost.data() + idx_u * 34U;
                float* w_dur = world_du_r5.data() + idx_u * 3U;
                for (u64 m = any_rm; m != 0ULL; m &= m - 1ULL) {
                    const int t = std::countr_zero(m);
                    float paid = 0.0F, up = 0.0F;
                    eval_ron(t, false, -1, paid, up);
                    w_pts[t] = paid;
                    w_up[t] = up;
                    w_du[t] = up - bu_g;
                    if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                        float pr = 0.0F, upr = 0.0F;
                        eval_ron(t, true, sr, pr, upr);
                        w_dur[sr] = upr - bu_g;
                    }
                }
            }
        }
    );

    auto reduce_dealin = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            int hits[34] = {};
            float pts_sum[34] = {};
            float du_sum[34] = {};
            float up_sum[34] = {};
            float dur_sum[3] = {};
            const std::size_t base = gu * static_cast<std::size_t>(K);
            for (int k = 0; k < K; ++k) {
                const std::size_t wk = base + static_cast<std::size_t>(k);
                const u64 mask = world_dealin_mask[wk];
                for (u64 m = mask; m != 0ULL; m &= m - 1ULL) {
                    const int t = std::countr_zero(m);
                    ++hits[t];
                    if (do_ron_u) {
                        pts_sum[t] += world_pts[wk * 34U + static_cast<std::size_t>(t)];
                        du_sum[t] += world_du[wk * 34U + static_cast<std::size_t>(t)];
                        up_sum[t] += world_upost[wk * 34U + static_cast<std::size_t>(t)];
                        if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                            dur_sum[sr] += world_du_r5[wk * 3U + static_cast<std::size_t>(sr)];
                        }
                    }
                }
            }
            const float inv_k = 1.0F / static_cast<float>(std::max(1, valid_cnt[gu]));
            float* dst_di = out.deal_in_prob.ptr + gu * 34U;
            float* dst_pts = out.expected_ron_pts.ptr + gu * 34U;
            float* dst_du = out.ron_util_delta.ptr + gu * 34U;
            float* dst_ev = out.oorasu_ron_ev.ptr + gu * 34U;
            float* dst_dur = out.ron_util_delta_red5.ptr + gu * 3U;
            for (int t = 0; t < 34; ++t) {
                dst_di[t] = static_cast<float>(hits[t]) * inv_k;
                if (do_ron_u) {
                    dst_pts[t] = (hits[t] > 0) ? (pts_sum[t] / static_cast<float>(hits[t])) : 0.0F;
                    dst_du[t] = du_sum[t] * inv_k;
                    dst_ev[t] =
                        (hits[t] > 0) ? (up_sum[t] / static_cast<float>(hits[t])) : base_u[gu];
                } else {
                    dst_pts[t] = 0.0F;
                    dst_du[t] = 0.0F;
                    dst_ev[t] = 0.0F;
                }
            }
            for (int sr = 0; sr < 3; ++sr) {
                dst_dur[sr] = do_ron_u ? (dur_sum[sr] * inv_k) : 0.0F;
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
    return out;
}

struct SampleWorldsBatchOpts {
    u64 seed = 0ULL;
    float defensive_temp = 1.35F;
    int defensive_count = 0;
    float defensive_anchor_frac = 0.15F;
    bool enable_non_riichi_shanten_match = true;
    float b2_logit_bias = 0.0F;
    bool constructive_tenpai = false;
    bool b2_is_nwm = false;
};

struct SampleWorldsBatchResult {
    int G = 0;
    int K = 0;
    std::int64_t raw_riichi_invalid = 0;
    AlignedSlab<u8> worlds_4x37;
    AlignedSlab<u8> world_valid;
    AlignedSlab<float> log_lik_delta;
    AlignedSlab<i32> riichi_mask;
    AlignedSlab<i32> zone_sz;
    AlignedSlab<i32> unseen_37;
};

inline SampleWorldsBatchResult sample_conserved_worlds_b1_b2_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const float* b1_g_4x37,
    const float* b2_g_3x34,
    int K,
    const SampleWorldsBatchOpts& opts = SampleWorldsBatchOpts{},
    const u8* genbutsu_g_3x34 = nullptr,
    bool constructive_tenpai = false,
    bool b2_is_nwm = false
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
    out.zone_sz.allocate(static_cast<std::size_t>(G) * 4U);
    out.unseen_37.allocate(static_cast<std::size_t>(G) * 37U);

    const int def_n = (opts.defensive_count < 0)
        ? ((K >= 4 && opts.defensive_anchor_frac > 0.0F)
               ? clamp_int(
                     static_cast<int>(
                         std::lround(static_cast<float>(K) * opts.defensive_anchor_frac)
                     ),
                     1,
                     K - 1
                 )
               : 0)
        : clamp_int(opts.defensive_count, 0, K);
    const int k_main = K - def_n;
    const float safe_temp = std::max(opts.defensive_temp, 1.0e-3F);
    const float def_inv_t = 1.0F / safe_temp;
    const bool has_mis = (K > 0) && (b1_g_4x37 != nullptr) && (def_n > 0) &&
        (std::fabs(static_cast<double>(safe_temp) - 1.0) > 1.0e-6);
    const bool use_constructive = opts.constructive_tenpai || constructive_tenpai;
    const bool use_b2_nwm = opts.b2_is_nwm || b2_is_nwm;

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    std::vector<belief_detail::BeliefGameMeta> metas(static_cast<std::size_t>(G));
    auto fill_meta = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const u8* gb_g = genbutsu_g_3x34 ? (genbutsu_g_3x34 + gu * 102U) : nullptr;
            const float* b1_g = (has_mis && b1_g_4x37) ? (b1_g_4x37 + gu * 148U) : nullptr;
            belief_detail::build_belief_game_meta(roots[g], rules, gb_g, b1_g, metas[gu]);
            if (K > 0) {
                const float* b1_hoist = b1_g_4x37 ? (b1_g_4x37 + gu * 148U) : nullptr;
                const float* b2_hoist = b2_g_3x34 ? (b2_g_3x34 + gu * 102U) : nullptr;
                belief_detail::hoist_belief_game_meta_caches(
                    metas[gu],
                    b1_hoist,
                    b2_hoist,
                    opts.b2_logit_bias,
                    use_b2_nwm
                );
            }
            out.riichi_mask.ptr[gu] = static_cast<i32>(metas[gu].riichi_mask);
            i32* z_dst = out.zone_sz.ptr + gu * 4U;
            for (int z = 0; z < 4; ++z) {
                z_dst[z] = static_cast<i32>(metas[gu].zone_sz[z]);
            }
            i32* u_dst = out.unseen_37.ptr + gu * 37U;
            for (int t = 0; t < 37; ++t) {
                u_dst[t] = static_cast<i32>(metas[gu].unseen_37[t]);
            }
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

    std::vector<double> s_b1_buf(has_mis ? total_u : 0U, 0.0);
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
                u8 constructed_mask = 0U;
                belief_detail::sample_one_conserved_world_raw(
                    meta,
                    b1_g,
                    b2_g,
                    g_seed,
                    kw,
                    is_def,
                    def_inv_t,
                    opts.b2_logit_bias,
                    w4,
                    nullptr,
                    &tables,
                    use_constructive,
                    use_b2_nwm,
                    &roots[g],
                    &rules,
                    &constructed_mask
                );
                const u8 rmask_u8 = static_cast<u8>(meta.riichi_mask & 7);
                const bool all_riichi_constructed =
                    (rmask_u8 == 0U) || ((constructed_mask & rmask_u8) == rmask_u8);
                const bool raw_inv = !all_riichi_constructed &&
                    belief_detail::has_any_riichi_invalid(tables, w4, meta.riichi_mask);
                if (raw_inv) {
                    ++loc_raw_inv;
                }
                if (meta.riichi_mask != 0 && raw_inv) {
                    u8 mutated_opp_mask = 0U;
                    (void)belief_detail::repair_riichi_world_swar(
                        tables,
                        w4,
                        meta.riichi_mask,
                        meta.genb,
                        g_seed,
                        kw,
                        b1_g,
                        b2_g,
                        0.35F,
                        0.65F,
                        opts.b2_logit_bias,
                        use_b2_nwm,
                        &mutated_opp_mask
                    );
                    constructed_mask &= static_cast<u8>(~mutated_opp_mask);
                }
                if (opts.enable_non_riichi_shanten_match) {
                    belief_detail::refine_non_riichi_shanten_swar(
                        tables,
                        w4,
                        meta,
                        b1_g,
                        b2_g,
                        g_seed,
                        kw,
                        is_def,
                        opts.b2_logit_bias,
                        &roots[g],
                        &rules,
                        use_b2_nwm,
                        constructed_mask
                    );
                }
                float fur_pen = 0.0F;
                const bool valid =
                    belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz) &&
                    (all_riichi_constructed ||
                     belief_detail::eval_world_riichi_post_repair(
                         tables,
                         w4,
                         meta.riichi_mask,
                         meta.genb,
                         fur_pen
                     ));
                std::memcpy(out.worlds_4x37.ptr + idx_u * 148U, w4, 148U);
                out.world_valid.ptr[idx_u] = valid ? 1U : 0U;
                out.log_lik_delta.ptr[idx_u] = valid ? fur_pen : 0.0F;
                if (has_mis && valid) {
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

    if (!has_mis) {
        return out;
    }

    // Exact balance-heuristic MIS defensive IS weight + exact partial furiten penalty
    // (P1-02 + P1-03 + P2-04: zero B1^1.25 global double-counting).
    const double inv_t_d = 1.0 / static_cast<double>(safe_temp);
    const double gap_d = 1.0 - inv_t_d;

    auto fill_ll = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const std::size_t base = static_cast<std::size_t>(g) * static_cast<std::size_t>(K);
            const u8* wv_g = out.world_valid.ptr + base;
            const double* sb_g = s_b1_buf.data() + base;
            float* ll_g = out.log_lik_delta.ptr + base;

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
                    ll_g[kw] = static_cast<float>(ll_mis + static_cast<double>(ll_g[kw]));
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
                    ll_g[kw] = static_cast<float>(ll_is + static_cast<double>(ll_g[kw]));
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

struct ExtractTrueWorldsBatchResult {
    int G = 0;
    AlignedSlab<u8> worlds_4x37;  // [G, 1, 4, 37]
    AlignedSlab<u8> world_valid;  // [G, 1]
};

// Extract each root state's exact ground-truth hidden tile counts [opp0, opp1, opp2, wall]
// in the exact 37-tile red-separated format (0..33 regular + 34..36 red 5m/5p/5s, relative to
// hero = root.current_player & 3), matching sample_conserved_worlds_b1_b2_batch, b1_cd1_u8,
// and inject_world_into_state_cpu bit-for-bit.
inline ExtractTrueWorldsBatchResult extract_true_worlds_batch(
    const State* roots,
    int G,
    const RuleConfig& rules = RuleConfig::tenhou_houou()
) {
    if (G < 0) {
        throw std::invalid_argument("extract_true_worlds_batch: G must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("extract_true_worlds_batch: null roots");
    }
    ExtractTrueWorldsBatchResult out{};
    out.G = G;
    if (G == 0) {
        return out;
    }
    const auto gu_tot = static_cast<std::size_t>(G);
    out.worlds_4x37.allocate(gu_tot * 148U);
    out.world_valid.allocate(gu_tot);

    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const State& s = roots[g];
        const int hero = static_cast<int>(s.current_player) & 3;
        int unseen[37] = {};
        int zone_sz[4] = {};
        u64 genb[3] = {};
        int rmask = 0;
        belief_detail::collect_public_unseen(s, rules, hero, unseen, zone_sz, genb, rmask);

        u8 w4[4][37] = {};
        bool ok = !s.terminated;
        for (int o = 0; o < 3; ++o) {
            const int op = (hero + 1 + o) & 3;
            for (int t = 0; t < 37; ++t) {
                const int raw = static_cast<int>(s.players.hand_with_red[op][t]);
                if (raw < 0) {
                    ok = false;
                    w4[o][t] = 0U;
                } else {
                    w4[o][t] = static_cast<u8>(raw);
                }
            }
        }
        for (int t = 0; t < 37; ++t) {
            const int opp_sum = static_cast<int>(w4[0][t]) + static_cast<int>(w4[1][t]) +
                static_cast<int>(w4[2][t]);
            if (opp_sum > unseen[t]) {
                ok = false;
                w4[3][t] = 0U;
            } else {
                w4[3][t] = static_cast<u8>(unseen[t] - opp_sum);
            }
        }
        if (ok) {
            ok = belief_detail::check_world_conserved(w4, unseen, zone_sz);
        }
        std::memcpy(out.worlds_4x37.ptr + gu * 148U, w4, 148U);
        out.world_valid.ptr[gu] = ok ? 1U : 0U;
    }
    return out;
}

inline ExtractTrueWorldsBatchResult extract_true_worlds_batch(
    const std::vector<State>& roots,
    const RuleConfig& rules = RuleConfig::tenhou_houou()
) {
    return extract_true_worlds_batch(roots.data(), static_cast<int>(roots.size()), rules);
}

namespace lw3_detail {

inline int choose_endgame_le3_action(const Tables& tables, const State& s) noexcept {
    const int p = s.current_player & 3;
    int first_legal = 0;
    for (int a = 0; a < kMaxActions; ++a) {
        if (s.legal_action_mask[a] != 0U) {
            first_legal = a;
            break;
        }
    }
    if (s.legal_action_mask[kActionTsumo] != 0U) {
        return kActionTsumo;
    }
    if (s.legal_action_mask[kActionRon] != 0U) {
        return kActionRon;
    }
    u64 opp_rii_genb = ~0ULL;
    bool any_opp_rii = false;
    u64 any_river = 0ULL;
    const int rstep = std::min<int>(s.round.round_step, kActionHistoryLength);
    const int h_lim =
        (s.round.target >= 0 && !s.round.kan_declared && rstep > 0) ? (rstep - 1) : rstep;
    for (int o = 1; o <= 3; ++o) {
        const int op = (p + o) & 3;
        u64 rbits = 0ULL;
        for (int i = 0; i < std::min<int>(s.players.discard_counts[op], kMaxRiverTiles); ++i) {
            const u16 e = s.players.river[op][i];
            if (e != kEmptyRiver) {
                rbits |=
                    1ULL << static_cast<u32>(to_tile_type(static_cast<int>(e & kRiverTileMask)));
            }
        }
        belief_detail::for_each_river_overflow_discard(s, op, [&](int t, bool /*claimed*/) {
            rbits |= 1ULL << static_cast<u32>(to_tile_type(t));
        });
        any_river |= rbits;
        if (s.players.riichi[op] || s.players.riichi_declared[op]) {
            any_opp_rii = true;
            u64 gbits = rbits;
            bool seen_r = false;
            for (int hi = 0; hi < h_lim; ++hi) {
                const int ep = s.round.action_history[0][hi];
                const int ea = s.round.action_history[1][hi];
                if (!seen_r) {
                    seen_r = (ep == op && ea == kActionRiichi);
                } else if (ea >= 0 && ea < kTileTypesWithRed) {
                    gbits |= 1ULL << static_cast<u32>(to_tile_type(ea));
                }
            }
            opp_rii_genb &= gbits;
        }
    }
    if (!any_opp_rii) {
        opp_rii_genb = 0ULL;
    }
    if (s.round.target >= 0) {
        // Claim node with live_wall <= 3: call Chi/Pon ONLY if currently noten, the call
        // reaches immediate tenpai (Keiten +1500..+3000 swing), and against a live Riichi the
        // post-call tenpai discard is genbutsu; otherwise Pass.
        u8 h34[34];
        for (int f = 0; f < 34; ++f) {
            h34[f] = static_cast<u8>(std::max<i8>(0, s.players.hand[p][f]));
        }
        const int mc = static_cast<int>(s.players.meld_counts[p]);
        const int cur_sh = belief_detail::shanten_u8(tables, h34, mc);
        if (cur_sh > 0 && cur_sh <= 1) {
            const int tf = to_tile_type(s.round.target);
            if (s.legal_action_mask[kActionPon] != 0U || s.legal_action_mask[kActionPonRed] != 0U) {
                if (h34[tf] >= 2U) {
                    u8 tmp[34];
                    std::memcpy(tmp, h34, 34U);
                    tmp[tf] = static_cast<u8>(tmp[tf] - 2U);
                    for (int d = 0; d < 34; ++d) {
                        if (tmp[d] == 0U || d == tf) {
                            continue;
                        }
                        if (any_opp_rii && ((opp_rii_genb >> static_cast<u32>(d)) & 1ULL) == 0ULL) {
                            continue;
                        }
                        --tmp[d];
                        const bool ten =
                            (belief_detail::tenpai_mask_u8(tables, tmp, mc + 1) != 0ULL);
                        ++tmp[d];
                        if (ten) {
                            return (s.legal_action_mask[kActionPonRed] != 0U) ? kActionPonRed
                                                                              : kActionPon;
                        }
                    }
                }
            }
            for (int ca = kActionChiL; ca <= kActionChiRRed; ++ca) {
                if (s.legal_action_mask[ca] == 0U) {
                    continue;
                }
                const int ci = chi_index(ca);
                const int lo = tf - ci;
                if (lo < 0 || lo + 2 >= 27 || (lo / 9) != ((lo + 2) / 9)) {
                    continue;
                }
                u8 tmp[34];
                std::memcpy(tmp, h34, 34U);
                bool ok = true;
                for (int k = 0; k < 3; ++k) {
                    const int f = lo + k;
                    if (f == tf) {
                        continue;
                    }
                    if (tmp[f] == 0U) {
                        ok = false;
                        break;
                    }
                    --tmp[f];
                }
                if (!ok) {
                    continue;
                }
                for (int d = 0; d < 34; ++d) {
                    if (tmp[d] == 0U || d == tf) {
                        continue;
                    }
                    if (any_opp_rii && ((opp_rii_genb >> static_cast<u32>(d)) & 1ULL) == 0ULL) {
                        continue;
                    }
                    --tmp[d];
                    const bool ten = (belief_detail::tenpai_mask_u8(tables, tmp, mc + 1) != 0ULL);
                    ++tmp[d];
                    if (ten) {
                        return ca;
                    }
                }
            }
        }
        return (s.legal_action_mask[kActionPass] != 0U) ? kActionPass : first_legal;
    }

    // Discard node with live_wall <= 3: prefer tenpai-preserving safe discards (Keiten),
    // heavily penalizing unsafe non-genbutsu discards against a live Riichi when not in Riichi.
    if (s.players.riichi[p] && s.legal_action_mask[kActionTsumogiri] != 0U) {
        return kActionTsumogiri;
    }
    u8 h34[34];
    for (int f = 0; f < 34; ++f) {
        h34[f] = static_cast<u8>(std::max<i8>(0, s.players.hand[p][f]));
    }
    const int mc = static_cast<int>(s.players.meld_counts[p]);
    int best_act = first_legal;
    int best_score = -1000000;
    auto eval_disc = [&](int act, int tile37) {
        const int f = to_tile_type(tile37);
        if (f < 0 || f >= 34 || h34[f] == 0U) {
            return;
        }
        --h34[f];
        const int sh = belief_detail::shanten_u8(tables, h34, mc);
        const bool ten = (sh == 0 && belief_detail::tenpai_mask_u8(tables, h34, mc) != 0ULL);
        ++h34[f];
        const u64 bit = 1ULL << static_cast<u32>(f);
        const int safe_rii = ((opp_rii_genb & bit) != 0ULL) ? 1 : 0;
        const int safe_riv = ((any_river & bit) != 0ULL) ? 1 : 0;
        const int is_term = (f >= 27 || (f % 9) == 0 || (f % 9) == 8) ? 1 : 0;
        const int rii_danger = (any_opp_rii && safe_rii == 0 && !s.players.riichi[p]) ? -1200 : 0;
        const int sc = (ten ? 1000 : (-sh * 40)) + safe_rii * 200 + rii_danger + safe_riv * 25 +
            is_term * 10 - (tile37 >= 34 ? 5 : 0);
        if (sc > best_score) {
            best_score = sc;
            best_act = act;
        }
    };
    for (int t = 0; t < kTileTypesWithRed; ++t) {
        if (s.legal_action_mask[t] != 0U) {
            eval_disc(t, t);
        }
    }
    if (s.legal_action_mask[kActionTsumogiri] != 0U && s.round.last_draw >= 0) {
        eval_disc(kActionTsumogiri, static_cast<int>(s.round.last_draw));
    }
    return best_act;
}

}  // namespace lw3_detail

struct LiveWallLe3BatchResult {
    int G = 0;
    int K = 0;
    AlignedSlab<u8> is_active;  // [G] 1 iff live_wall <= 3 && !terminated
    AlignedSlab<i32> live_wall;  // [G]
    AlignedSlab<float> action_util;  // [G, K, 32] exact per-world utility for each legal slot
    AlignedSlab<float> mean_util;  // [G, 32] world-averaged utility over valid worlds
    AlignedSlab<float> action_delta;  // [G, 32] mean_util[g, a] - base_u[g]
    AlignedSlab<i32> best_cand_idx;  // [G] argmax over legal candidates
    AlignedSlab<u8> keiten_tenpai_mask;  // [G, 32] 1 iff candidate leaves Hero tenpai for Keiten
};

// Exact liveWall <= 3 Haitei / Houtei / Keiten / Haitei-Zurashi Solver:
//   - live_wall == 0 discard turns: exact analytical conditional Houtei-Ron (+1 han) +
//     conditional Ryuukyoku Keiten (3000-pt split, renchan, tobi, West/Oorasu H3GRP2).
//   - live_wall in {1, 2, 3} (or call/claim turns at live_wall == 0): exact determinized
//     MahCu multi-seat draw/discard/Haitei (+1 han)/Haitei-Zurashi resolution to kyoku end
//     using the loaded H3GRP2 v2 oracle (at most 1 draw per seat, 0 compounding horizon error!).
inline LiveWallLe3BatchResult eval_live_wall_le3_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const u8* worlds_g_k_4x37,
    const u8* world_valid_g_k,
    int K,
    u64 seed = 0ULL,
    const float payoff[4] = kDefaultPayoffPl120
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument("eval_live_wall_le3_batch: G and K must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("eval_live_wall_le3_batch: null roots");
    }
    if (G > 0 && K > 0 && worlds_g_k_4x37 == nullptr) {
        throw std::invalid_argument("eval_live_wall_le3_batch: null worlds_4x37");
    }
    LiveWallLe3BatchResult out{};
    out.G = G;
    out.K = K;
    if (G == 0) {
        return out;
    }
    const auto gu_tot = static_cast<std::size_t>(G);
    const auto ku = static_cast<std::size_t>(K);
    out.is_active.allocate(gu_tot);
    out.live_wall.allocate(gu_tot);
    out.action_util.allocate(gu_tot * std::max<std::size_t>(1U, ku) * 32U);
    out.mean_util.allocate(gu_tot * 32U);
    out.action_delta.allocate(gu_tot * 32U);
    out.best_cand_idx.allocate(gu_tot);
    out.keiten_tenpai_mask.allocate(gu_tot * 32U);
    std::memset(out.is_active.ptr, 0, gu_tot);
    std::memset(
        out.action_util.ptr,
        0,
        gu_tot * std::max<std::size_t>(1U, ku) * 32U * sizeof(float)
    );
    std::memset(out.mean_util.ptr, 0, gu_tot * 32U * sizeof(float));
    std::memset(out.action_delta.ptr, 0, gu_tot * 32U * sizeof(float));
    std::memset(out.keiten_tenpai_mask.ptr, 0, gu_tot * 32U);

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    const H3Grp2Mlp& vgrp = sp.vgrp();
    const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
    EngineConfig ecfg{};
    ecfg.rules = rules;
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;
    ecfg.per_seat_draw_queues = true;

    auto solve_root = [&](int g) {
        const auto gu = static_cast<std::size_t>(g);
        const State& root = roots[g];
        const int lw = vr2_detail::compute_live_wall(root);
        out.live_wall.ptr[gu] = lw;
        out.best_cand_idx.ptr[gu] = 0;
        if (root.terminated || lw > 3 || K <= 0) {
            return;
        }
        out.is_active.ptr[gu] = 1U;
        const int hero = root.current_player & 3;
        const int dlr = root.round.dealer & 3;
        const int rnd = root.round.round;
        const int hb = root.round.honba;
        const int kyo = root.round.kyotaku;
        const AgariCertRuleParams cr_g = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(root.round.round_limit),
            kTargetScore * 100
        );
        u8 iw[4];
        for (int p = 0; p < 4; ++p) {
            iw[p] = static_cast<u8>(root.round.init_wind[p] & 3);
        }
        const float base_u = vgrp.eval_state(root, pf, cr_g).util[hero];

        // Extract exact legal candidate ordering matching desc_bk / cand_action_id_bk.
        i8 d_tmp[125 * 16];
        const int lc = clamp_int(encode_action_descriptors_v71(root, 0ULL, nullptr, d_tmp), 0, 32);
        if (lc <= 0) {
            return;
        }
        int cand_aids[32];
        u8 hero_h34[34];
        for (int f = 0; f < 34; ++f) {
            hero_h34[f] = static_cast<u8>(std::max<i8>(0, root.players.hand[hero][f]));
        }
        const int hero_mc = static_cast<int>(root.players.meld_counts[hero]);
        for (int a = 0; a < lc; ++a) {
            const int aid = static_cast<int>(static_cast<u8>(d_tmp[a * 16]));
            cand_aids[a] = aid;
            int disc_t = -1;
            if (is_discard_action(aid)) {
                disc_t = aid;
            } else if (aid == kActionTsumogiri && root.round.last_draw >= 0) {
                disc_t = static_cast<int>(root.round.last_draw);
            } else if (is_fused_riichi_action(aid)) {
                const int inner = fused_riichi_discard_action(aid);
                disc_t =
                    (inner == kActionTsumogiri) ? static_cast<int>(root.round.last_draw) : inner;
            }
            if (disc_t >= 0 && disc_t < kTileTypesWithRed) {
                const int df = to_tile_type(disc_t);
                if (df >= 0 && df < 34 && hero_h34[df] > 0U) {
                    --hero_h34[df];
                    const bool ten =
                        (belief_detail::tenpai_mask_u8(tables, hero_h34, hero_mc) != 0ULL);
                    ++hero_h34[df];
                    out.keiten_tenpai_mask.ptr[gu * 32U + static_cast<std::size_t>(a)] =
                        ten ? 1U : 0U;
                }
            }
        }

        int nv = 0;
        if (world_valid_g_k != nullptr) {
            for (int k = 0; k < K; ++k) {
                nv += (world_valid_g_k[gu * ku + static_cast<std::size_t>(k)] != 0U) ? 1 : 0;
            }
        }
        const bool filt = (world_valid_g_k != nullptr && nv > 0);
        const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
        const bool analytical_lw0 = (lw == 0 && root.round.target < 0);

        float sum_u[32] = {};
        int cnt_valid = 0;
        for (int k = 0; k < K; ++k) {
            const std::size_t wk = gu * ku + static_cast<std::size_t>(k);
            const bool is_v = (!filt || world_valid_g_k[wk] != 0U);
            float* dst_wk = out.action_util.ptr + wk * 32U;
            if (!is_v) {
                for (int a = 0; a < lc; ++a) {
                    dst_wk[a] = base_u;
                }
                continue;
            }
            ++cnt_valid;
            const u64 wseed = splitmix64(g_seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL));
            State st_k = root;
            inject_world_into_state_cpu(
                tables,
                rules,
                st_k,
                hero,
                worlds_g_k_4x37 + wk * 148U,
                wseed,
                false
            );

            if (analytical_lw0) {
                // Exact analytical live_wall == 0: conditional Houtei-Ron (+1 han) + conditional
                // Ryuukyoku Keiten across all 3 opponents (including furiten Keiten payments!).
                i8 ind[kMaxDoraIndicators], ura[kMaxDoraIndicators], drows[2][kTileTypes] = {};
                dora_indicators_for_state(st_k, ind, ura);
                dora_rows(rules, ind, ura, drows);
                u64 rm[3] = {};
                u64 yak_m[3] = {};
                i32 p100[3][34] = {}, p100r[3][3] = {}, yak_fan[3][34] = {};
                int opp_ten_bits = 0;
                for (int o = 0; o < 3; ++o) {
                    const int op = (hero + 1 + o) & 3;
                    bool op_ten = false;
                    for (int f = 0; f < 34; ++f) {
                        if (st_k.players.can_win[op][f]) {
                            op_ten = true;
                            break;
                        }
                    }
                    if (op_ten) {
                        opp_ten_bits |= (1 << op);
                    }
                    if (is_furiten(st_k.players, op)) {
                        continue;
                    }
                    const bool rii = st_k.players.riichi[op];
                    const bool dr = st_k.players.double_riichi[op];
                    const bool ipp = st_k.players.ippatsu[op] && rii;
                    const bool op_dlr = (op == dlr);
                    i8 dora[kTileTypes];
                    select_dora(drows, rii, dora);
                    for (int t = 0; t < 34; ++t) {
                        if (!st_k.players.can_win[op][t]) {
                            continue;
                        }
                        const YakuValue yv = belief_detail::eval_seat_yaku(
                            tables,
                            rules,
                            st_k,
                            op,
                            st_k.players.hand_with_red[op],
                            t,
                            true,
                            dora
                        );
                        const bool yak = (yv.has_yaku && yv.fu == 0);
                        const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
                        const i32 fan = yv.fan + (yak ? 0 : (ipp + dr + 1));  // Houtei +1 han!
                        p100[o][t] =
                            win_score(yaku_score(fan, fu, rules.enable_kiriage_mangan), op_dlr);
                        rm[o] |= 1ULL << static_cast<u32>(t);
                        if (yak) {
                            yak_m[o] |= 1ULL << static_cast<u32>(t);
                            yak_fan[o][t] = fan;
                        }
                        if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                            const i32 fr = yak ? fan : (fan + (rules.use_red_fives ? 1 : 0));
                            p100r[o][sr] =
                                win_score(yaku_score(fr, fu, rules.enable_kiriage_mangan), op_dlr);
                        }
                    }
                }
                for (int a = 0; a < lc; ++a) {
                    const int aid = cand_aids[a];
                    float u_val = base_u;
                    int disc_t = -1;
                    if (is_discard_action(aid)) {
                        disc_t = aid;
                    } else if (aid == kActionTsumogiri && root.round.last_draw >= 0) {
                        disc_t = static_cast<int>(root.round.last_draw);
                    }
                    if (disc_t >= 0 && disc_t < kTileTypesWithRed) {
                        const int f = to_tile_type(disc_t);
                        const bool is_r5 = (disc_t >= 34);
                        const int sr = belief_detail::red_suit(f);
                        const u64 bit = 1ULL << static_cast<u32>(f);
                        const int nw = ((rm[0] & bit) != 0ULL) + ((rm[1] & bit) != 0ULL) +
                            ((rm[2] & bit) != 0ULL);
                        if (nw > 0) {
                            i32 sc[4];
                            for (int p = 0; p < 4; ++p) {
                                sc[p] = root.round.score[p] * 100;
                            }
                            if (nw >= 3 && rules.allow_double_ron &&
                                rules.enable_special_abortive_draw &&
                                rules.enable_triple_ron_abort) {
                                u_val = vgrp.eval_mlp_only(sc, iw, rnd, hb + 1, kyo, pf, cr_g)
                                            .util[hero];
                            } else {
                                bool first = true;
                                bool dw = false;
                                for (int o = 0; o < 3; ++o) {
                                    if ((rm[o] & bit) == 0ULL) {
                                        continue;
                                    }
                                    const int op = (hero + 1 + o) & 3;
                                    const int score_pts =
                                        (is_r5 && sr >= 0 ? p100r[o][sr] : p100[o][f]) * 100;
                                    const int hb_pts =
                                        (first || rules.multi_ron_all_honba) ? hb * 300 : 0;
                                    const int kyo_pts = first ? kyo * 1000 : 0;
                                    const bool is_yak = ((yak_m[o] & bit) != 0ULL);
                                    (void)belief_detail::apply_analytical_ron_payment(
                                        st_k,
                                        rules,
                                        op,
                                        hero,
                                        dlr,
                                        score_pts,
                                        hb_pts,
                                        kyo_pts,
                                        is_yak,
                                        is_yak ? yak_fan[o][f] : 0,
                                        sc
                                    );
                                    dw = dw || (op == dlr);
                                    first = false;
                                    if (!rules.allow_double_ron) {
                                        break;
                                    }
                                }
                                u_val = vgrp.eval_post_kyoku(
                                                sc,
                                                iw,
                                                dlr,
                                                rnd,
                                                dw,
                                                dw ? (hb + 1) : 0,
                                                0,
                                                pf,
                                                cr_g
                                )
                                            .util[hero];
                            }
                        } else {
                            // Exact conditional Nagashi Mangan / Keiten Ryuukyoku!
                            const bool h_ten =
                                out.keiten_tenpai_mask
                                    .ptr[gu * 32U + static_cast<std::size_t>(a)] != 0U;
                            const int full_m = opp_ten_bits | (h_ten ? (1 << hero) : 0);
                            i32 sc[4];
                            for (int p = 0; p < 4; ++p) {
                                sc[p] = root.round.score[p] * 100;
                            }
                            bool nag_flags[kPlayers];
                            bool any_nag = false;
                            for (int p = 0; p < kPlayers; ++p) {
                                bool nf = root.players.has_nagashi_mangan[p];
                                if (p == hero) {
                                    nf = nf && mahcu::is_terminal_or_honor(f);
                                }
                                nag_flags[p] = nf;
                                if (rules.enable_nagashi_mangan && nf) {
                                    any_nag = true;
                                }
                            }
                            if (any_nag) {
                                for (int w = 0; w < kPlayers; ++w) {
                                    if (!nag_flags[w]) {
                                        continue;
                                    }
                                    i32 pay100[kPlayers] = {};
                                    mahcu::tsumo_payments(
                                        w,
                                        dlr,
                                        mahcu::yaku_score(5, 30),
                                        0,
                                        pay100
                                    );
                                    for (int p = 0; p < kPlayers; ++p) {
                                        sc[p] += pay100[p] * 100;
                                    }
                                }
                            } else {
                                const int n_ten = std::popcount(static_cast<unsigned>(full_m));
                                if (n_ten > 0 && n_ten < 4) {
                                    const int gain = 3000 / n_ten;
                                    const int loss = 3000 / (4 - n_ten);
                                    for (int p = 0; p < 4; ++p) {
                                        sc[p] += (((full_m >> p) & 1) != 0) ? gain : -loss;
                                    }
                                }
                            }
                            const bool dlr_ten = (((full_m >> dlr) & 1) != 0);
                            u_val = vgrp.eval_post_kyoku(
                                            sc,
                                            iw,
                                            dlr,
                                            rnd,
                                            dlr_ten,
                                            hb + 1,
                                            kyo,
                                            pf,
                                            cr_g
                            )
                                        .util[hero];
                        }
                    } else {
                        // Haitei Tsumo (+1 han) or self-kan fallback via exact MahCu step!
                        State st_a = st_k;
                        u64 cseed = splitmix64(wseed ^ 0xC0271E5EEDULL);
                        u32 deal = 1U;
                        step_with_seed(tables, st_a, aid, cseed, deal, ecfg);
                        u_val = vgrp.eval_state(st_a, pf, cr_g).util[hero];
                    }
                    dst_wk[a] = u_val;
                    sum_u[a] += u_val;
                }
            } else {
                // Exact live_wall in {1, 2, 3} (or live_wall == 0 claim/call): resolve every
                // legal candidate action through MahCu's exact engine to kyoku termination!
                for (int a = 0; a < lc; ++a) {
                    State st_a = st_k;
                    u64 cseed = splitmix64(wseed ^ 0xC0271E5EEDULL);
                    u32 deal = 1U;
                    const int pr = st_a.round.round;
                    const int ph = st_a.round.honba;
                    const int plw = vr2_detail::compute_live_wall(st_a);
                    step_with_seed(tables, st_a, cand_aids[a], cseed, deal, ecfg);
                    bool ended_k = vr2_detail::detect_kyoku_boundary(
                        st_a.terminated,
                        pr,
                        ph,
                        plw,
                        st_a.round.round,
                        st_a.round.honba,
                        vr2_detail::compute_live_wall(st_a)
                    );
                    for (int step_i = 0; step_i < 64 && !ended_k; ++step_i) {
                        const int act_m = lw3_detail::choose_endgame_le3_action(tables, st_a);
                        const int pr_m = st_a.round.round;
                        const int ph_m = st_a.round.honba;
                        const int plw_m = vr2_detail::compute_live_wall(st_a);
                        step_with_seed(tables, st_a, act_m, cseed, deal, ecfg);
                        ended_k = vr2_detail::detect_kyoku_boundary(
                            st_a.terminated,
                            pr_m,
                            ph_m,
                            plw_m,
                            st_a.round.round,
                            st_a.round.honba,
                            vr2_detail::compute_live_wall(st_a)
                        );
                    }
                    const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                        rules,
                        static_cast<int>(st_a.round.round_limit),
                        kTargetScore * 100
                    );
                    const float u_val = vgrp.eval_state(st_a, pf, lane_cr).util[hero];
                    dst_wk[a] = u_val;
                    sum_u[a] += u_val;
                }
            }
        }
        const float inv_v = 1.0F / static_cast<float>(std::max(1, cnt_valid));
        int best_a = 0;
        float best_u = -1.0e30F;
        for (int a = 0; a < lc; ++a) {
            const float mu = sum_u[a] * inv_v;
            out.mean_util.ptr[gu * 32U + static_cast<std::size_t>(a)] = mu;
            out.action_delta.ptr[gu * 32U + static_cast<std::size_t>(a)] = mu - base_u;
            if (mu > best_u) {
                best_u = mu;
                best_a = a;
            }
        }
        out.best_cand_idx.ptr[gu] = best_a;
    };

    if (G >= 4) {
        sp.pool().parallel_for_dynamic(G, 1, [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                solve_root(g);
            }
        });
    } else {
        for (int g = 0; g < G; ++g) {
            solve_root(g);
        }
    }
    return out;
}

struct SafeBayesRiichiBatchResult {
    int G = 0;
    int K = 0;
    int n_items = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    AlignedSlab<u16> tok_pad128_u16;  // [n_items, 39, 128]
    AlignedSlab<u32> events_u32;  // [n_items, max_events]
    AlignedSlab<i32> event_lens;  // [n_items]
    AlignedSlab<i8> desc_bk;  // [n_items, 32, 16]
    AlignedSlab<i32> legal_counts;  // [n_items]
    AlignedSlab<u16> tok_ext_u16;  // [n_items, 39, 16] if wire_has_tok_ext else empty
    AlignedSlab<u16> cand_feat_u16;  // [n_items, 32, 16] if wire_has_cand_feat else empty
    AlignedSlab<i32> item_g;  // [n_items]
    AlignedSlab<i32> item_k;  // [n_items]
    AlignedSlab<i32> target_c_idx;  // [n_items] (-1 if invalid or not found)
    AlignedSlab<u8> has_riichi_mask;  // [G] bitmask over rel_o in {1,2,3} (bit rel_o-1)
    AlignedSlab<float> post_tR_furiten_pen;  // [G, K]
};

// Zero-branching Post-Riichi & optional Non-Riichi Last-Discard (t_last -> t) SafeBayes encoder:
// For every active opponent Riichi snapshot at declaration turn t_R (valid==1) — and optionally
// decision-triggered non-Riichi last-discard threats (valid==2 when include_last_disc==true) —
// reconstructs the exact pre-discard actor decision state for hypothesized hand h_o + d_t37
// (including exact kActionTsumo legality, post-Pon/Chi kuikae legality, and pre-discard
// furiten_by_discard) and encodes compact wire-v6/v7 tensors with precomputed per-(g, opp)
// public events (64x-192x less event work).
inline SafeBayesRiichiBatchResult encode_safebayes_riichi_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const std::uint8_t* snaps_bytes,
    const u8* worlds_g_k_4x37,
    const u8* world_valid_g_k,
    int K,
    u64 seed = 0ULL,
    bool include_last_disc = false,
    int last_disc_min_turn = 8
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument("encode_safebayes_riichi_batch: G and K must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("encode_safebayes_riichi_batch: null roots");
    }
    if (G > 0 && snaps_bytes == nullptr) {
        throw std::invalid_argument("encode_safebayes_riichi_batch: null snaps_bytes");
    }
    if (G > 0 && K > 0 && worlds_g_k_4x37 == nullptr) {
        throw std::invalid_argument("encode_safebayes_riichi_batch: null worlds_4x37");
    }

    SafeBayesRiichiBatchResult out{};
    out.G = G;
    out.K = K;
    out.wire_version = sp.wire_version();
    out.max_events = sp.max_events();
    const bool is_v73 = (out.wire_version == kWireVersionV73);
    const bool is_v8 = (out.wire_version == kTpuWireVersionV8);
    const bool has_ext = wire_has_tok_ext(out.wire_version);
    const bool has_cf = wire_has_cand_feat(out.wire_version);
    const int max_ev = out.max_events;
    const auto evu = static_cast<std::size_t>(max_ev);
    if (G == 0) {
        return out;
    }

    const auto gu_tot = static_cast<std::size_t>(G);
    const auto ku = static_cast<std::size_t>(K);
    out.has_riichi_mask.allocate(gu_tot);
    std::memset(out.has_riichi_mask.ptr, 0, gu_tot);
    if (K > 0) {
        out.post_tR_furiten_pen.allocate(gu_tot * ku);
        std::memset(out.post_tR_furiten_pen.ptr, 0, gu_tot * ku * sizeof(float));
    }

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    const V72EncodeMeta& meta = sp.meta();

    struct ActivePair {
        int g = 0;
        int rel_o = 0;  // 1, 2, or 3
        int opp = 0;  // absolute seat (hero + rel_o) & 3
        bool is_last_disc = false;  // true iff valid == kSnapLastDiscard (non-Riichi t_last -> t)
        bool is_after_call = false;  // true iff post-Pon/Chi discard (last_draw == -1, kuikae)
        RiichiSnapSlot snap{};
        std::array<u32, kMaxEventsV73> events{};
        int ev_len = 0;
        u64 own_disc_mask_at_tR = 0ULL;
        u64 post_tR_genb = 0ULL;
    };

    struct GameGenbInfo {
        u64 cur_genb[3] = {};
        int cur_rmask = 0;
    };

    std::vector<ActivePair> pairs;
    std::vector<GameGenbInfo> game_genb(gu_tot);
    constexpr std::size_t kSlotBytes = sizeof(RiichiSnapSlot);
    constexpr std::size_t kValidOff = offsetof(RiichiSnapSlot, valid);
    static_assert(sizeof(PublicEventV72) == sizeof(u32), "PublicEventV72 must be 4 bytes");

    // Step 1 + Step 2: collect active (g, rel_o) pairs and precompute events + masks once per pair.
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const State& cur_root = roots[g];
        if (cur_root.terminated) {
            continue;
        }
        const int hero = static_cast<int>(cur_root.current_player) & 3;
        bool computed_genb = false;

        for (int rel_o = 1; rel_o <= 3; ++rel_o) {
            const int opp = (hero + rel_o) & 3;
            const std::size_t slot_off = (gu * 4U + static_cast<std::size_t>(opp)) * kSlotBytes;
            const u8 slot_valid = snaps_bytes[slot_off + kValidOff];
            const bool is_opp_riichi =
                cur_root.players.riichi[opp] || cur_root.players.riichi_declared[opp];

            bool use_riichi_snap = false;
            bool use_last_disc_snap = false;
            if (is_opp_riichi) {
                if (slot_valid == hydra3::tpu::kSnapRiichi) {
                    use_riichi_snap = true;
                }
            } else if (include_last_disc && slot_valid == hydra3::tpu::kSnapLastDiscard) {
                use_last_disc_snap = true;
            }
            if (!use_riichi_snap && !use_last_disc_snap) {
                continue;
            }

            RiichiSnapSlot snap{};
            std::memcpy(&snap, snaps_bytes + slot_off, kSlotBytes);
            if (snap.state.players.meld_counts[opp] != cur_root.players.meld_counts[opp]) {
                continue;
            }
            if (use_last_disc_snap) {
                if (snap.state.players.n_kan[opp] != cur_root.players.n_kan[opp]) {
                    continue;
                }
                const int mc_cur = static_cast<int>(cur_root.players.meld_counts[opp]);
                const int dc_cur = static_cast<int>(cur_root.players.discard_counts[opp]);
                const bool is_tg = (snap.is_tsumogiri != 0U);
                const bool pass_threat = (mc_cur >= 2) || (mc_cur == 1 && !is_tg) ||
                    (mc_cur == 0 && !is_tg && dc_cur >= last_disc_min_turn);
                if (!pass_threat) {
                    continue;
                }
            }

            if (!computed_genb) {
                int unseen_tmp[37] = {};
                int zone_tmp[4] = {};
                belief_detail::collect_public_unseen(
                    cur_root,
                    rules,
                    hero,
                    unseen_tmp,
                    zone_tmp,
                    game_genb[gu].cur_genb,
                    game_genb[gu].cur_rmask
                );
                computed_genb = true;
            }
            out.has_riichi_mask.ptr[gu] = static_cast<u8>(
                out.has_riichi_mask.ptr[gu] |
                static_cast<u8>(1U << static_cast<unsigned int>(rel_o - 1))
            );

            ActivePair pair{};
            pair.g = g;
            pair.rel_o = rel_o;
            pair.opp = opp;
            pair.is_last_disc = use_last_disc_snap;
            if (use_last_disc_snap) {
                bool after_call = ((snap.pad & hydra3::tpu::kSnapFlagAfterCall) != 0U);
                if (!after_call && snap.is_tsumogiri == 0U && snap.state.round.last_draw < 0 &&
                    snap.state.round.round_step > 0 && !snap.state.round.history_overflow) {
                    const int last_ix = std::min<int>(
                                            static_cast<int>(snap.state.round.round_step),
                                            kActionHistoryLength
                                        ) -
                        1;
                    const int last_pl =
                        static_cast<int>(snap.state.round.action_history[0][last_ix]);
                    const int last_act =
                        static_cast<int>(snap.state.round.action_history[1][last_ix]) & 0x7F;
                    if (last_pl == opp &&
                        (last_act == kActionPon || last_act == kActionPonRed ||
                         is_chi_action(last_act))) {
                        after_call = true;
                    }
                }
                pair.is_after_call = after_call;
            }
            pair.snap = snap;
            pair.snap.state.current_player = static_cast<i8>(opp);

            if (is_v73) {
                PublicEventV72 ev_tmp[kMaxEventsV73];
                pair.ev_len = encode_public_events_v73(pair.snap.state, ev_tmp);
                if (pair.ev_len > 0) {
                    std::memcpy(
                        pair.events.data(),
                        ev_tmp,
                        static_cast<std::size_t>(pair.ev_len) * sizeof(u32)
                    );
                }
            } else {
                PublicEventV72 ev_tmp[kMaxEventsV72];
                pair.ev_len = encode_public_events_v72(pair.snap.state, ev_tmp);
                if (pair.ev_len > 0) {
                    std::memcpy(
                        pair.events.data(),
                        ev_tmp,
                        static_cast<std::size_t>(pair.ev_len) * sizeof(u32)
                    );
                }
            }

            u64 own_disc = 0ULL;
            const int dc_tR = std::min<int>(
                static_cast<int>(pair.snap.state.players.discard_counts[opp]),
                kMaxRiverTiles
            );
            for (int i = 0; i < dc_tR; ++i) {
                const u16 e = pair.snap.state.players.river[opp][i];
                if (e != kEmptyRiver) {
                    const int t = static_cast<int>(e & kRiverTileMask);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        own_disc |= 1ULL << static_cast<u32>(to_tile_type(t));
                    }
                }
            }
            belief_detail::for_each_river_overflow_discard(
                pair.snap.state,
                opp,
                [&](int t, bool /*claimed*/) {
                    if (t >= 0 && t < kTileTypesWithRed) {
                        own_disc |= 1ULL << static_cast<u32>(to_tile_type(t));
                    }
                }
            );
            pair.own_disc_mask_at_tR = own_disc;
            if (!pair.is_last_disc) {
                const u64 decl_bit = (pair.snap.d_tile37 < mahcu::kTileTypesWithRed)
                    ? (1ULL << static_cast<u32>(
                           mahcu::to_tile_type(static_cast<int>(pair.snap.d_tile37))
                       ))
                    : 0ULL;
                pair.post_tR_genb = game_genb[gu].cur_genb[rel_o - 1] & ~(own_disc | decl_bit);
            } else {
                pair.post_tR_genb = 0ULL;
            }
            pairs.push_back(std::move(pair));
        }
    }

    if (pairs.empty() || K == 0) {
        return out;
    }

    // Step 3: build compact contiguous work list over valid (pair, k) items.
    struct WorkItem {
        int pair_idx = 0;
        int g = 0;
        int rel_o = 0;
        int k = 0;
    };

    std::vector<WorkItem> items;
    items.reserve(pairs.size() * ku);
    for (int pi = 0; pi < static_cast<int>(pairs.size()); ++pi) {
        const int g = pairs[static_cast<std::size_t>(pi)].g;
        const int rel_o = pairs[static_cast<std::size_t>(pi)].rel_o;
        const std::size_t base_gk = static_cast<std::size_t>(g) * ku;
        for (int k = 0; k < K; ++k) {
            if (world_valid_g_k != nullptr &&
                world_valid_g_k[base_gk + static_cast<std::size_t>(k)] == 0U) {
                continue;
            }
            items.push_back(WorkItem{pi, g, rel_o, k});
        }
    }

    const int n_items = static_cast<int>(items.size());
    out.n_items = n_items;
    if (n_items == 0) {
        return out;
    }

    const auto nu = static_cast<std::size_t>(n_items);
    out.tok_pad128_u16.allocate(nu * 39U * 128U);
    out.events_u32.allocate(nu * evu);
    out.event_lens.allocate(nu);
    out.desc_bk.allocate(nu * 32U * 16U);
    out.legal_counts.allocate(nu);
    if (has_ext) {
        out.tok_ext_u16.allocate(nu * static_cast<std::size_t>(kTpuTokExtFloatsV73));
    }
    if (has_cf) {
        out.cand_feat_u16.allocate(nu * static_cast<std::size_t>(kTpuCandFeatFloatsV73));
    }
    out.item_g.allocate(nu);
    out.item_k.allocate(nu);
    out.target_c_idx.allocate(nu);

    std::vector<float> item_fur_pen(nu, 0.0F);

    // Step 4: parallel per-item reconstruction & wire encoding.
    auto run_items = [&](int lo, int hi) {
        for (int idx = lo; idx < hi; ++idx) {
            const auto iu = static_cast<std::size_t>(idx);
            const WorkItem& wi = items[iu];
            const ActivePair& pair = pairs[static_cast<std::size_t>(wi.pair_idx)];
            const int g = wi.g;
            const int rel_o = wi.rel_o;
            const int k = wi.k;
            const int opp = pair.opp;

            out.item_g.ptr[iu] = static_cast<i32>(g);
            out.item_k.ptr[iu] = static_cast<i32>(k);
            out.target_c_idx.ptr[iu] = -1;
            out.event_lens.ptr[iu] = 0;
            out.legal_counts.ptr[iu] = 1;

            u16* tok_dst = out.tok_pad128_u16.ptr + iu * 39U * 128U;
            u32* ev_dst = out.events_u32.ptr + iu * evu;
            i8* desc_dst = out.desc_bk.ptr + iu * 32U * 16U;

            const u8* h13_u8 = worlds_g_k_4x37 +
                (static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k)) * 148U +
                static_cast<std::size_t>(rel_o - 1) * 37U;
            const int d_t37 = static_cast<int>(pair.snap.d_tile37);
            const int mc = static_cast<int>(pair.snap.state.players.meld_counts[opp]);

            u8 h13_34[34];
            const int tot13 = belief_detail::fold34(h13_u8, h13_34);
            bool valid_h = (mc >= 0 && mc <= kMaxMelds) && (tot13 == 13 - 3 * mc) &&
                (d_t37 >= 0 && d_t37 < kTileTypesWithRed);
            if (valid_h) {
                if (d_t37 >= kTileTypes && h13_u8[d_t37] != 0U) {
                    valid_h = false;
                } else if (h13_34[to_tile_type(d_t37)] > 3U) {
                    valid_h = false;
                } else {
                    for (int f = 0; f < kTileTypes; ++f) {
                        if (h13_34[f] > 4U) {
                            valid_h = false;
                            break;
                        }
                    }
                    for (int r = kTileTypes; r < kTileTypesWithRed; ++r) {
                        if (h13_u8[r] > 1U) {
                            valid_h = false;
                            break;
                        }
                    }
                }
            }

            if (!valid_h) {
                std::memset(tok_dst, 0, 39U * 128U * sizeof(u16));
                std::memset(ev_dst, 0, evu * sizeof(u32));
                std::memset(desc_dst, 0, 32U * 16U);
                if (has_ext) {
                    std::memset(
                        out.tok_ext_u16.ptr + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        0,
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memset(
                        out.cand_feat_u16.ptr +
                            iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        0,
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                continue;
            }

            const u64 wait_h13 = belief_detail::tenpai_mask_u8(tables, h13_34, mc);
            if (!pair.is_last_disc && (wait_h13 & pair.post_tR_genb) != 0ULL) {
                item_fur_pen[iu] = belief_detail::kFuritenRiichiPenalty;
            }

            i8 h14_37[kTileTypesWithRed];
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h14_37[t] = static_cast<i8>(h13_u8[t]);
            }
            h14_37[d_t37] = static_cast<i8>(h14_37[d_t37] + 1);

            State cand = pair.snap.state;
            cand.current_player = static_cast<i8>(opp);
            set_player_hand(cand.players, opp, h14_37);

            u8 mask[kMaxActions] = {};
            int target_act = kActionRiichiTsumogiri;
            if (pair.is_last_disc && pair.is_after_call) {
                // Post-Pon/Chi discard: last_draw stays -1, exact kuikae mask from last meld,
                // no Tsumo/Tsumogiri/Riichi/self-kan, target_act = d_t37.
                target_act = d_t37;
                clear_mask(mask);
                if (mc > 0) {
                    const u16 last_m = cand.players.melds[opp][mc - 1];
                    if (meld_is_chi(last_m)) {
                        u8 tile_mask[kTileTypesWithRed] = {};
                        discard_tile_mask_after_chi(
                            h14_37,
                            meld_target_tile(last_m),
                            meld_action(last_m),
                            tile_mask
                        );
                        for (int face = 0; face < kTileTypesWithRed; ++face) {
                            mask[face] = tile_mask[face];
                        }
                    } else if (meld_is_pon(last_m)) {
                        for (int face = 0; face < kTileTypesWithRed; ++face) {
                            mask[face] = (h14_37[face] > 0) ? 1U : 0U;
                        }
                        set_tile_type_action(mask, meld_target_type(last_m), 0U);
                    } else {
                        for (int face = 0; face < kTileTypesWithRed; ++face) {
                            mask[face] = (h14_37[face] > 0) ? 1U : 0U;
                        }
                    }
                    // Exact pre-call furiten_by_discard from reconstructed (16 - 3*mc)-tile hand.
                    u8 pre_call_34[34];
                    std::memcpy(pre_call_34, h13_34, 34U);
                    pre_call_34[to_tile_type(d_t37)] =
                        static_cast<u8>(pre_call_34[to_tile_type(d_t37)] + 1U);
                    int c0 = -1;
                    int c1 = -1;
                    if (meld_is_pon(last_m)) {
                        const int mf = meld_target_type(last_m);
                        c0 = mf;
                        c1 = mf;
                    } else if (meld_is_chi(last_m)) {
                        const int mf = meld_target_type(last_m);
                        const int cidx = chi_index(meld_action(last_m));
                        if (mf >= 0 && mf < 27) {
                            if (cidx == 0) {
                                c0 = mf + 1;
                                c1 = mf + 2;
                            } else if (cidx == 1) {
                                c0 = mf - 1;
                                c1 = mf + 1;
                            } else if (cidx == 2) {
                                c0 = mf - 2;
                                c1 = mf - 1;
                            }
                        }
                    }
                    if (c0 >= 0 && c0 < kTileTypes && c1 >= 0 && c1 < kTileTypes) {
                        ++pre_call_34[c0];
                        ++pre_call_34[c1];
                        if (pre_call_34[c0] <= 4U && pre_call_34[c1] <= 4U) {
                            const u64 pre_wait =
                                belief_detail::tenpai_mask_u8(tables, pre_call_34, mc - 1);
                            cand.players.furiten_by_discard[opp] =
                                ((pre_wait & pair.own_disc_mask_at_tR) != 0ULL);
                        }
                    }
                } else {
                    for (int face = 0; face < kTileTypesWithRed; ++face) {
                        mask[face] = (h14_37[face] > 0) ? 1U : 0U;
                    }
                }
                cand.round.last_draw = static_cast<i8>(-1);
            } else {
                int t_draw = d_t37;
                if (pair.snap.is_tsumogiri != 0U) {
                    t_draw = d_t37;
                    target_act = pair.is_last_disc ? kActionTsumogiri : kActionRiichiTsumogiri;
                    cand.players.furiten_by_discard[opp] =
                        ((wait_h13 & pair.own_disc_mask_at_tR) != 0ULL);
                } else {
                    target_act = pair.is_last_disc ? d_t37 : (kActionRiichiDiscardFirst + d_t37);
                    int total_w = 0;
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        if (t != d_t37) {
                            total_w += static_cast<int>(h13_u8[t]);
                        }
                    }
                    if (total_w > 0) {
                        u64 h = seed ^ (static_cast<u64>(g) * 0x9E3779B97F4A7C15ULL) ^
                            (static_cast<u64>(rel_o) * 0xBF58476D1CE4E5B9ULL) ^
                            (static_cast<u64>(k) * 0x94D049BB133111EBULL);
                        h = splitmix64(h);
                        int r = static_cast<int>(h % static_cast<u64>(total_w));
                        t_draw = -1;
                        for (int t = 0; t < kTileTypesWithRed; ++t) {
                            if (t == d_t37 || h13_u8[t] == 0U) {
                                continue;
                            }
                            const int c = static_cast<int>(h13_u8[t]);
                            if (r < c) {
                                t_draw = t;
                                break;
                            }
                            r -= c;
                        }
                        if (t_draw < 0) {
                            t_draw = d_t37;
                        }
                    } else {
                        t_draw = d_t37;
                    }
                    u8 pre13_34[34];
                    std::memcpy(pre13_34, h13_34, 34U);
                    pre13_34[to_tile_type(d_t37)] =
                        static_cast<u8>(pre13_34[to_tile_type(d_t37)] + 1U);
                    pre13_34[to_tile_type(t_draw)] =
                        static_cast<u8>(pre13_34[to_tile_type(t_draw)] - 1U);
                    const u64 pre_wait = belief_detail::tenpai_mask_u8(tables, pre13_34, mc);
                    cand.players.furiten_by_discard[opp] =
                        ((pre_wait & pair.own_disc_mask_at_tR) != 0ULL);
                }

                // Exact kActionTsumo legality on complete (14 - 3*mc)-tile hypothesized hand.
                if (hand_can_tsumo(tables, h14_37)) {
                    const int draw_type = to_tile_type(t_draw);
                    cand.players.can_win[opp][draw_type] = true;
                    i8 h13_pre[kTileTypesWithRed];
                    std::memcpy(h13_pre, h14_37, kTileTypesWithRed);
                    hand_sub37(h13_pre, t_draw);
                    i8 ind[kMaxDoraIndicators];
                    i8 ura[kMaxDoraIndicators];
                    i8 drows[2][kTileTypes] = {};
                    dora_indicators_for_state(cand, ind, ura);
                    dora_rows(rules, ind, ura, drows);
                    i8 dora[kTileTypes];
                    select_dora(drows, false, dora);
                    const YakuValue yv = belief_detail::eval_seat_yaku(
                        tables,
                        rules,
                        cand,
                        opp,
                        h13_pre,
                        t_draw,
                        false,
                        dora
                    );
                    cand.players.has_yaku[opp][kWinCurrentTile] = yv.has_yaku;
                    cand.players.fan[opp][kWinCurrentTile] = yv.fan;
                    cand.players.fu[opp][kWinCurrentTile] = yv.fu;
                    cand.players.has_yaku[opp][kWinNextDraw] = yv.has_yaku;
                    cand.players.fan[opp][kWinNextDraw] = yv.fan;
                    cand.players.fu[opp][kWinNextDraw] = yv.fu;
                }

                // Match mahcu/rules.hpp exact draw-time live_draws_left & next_deck_ix semantics.
                const int live_draws_left = std::max(
                    0,
                    static_cast<int>(cand.round.next_deck_ix) -
                        static_cast<int>(cand.round.last_deck_ix) + 1
                );
                const bool rinshan_last = cand.round.can_after_kan && live_wall_is_empty(cand);
                if (!cand.round.can_after_kan) {
                    cand.round.next_deck_ix += 1;
                }
                if (rinshan_last) {
                    cand.round.is_haitei = true;
                }
                mask_after_draw(tables, cand, h14_37, opp, t_draw, rules, live_draws_left, mask);
                if (rinshan_last) {
                    cand.round.is_haitei = false;
                }
                if (!cand.round.can_after_kan) {
                    cand.round.next_deck_ix -= 1;
                }
                cand.round.last_draw = static_cast<i8>(t_draw);
            }
            std::memcpy(cand.legal_action_mask, mask, kMaxActions);
            std::memcpy(cand.players.legal_action_mask[opp], mask, kMaxActions);

            ShantenOutV71 sh{};
            V72SharedForV73 v73_shared{};
            V72SharedForV73* v73_shared_ptr = is_v73 ? &v73_shared : nullptr;
            u16* v8_ext_dst = (is_v8 && out.tok_ext_u16.ptr != nullptr)
                ? (out.tok_ext_u16.ptr + iu * static_cast<std::size_t>(kTpuTokExtFloatsV8))
                : nullptr;
            encode_actor_tokens_v72_fast(
                tables,
                cand,
                rules,
                meta,
                false,
                tok_dst,
                &sh,
                v73_shared_ptr,
                v8_ext_dst
            );

            if (pair.ev_len > 0) {
                std::memcpy(
                    ev_dst,
                    pair.events.data(),
                    static_cast<std::size_t>(pair.ev_len) * sizeof(u32)
                );
            }
            if (pair.ev_len < max_ev) {
                std::memset(
                    ev_dst + pair.ev_len,
                    0,
                    static_cast<std::size_t>(max_ev - pair.ev_len) * sizeof(u32)
                );
            }
            out.event_lens.ptr[iu] = static_cast<i32>(pair.ev_len);

            i8 d_tmp[125 * 16];
            const int lc = clamp_int(
                encode_action_descriptors_v71(cand, sh.riichi_tenpai_mask, nullptr, d_tmp),
                0,
                32
            );
            if (lc > 0) {
                std::memcpy(desc_dst, d_tmp, static_cast<std::size_t>(lc) * 16U);
            }
            if (lc < 32) {
                std::memset(
                    desc_dst + static_cast<std::size_t>(lc) * 16U,
                    0,
                    static_cast<std::size_t>(32 - lc) * 16U
                );
            }
            out.legal_counts.ptr[iu] = static_cast<i32>(std::max(lc, 1));

            if (is_v73) {
                encode_v73_ext_and_cand_feat(
                    tables,
                    cand,
                    rules,
                    meta,
                    sh,
                    desc_dst,
                    lc,
                    pair.ev_len,
                    false,
                    out.tok_ext_u16.ptr + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    out.cand_feat_u16.ptr + iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    v73_shared_ptr
                );
            }

            int found_ci = -1;
            for (int ci = 0; ci < lc; ++ci) {
                if (static_cast<int>(static_cast<u8>(desc_dst[ci * 16])) == target_act) {
                    found_ci = ci;
                    break;
                }
            }
            out.target_c_idx.ptr[iu] = static_cast<i32>(found_ci);
        }
    };

    if (n_items >= 8) {
        sp.pool().parallel_for_dynamic(
            n_items,
            belief_detail::compute_chunk(n_items, sp.num_threads(), 8),
            run_items
        );
    } else {
        run_items(0, n_items);
    }

    // Race-free deterministic reduction of post_tR_furiten_pen[g, k].
    for (int idx = 0; idx < n_items; ++idx) {
        const auto iu = static_cast<std::size_t>(idx);
        const float pen = item_fur_pen[iu];
        if (pen != 0.0F) {
            const WorkItem& wi = items[iu];
            out.post_tR_furiten_pen
                .ptr[static_cast<std::size_t>(wi.g) * ku + static_cast<std::size_t>(wi.k)] += pen;
        }
    }
    // Preserve full furiten penalty for any un-snapped Riichi opponent (e.g. post-Riichi ankan)
    // sharing a game with an active SafeBayes opponent.
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const u8 snap_m = out.has_riichi_mask.ptr[gu];
        if (snap_m == 0U) {
            continue;
        }
        const int missing_m = game_genb[gu].cur_rmask & ~static_cast<int>(snap_m);
        if (missing_m == 0) {
            continue;
        }
        for (int k = 0; k < K; ++k) {
            const std::size_t gk = gu * ku + static_cast<std::size_t>(k);
            if (world_valid_g_k != nullptr && world_valid_g_k[gk] == 0U) {
                continue;
            }
            const u8* w_gk = worlds_g_k_4x37 + gk * 148U;
            for (int o = 0; o < 3; ++o) {
                if (((missing_m >> o) & 1) == 0) {
                    continue;
                }
                const u64 wm = belief_detail::seat_tenpai_mask(
                    tables,
                    w_gk + static_cast<std::size_t>(o) * 37U
                );
                if ((wm & game_genb[gu].cur_genb[o]) != 0ULL) {
                    out.post_tR_furiten_pen.ptr[gk] += belief_detail::kFuritenRiichiPenalty;
                }
            }
        }
    }

    return out;
}

}  // namespace hydra3::tpu_host
