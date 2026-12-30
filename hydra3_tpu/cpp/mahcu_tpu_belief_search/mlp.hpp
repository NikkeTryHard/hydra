#pragma once

#include "riichi_snap_slot.hpp"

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

// Lexicographic S_4 permutations matching
// hydra3_cpp/src/v71_grp_markov.cpp:33-39.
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
            // P0-03 FIX: smooth analytical Plackett-Luce 24-perm score evaluator
            // (never score-blind 1/24!)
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

}  // namespace hydra3::tpu_host
