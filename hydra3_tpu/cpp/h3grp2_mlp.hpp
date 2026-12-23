#pragma once
// Standalone, zero-dependency, AVX-512-friendly H3GRP2 V_grp MLP loader & forward/Jacobian
// evaluator (91,772B H3GRP2 binary ABI). Shared cleanly across TPU host and CUDA host without
// pulling in mahcu_tpu_belief_search.hpp or colliding with hydra3::tpu_host::H3Grp2Mlp.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hydra3::vgrp {

inline constexpr float kDefaultPayoffPl120[4] = {
    0.75F,
    5.0F / 12.0F,
    -1.0F / 12.0F,
    -13.0F / 12.0F,
};
inline constexpr std::uint8_t kMagic[8] = {'H', '3', 'G', 'R', 'P', '2', 0U, 0U};
inline constexpr std::uint32_t kHdr[5] = {1U, 25U, 128U, 128U, 24U};
inline constexpr std::size_t kHeaderBytes = 28U;
inline constexpr std::size_t kPayloadFloats = 22936U;
inline constexpr std::size_t kTotalBytes = kHeaderBytes + kPayloadFloats * 4U;
static_assert(kTotalBytes == 91772U && std::endian::native == std::endian::little);

// Lexicographic S_4 permutations matching hydra3_cpp/src/v71_grp_markov.cpp:33-39.
inline constexpr std::uint8_t kPerms24[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
    {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
    {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
};

struct RuleParams {
    bool west_round_enabled = true;
    bool agariyame_enabled = true;
    bool tobi_enabled = true;
    int round_limit = 7;
    int target_score = 30000;
    int sudden_death_rounds = 4;
};

struct GrpEvalResult {
    float probs[4][4] = {};
    float util[4] = {};
    bool ended = false;
};

class H3Grp2Mlp {
public:
    static constexpr std::size_t kOffW1 = 0U;
    static constexpr std::size_t kOffB1 = 3200U;
    static constexpr std::size_t kOffW2 = 3328U;
    static constexpr std::size_t kOffB2 = 19712U;
    static constexpr std::size_t kOffW3 = 19840U;
    static constexpr std::size_t kOffB3 = 22912U;

    static void sanitize_iw(const std::uint8_t in[4], std::uint8_t out[4]) noexcept {
        unsigned m = 0U;
        for (int i = 0; i < 4; ++i) {
            m |= (in[i] < 4U) ? (1U << in[i]) : 0U;
            out[i] = in[i];
        }
        if (m != 0xFU) {
            for (int i = 0; i < 4; ++i) {
                out[i] = static_cast<std::uint8_t>(i);
            }
        }
    }

    static int compute_rank(
        const std::int32_t sc_pts[4],
        const std::uint8_t iw[4],
        int target
    ) noexcept {
        const int t = target & 3;
        const std::int32_t st = sc_pts[t];
        const std::uint8_t wt = iw[t];
        int rk = 0;
        for (int p = 0; p < 4; ++p) {
            if (p != t && (sc_pts[p] > st || (sc_pts[p] == st && iw[p] < wt))) {
                ++rk;
            }
        }
        return rk;
    }

    static bool game_ends(
        const std::int32_t sc_pts[4],
        const std::uint8_t iw[4],
        int dealer,
        int round_num,
        bool dealer_continues,
        const RuleParams& r
    ) noexcept {
        if (r.tobi_enabled && (sc_pts[0] < 0 || sc_pts[1] < 0 || sc_pts[2] < 0 || sc_pts[3] < 0)) {
            return true;
        }
        const bool final_round = (round_num >= r.round_limit);
        const bool last_extra = (round_num >= r.round_limit + r.sudden_death_rounds);
        const bool deal_passes =
            !dealer_continues || (r.agariyame_enabled && compute_rank(sc_pts, iw, dealer & 3) == 0);
        const std::int32_t mx01 = (sc_pts[0] > sc_pts[1]) ? sc_pts[0] : sc_pts[1];
        const std::int32_t mx23 = (sc_pts[2] > sc_pts[3]) ? sc_pts[2] : sc_pts[3];
        const std::int32_t best_sc = (mx01 > mx23) ? mx01 : mx23;
        if (r.west_round_enabled) {
            return (last_extra && !dealer_continues) ||
                (final_round && deal_passes && best_sc >= r.target_score);
        }
        return final_round && deal_passes;
    }

    static void encode_features(
        const std::int32_t sc_pts[4],
        const std::uint8_t init_wind[4],
        int gk,
        int honba,
        int kyo,
        const RuleParams& r,
        float x[25]
    ) noexcept {
        std::uint8_t iw[4];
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
        const int gk_clamped = std::clamp(gk, 0, 11);
        x[11 + gk_clamped] = 1.0F;
        x[23] = (r.west_round_enabled && gk >= r.round_limit + 1) ? 1.0F : 0.0F;
        x[24] = (gk == r.round_limit ||
                 (r.west_round_enabled && gk >= r.round_limit + r.sudden_death_rounds))
            ? 1.0F
            : 0.0F;
    }

    void set_flat_weights(const float* src, std::size_t n) {
        if (src == nullptr || n != kPayloadFloats) {
            throw std::invalid_argument("H3Grp2Mlp: expected 22936 floats");
        }
        for (std::size_t i = 0U; i < n; ++i) {
            if (!std::isfinite(src[i])) {
                throw std::invalid_argument("H3Grp2Mlp: non-finite weight");
            }
            w_[i] = src[i];
        }
        pack_aligned_weights();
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
        std::array<float, kPayloadFloats> tmp{};
        std::memcpy(tmp.data() + kOffW1, w1, 3200U * sizeof(float));
        std::memcpy(tmp.data() + kOffB1, b1, 128U * sizeof(float));
        std::memcpy(tmp.data() + kOffW2, w2, 16384U * sizeof(float));
        std::memcpy(tmp.data() + kOffB2, b2, 128U * sizeof(float));
        std::memcpy(tmp.data() + kOffW3, w3, 3072U * sizeof(float));
        std::memcpy(tmp.data() + kOffB3, b3, 24U * sizeof(float));
        set_flat_weights(tmp.data(), tmp.size());
    }

    void load_bytes(const std::uint8_t* data, std::size_t n) {
        if (data == nullptr || n != kTotalBytes || std::memcmp(data, kMagic, 8U) != 0) {
            throw std::runtime_error("H3Grp2Mlp: invalid size or magic (expected 91772B H3GRP2)");
        }
        std::uint32_t hdr[5];
        std::memcpy(hdr, data + 8U, 20U);
        if (std::memcmp(hdr, kHdr, 20U) != 0) {
            throw std::runtime_error("H3Grp2Mlp: unsupported header version/dimensions");
        }
        std::array<float, kPayloadFloats> tmp{};
        std::memcpy(tmp.data(), data + kHeaderBytes, kPayloadFloats * sizeof(float));
        set_flat_weights(tmp.data(), tmp.size());
    }

    void load_file(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            throw std::runtime_error("H3Grp2Mlp: cannot open " + path);
        }
        const auto pos = ifs.tellg();
        if (pos < 0) {
            throw std::runtime_error("H3Grp2Mlp: cannot stat " + path);
        }
        std::vector<std::uint8_t> buf(static_cast<std::size_t>(pos));
        ifs.seekg(0);
        if (!ifs.read(
                reinterpret_cast<char*>(buf.data()),
                static_cast<std::streamsize>(buf.size())
            )) {
            throw std::runtime_error("H3Grp2Mlp: cannot read " + path);
        }
        load_bytes(buf.data(), buf.size());
    }

    [[nodiscard]] std::vector<std::uint8_t> save_bytes() const {
        std::vector<std::uint8_t> out(kTotalBytes);
        std::memcpy(out.data(), kMagic, 8U);
        std::memcpy(out.data() + 8U, kHdr, 20U);
        std::memcpy(out.data() + kHeaderBytes, w_.data(), kPayloadFloats * sizeof(float));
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

    void reset() noexcept {
        loaded_ = false;
    }

    [[nodiscard]] bool is_loaded() const noexcept {
        return loaded_;
    }

    // Compute seat-major 4x4 placement probability matrix (probs[seat][rank]) via MLP or fallback.
    void eval_probs_mlp_only(
        const std::int32_t sc_pts[4],
        const std::uint8_t init_wind[4],
        int gk,
        int honba,
        int kyo,
        const RuleParams& r,
        float out_probs[4][4]
    ) const noexcept {
        std::uint8_t iw[4];
        sanitize_iw(init_wind, iw);
        float p24[24];
        if (!loaded_) {
            eval_plackett_luce_24(sc_pts, iw, gk, r, p24);
        } else {
            alignas(64) float x32[32] = {};
            encode_features(sc_pts, iw, gk, honba, kyo, r, x32);
            eval_mlp_single_p24(x32, p24);
        }
        marginalize_p24(p24, iw, out_probs);
    }

    // Compute exact post-kyoku placement probabilities (Layer-0 exact termination + Layer-1 MLP).
    void eval_post_kyoku_probs(
        const std::int32_t sc_pts[4],
        const std::uint8_t init_wind[4],
        int dealer,
        int rnd,
        bool dealer_cont,
        int next_honba,
        int next_kyo,
        const RuleParams& r,
        float out_probs[4][4],
        bool* out_ended = nullptr
    ) const noexcept {
        std::uint8_t iw[4];
        sanitize_iw(init_wind, iw);
        if (game_ends(sc_pts, iw, dealer, rnd, dealer_cont, r)) {
            std::memset(out_probs, 0, 16U * sizeof(float));
            for (int p = 0; p < 4; ++p) {
                const int rk = compute_rank(sc_pts, iw, p);
                out_probs[p][rk] = 1.0F;
            }
            if (out_ended != nullptr) {
                *out_ended = true;
            }
            return;
        }
        if (out_ended != nullptr) {
            *out_ended = false;
        }
        eval_probs_mlp_only(
            sc_pts,
            iw,
            dealer_cont ? rnd : (rnd + 1),
            next_honba,
            next_kyo,
            r,
            out_probs
        );
    }

    [[nodiscard]] GrpEvalResult eval_mlp_only(
        const std::int32_t sc_pts[4],
        const std::uint8_t init_wind[4],
        int gk,
        int honba,
        int kyo,
        const float payoff[4],
        const RuleParams& r = RuleParams{}
    ) const noexcept {
        const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
        GrpEvalResult res{};
        eval_probs_mlp_only(sc_pts, init_wind, gk, honba, kyo, r, res.probs);
        for (int ph = 0; ph < 4; ++ph) {
            res.util[ph] = dot4(res.probs[ph], pf);
        }
        return res;
    }

    [[nodiscard]] GrpEvalResult eval_post_kyoku(
        const std::int32_t sc_pts[4],
        const std::uint8_t init_wind[4],
        int dealer,
        int rnd,
        bool dealer_cont,
        int next_honba,
        int next_kyo,
        const float payoff[4],
        const RuleParams& r = RuleParams{}
    ) const noexcept {
        const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
        GrpEvalResult res{};
        eval_post_kyoku_probs(
            sc_pts,
            init_wind,
            dealer,
            rnd,
            dealer_cont,
            next_honba,
            next_kyo,
            r,
            res.probs,
            &res.ended
        );
        for (int ph = 0; ph < 4; ++ph) {
            res.util[ph] = dot4(res.probs[ph], pf);
        }
        return res;
    }

    // Price a post-kyoku state with EACH seat's active A4 u4 payoff profile (1 MLP pass total).
    void eval_post_kyoku_per_seat_u4(
        const std::int32_t sc_pts[4],
        const std::uint8_t init_wind[4],
        int dealer,
        int rnd,
        bool dealer_cont,
        int next_honba,
        int next_kyo,
        const float u4_per_seat[4][4],
        float out_v4[4],
        const RuleParams& r = RuleParams{}
    ) const noexcept {
        float probs[4][4];
        eval_post_kyoku_probs(
            sc_pts,
            init_wind,
            dealer,
            rnd,
            dealer_cont,
            next_honba,
            next_kyo,
            r,
            probs
        );
        for (int s = 0; s < 4; ++s) {
            out_v4[s] = dot4(probs[s], u4_per_seat[s]);
        }
    }

    // Fast finite-difference V_grp + Jacobian dV_grp/d_pts (units: utility per 1 point)
    // priced strictly with EACH seat's active A4 u4 payoff profile (< 1.5 us per call via
    // L1-shared batch-4 AVX-512 matmul). Zero-sum +-8000 pt symmetric perturbations capture both
    // upside gain and downside cliff exposure (e.g. Oorasu 1st-place protection and 4th avoidance).
    void eval_vgrp_u4_per_seat_and_jacobian(
        int round,
        int honba,
        int kyotaku,
        const std::int32_t scores4_pts[4],
        const float u4_per_seat[4][4],
        float out_v4[4],
        float out_dv_dpts4[4],
        const std::uint8_t init_wind_opt[4] = nullptr,
        int dealer_opt = -1,
        const RuleParams& r = RuleParams{}
    ) const noexcept {
        std::uint8_t iw_raw[4] = {0U, 1U, 2U, 3U};
        if (init_wind_opt != nullptr) {
            for (int p = 0; p < 4; ++p) {
                iw_raw[p] = init_wind_opt[p];
            }
        }
        std::uint8_t iw[4];
        sanitize_iw(iw_raw, iw);
        int oya = (dealer_opt >= 0) ? (dealer_opt & 3) : (round & 3);
        if (dealer_opt < 0 && init_wind_opt != nullptr) {
            const std::uint8_t target_w = static_cast<std::uint8_t>(round & 3);
            for (int p = 0; p < 4; ++p) {
                if (iw[p] == target_w) {
                    oya = p;
                    break;
                }
            }
        }

        // Base pre-step V_grp at current kyoku (or exact terminal if already busted/ended).
        float base_probs[4][4];
        const int max_gk = r.round_limit + (r.west_round_enabled ? r.sudden_death_rounds : 0);
        const bool already_term = (round > max_gk) ||
            (r.tobi_enabled &&
             (scores4_pts[0] < 0 || scores4_pts[1] < 0 || scores4_pts[2] < 0 ||
              scores4_pts[3] < 0));
        if (already_term) {
            std::memset(base_probs, 0, sizeof(base_probs));
            for (int p = 0; p < 4; ++p) {
                base_probs[p][compute_rank(scores4_pts, iw, p)] = 1.0F;
            }
        } else {
            eval_probs_mlp_only(scores4_pts, iw, round, honba, kyotaku, r, base_probs);
        }
        for (int s = 0; s < 4; ++s) {
            out_v4[s] = dot4(base_probs[s], u4_per_seat[s]);
        }

        // Build 4 zero-sum +8000 and 4 zero-sum -8000 post-kyoku states.
        // Batch all non-terminal MLP evaluations 4-at-a-time so W1/W2/W3 stay hot in L1/L2!
        constexpr std::int32_t kDeltaPts = 8000;
        constexpr float kInvTwoDelta = 1.0F / static_cast<float>(2 * kDeltaPts);

        float v_plus[4] = {};
        float v_minus[4] = {};

        auto eval_four_perturbed = [&](bool is_plus, float out_u[4]) noexcept {
            alignas(64) float x_batch[4][32] = {};
            int mlp_seats[4] = {};
            int n_mlp = 0;
            for (int s = 0; s < 4; ++s) {
                std::int32_t sc[4];
                for (int p = 0; p < 4; ++p) {
                    sc[p] = scores4_pts[p];
                }
                if (is_plus) {
                    sc[s] += kDeltaPts;
                    if (s == oya) {
                        for (int p = 0; p < 4; ++p) {
                            if (p != s) {
                                sc[p] -= (p == ((s + 1) & 3)) ? 2600 : 2700;
                            }
                        }
                    } else {
                        for (int p = 0; p < 4; ++p) {
                            if (p != s) {
                                sc[p] -= (p == oya) ? 4000 : 2000;
                            }
                        }
                    }
                } else {
                    sc[s] -= kDeltaPts;
                    // Give +8000 to highest-scoring opponent (or split evenly across opponents)
                    // using zero-sum conservation; splitting across 3 opponents avoids
                    // single-opponent discontinuity while staying strictly G^- measurable.
                    for (int p = 0; p < 4; ++p) {
                        if (p != s) {
                            sc[p] += (p == ((s + 1) & 3)) ? 2600 : 2700;
                        }
                    }
                }

                const bool d_cont = is_plus && (s == oya);
                const int nxt_rnd = d_cont ? round : (round + 1);
                const int nxt_honba = d_cont ? (honba + 1) : 0;
                if (game_ends(sc, iw, oya, round, d_cont, r)) {
                    const int rk = compute_rank(sc, iw, s);
                    out_u[s] = u4_per_seat[s][rk];
                } else if (!loaded_) {
                    float p24[24];
                    float probs[4][4];
                    eval_plackett_luce_24(sc, iw, nxt_rnd, r, p24);
                    marginalize_p24(p24, iw, probs);
                    out_u[s] = dot4(probs[s], u4_per_seat[s]);
                } else {
                    encode_features(sc, iw, nxt_rnd, nxt_honba, 0, r, x_batch[n_mlp]);
                    mlp_seats[n_mlp++] = s;
                }
            }
            if (n_mlp == 4) {
                float p24_4[4][24];
                eval_mlp_batch4_p24(x_batch, p24_4);
                for (int b = 0; b < 4; ++b) {
                    const int s = mlp_seats[b];
                    float probs[4][4];
                    marginalize_p24(p24_4[b], iw, probs);
                    out_u[s] = dot4(probs[s], u4_per_seat[s]);
                }
            } else {
                for (int b = 0; b < n_mlp; ++b) {
                    const int s = mlp_seats[b];
                    float p24[24];
                    float probs[4][4];
                    eval_mlp_single_p24(x_batch[b], p24);
                    marginalize_p24(p24, iw, probs);
                    out_u[s] = dot4(probs[s], u4_per_seat[s]);
                }
            }
        };

        eval_four_perturbed(true, v_plus);
        eval_four_perturbed(false, v_minus);

        for (int s = 0; s < 4; ++s) {
            const float diff = v_plus[s] - v_minus[s];
            out_dv_dpts4[s] = (diff > 0.0F) ? (diff * kInvTwoDelta) : 0.0F;
        }
    }

    // Convenience overload accepting a shared 4-rank u4 payoff vector across all 4 seats.
    void eval_vgrp_u4_and_jacobian(
        int round,
        int honba,
        int kyotaku,
        const std::int32_t scores4_pts[4],
        const float u4_4[4],
        float out_v4[4],
        float out_dv_dpts4[4],
        const std::uint8_t init_wind_opt[4] = nullptr,
        int dealer_opt = -1,
        const RuleParams& r = RuleParams{}
    ) const noexcept {
        const float* pf = (u4_4 != nullptr) ? u4_4 : kDefaultPayoffPl120;
        float u4_per_seat[4][4];
        for (int s = 0; s < 4; ++s) {
            for (int rk = 0; rk < 4; ++rk) {
                u4_per_seat[s][rk] = pf[rk];
            }
        }
        eval_vgrp_u4_per_seat_and_jacobian(
            round,
            honba,
            kyotaku,
            scores4_pts,
            u4_per_seat,
            out_v4,
            out_dv_dpts4,
            init_wind_opt,
            dealer_opt,
            r
        );
    }

private:
    static inline float dot4(const float a[4], const float b[4]) noexcept {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    }

    static inline float silu_f32(float x) noexcept {
        return x / (1.0F + std::exp(-x));
    }

    static void marginalize_p24(
        const float p24[24],
        const std::uint8_t iw[4],
        float out_probs[4][4]
    ) noexcept {
        float miw[4][4] = {};
        for (int p = 0; p < 24; ++p) {
            const float pp = p24[p];
            miw[kPerms24[p][0]][0] += pp;
            miw[kPerms24[p][1]][1] += pp;
            miw[kPerms24[p][2]][2] += pp;
            miw[kPerms24[p][3]][3] += pp;
        }
        for (int ph = 0; ph < 4; ++ph) {
            const int slot = iw[ph] & 3U;
            out_probs[ph][0] = miw[slot][0];
            out_probs[ph][1] = miw[slot][1];
            out_probs[ph][2] = miw[slot][2];
            out_probs[ph][3] = miw[slot][3];
        }
    }

    static void softmax24(const float lg[24], float p24[24]) noexcept {
        float mx = lg[0];
        for (int o = 1; o < 24; ++o) {
            if (lg[o] > mx) {
                mx = lg[o];
            }
        }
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

    static void eval_plackett_luce_24(
        const std::int32_t sc_pts[4],
        const std::uint8_t iw[4],
        int gk,
        const RuleParams& r,
        float p24[24]
    ) noexcept {
        float sc_iw[4] = {};
        for (int seat = 0; seat < 4; ++seat) {
            sc_iw[iw[seat] & 3U] = static_cast<float>(sc_pts[seat]);
        }
        const int end_gk = (r.west_round_enabled && gk > r.round_limit)
            ? (r.round_limit + r.sudden_death_rounds + 1)
            : (r.round_limit + 1);
        const float rem_k = std::max(1.0F, static_cast<float>(end_gk - gk));
        const float inv_t = 1.0F / (4500.0F * std::sqrt(rem_k));
        float s_sc[4];
        for (int p = 0; p < 4; ++p) {
            s_sc[p] = (sc_iw[p] - 25000.0F) * inv_t;
        }
        float log_p[24];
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
            log_p[pi] = (v0 - lse0) + (v1 - lse1) + (v2 - lse2);
        }
        softmax24(log_p, p24);
    }

    void pack_aligned_weights() noexcept {
        std::memset(w1_pad32_.data(), 0, w1_pad32_.size() * sizeof(float));
        for (std::size_t j = 0U; j < 128U; ++j) {
            std::memcpy(w1_pad32_.data() + j * 32U, w_.data() + kOffW1 + j * 25U, 25U * 4U);
        }
        std::memcpy(b1_.data(), w_.data() + kOffB1, 128U * sizeof(float));
        std::memcpy(w2_.data(), w_.data() + kOffW2, 16384U * sizeof(float));
        std::memcpy(b2_.data(), w_.data() + kOffB2, 128U * sizeof(float));
        std::memcpy(w3_.data(), w_.data() + kOffW3, 3072U * sizeof(float));
        std::memcpy(b3_.data(), w_.data() + kOffB3, 24U * sizeof(float));
    }

    // 4-row register-blocked matrix-vector kernels for full AVX-512 FMA port saturation.
    template <int kIn, int kOut, bool kSilu>
    static void linear_matvec_blocked4(
        const float* __restrict__ in,
        const float* __restrict__ w,
        const float* __restrict__ b,
        float* __restrict__ out
    ) noexcept {
        static_assert((kOut % 4) == 0 && (kIn % 16) == 0);
        for (int j = 0; j < kOut; j += 4) {
            const float* __restrict__ r0 = w + static_cast<std::size_t>(j + 0) * kIn;
            const float* __restrict__ r1 = w + static_cast<std::size_t>(j + 1) * kIn;
            const float* __restrict__ r2 = w + static_cast<std::size_t>(j + 2) * kIn;
            const float* __restrict__ r3 = w + static_cast<std::size_t>(j + 3) * kIn;
            float s0 = 0.0F;
            float s1 = 0.0F;
            float s2 = 0.0F;
            float s3 = 0.0F;
            for (int i = 0; i < kIn; ++i) {
                const float xi = in[i];
                s0 += r0[i] * xi;
                s1 += r1[i] * xi;
                s2 += r2[i] * xi;
                s3 += r3[i] * xi;
            }
            s0 += b[j + 0];
            s1 += b[j + 1];
            s2 += b[j + 2];
            s3 += b[j + 3];
            if constexpr (kSilu) {
                out[j + 0] = silu_f32(s0);
                out[j + 1] = silu_f32(s1);
                out[j + 2] = silu_f32(s2);
                out[j + 3] = silu_f32(s3);
            } else {
                out[j + 0] = s0;
                out[j + 1] = s1;
                out[j + 2] = s2;
                out[j + 3] = s3;
            }
        }
    }

    // Batched 4-state matmul reading every weight row once for all 4 inputs (4x L1 reuse).
    template <int kIn, int kOut, bool kSilu>
    static void linear_matmul_b4(
        const float in[4][kIn],
        const float* __restrict__ w,
        const float* __restrict__ b,
        float out[4][kOut]
    ) noexcept {
        static_assert((kIn % 16) == 0);
        const float* __restrict__ x0 = in[0];
        const float* __restrict__ x1 = in[1];
        const float* __restrict__ x2 = in[2];
        const float* __restrict__ x3 = in[3];
        for (int j = 0; j < kOut; ++j) {
            const float* __restrict__ rj = w + static_cast<std::size_t>(j) * kIn;
            float s0 = 0.0F;
            float s1 = 0.0F;
            float s2 = 0.0F;
            float s3 = 0.0F;
            for (int i = 0; i < kIn; ++i) {
                const float wij = rj[i];
                s0 += wij * x0[i];
                s1 += wij * x1[i];
                s2 += wij * x2[i];
                s3 += wij * x3[i];
            }
            const float bj = b[j];
            s0 += bj;
            s1 += bj;
            s2 += bj;
            s3 += bj;
            if constexpr (kSilu) {
                out[0][j] = silu_f32(s0);
                out[1][j] = silu_f32(s1);
                out[2][j] = silu_f32(s2);
                out[3][j] = silu_f32(s3);
            } else {
                out[0][j] = s0;
                out[1][j] = s1;
                out[2][j] = s2;
                out[3][j] = s3;
            }
        }
    }

    void eval_mlp_single_p24(const float x32[32], float p24[24]) const noexcept {
        alignas(64) float h1[128];
        alignas(64) float h2[128];
        alignas(64) float lg[24];
        linear_matvec_blocked4<32, 128, true>(x32, w1_pad32_.data(), b1_.data(), h1);
        linear_matvec_blocked4<128, 128, true>(h1, w2_.data(), b2_.data(), h2);
        linear_matvec_blocked4<128, 24, false>(h2, w3_.data(), b3_.data(), lg);
        softmax24(lg, p24);
    }

    void eval_mlp_batch4_p24(const float x32[4][32], float p24[4][24]) const noexcept {
        alignas(64) float h1[4][128];
        alignas(64) float h2[4][128];
        alignas(64) float lg[4][24];
        linear_matmul_b4<32, 128, true>(x32, w1_pad32_.data(), b1_.data(), h1);
        linear_matmul_b4<128, 128, true>(h1, w2_.data(), b2_.data(), h2);
        linear_matmul_b4<128, 24, false>(h2, w3_.data(), b3_.data(), lg);
        for (int b = 0; b < 4; ++b) {
            softmax24(lg[b], p24[b]);
        }
    }

    bool loaded_ = false;
    std::array<float, kPayloadFloats> w_{};
    alignas(64) std::array<float, 128U * 32U> w1_pad32_{};
    alignas(64) std::array<float, 128U> b1_{};
    alignas(64) std::array<float, 128U * 128U> w2_{};
    alignas(64) std::array<float, 128U> b2_{};
    alignas(64) std::array<float, 24U * 128U> w3_{};
    alignas(64) std::array<float, 24U> b3_{};
};

}  // namespace hydra3::vgrp
