#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "types.hpp"

namespace hydra3::vgrp {

class H3Grp2Mlp {
public:
    static constexpr std::size_t kOffW1 = 0U;
    static constexpr std::size_t kOffB1 = 3200U;
    static constexpr std::size_t kOffW2 = 3328U;
    static constexpr std::size_t kOffB2 = 19712U;
    static constexpr std::size_t kOffW3 = 19840U;
    static constexpr std::size_t kOffB3 = 22912U;

    static void sanitize_iw(const std::uint8_t in[4], std::uint8_t out[4]) noexcept;

    static int compute_rank(
        const std::int32_t sc_pts[4],
        const std::uint8_t iw[4],
        int target
    ) noexcept;

    static bool game_ends(
        const std::int32_t sc_pts[4],
        const std::uint8_t iw[4],
        int dealer,
        int round_num,
        bool dealer_continues,
        const RuleParams& r
    ) noexcept;

    static void encode_features(
        const std::int32_t sc_pts[4],
        const std::uint8_t init_wind[4],
        int gk,
        int honba,
        int kyo,
        const RuleParams& r,
        float x[25]
    ) noexcept;

    void set_flat_weights(const float* src, std::size_t n);

    void set_weights(
        const float* w1,
        const float* b1,
        const float* w2,
        const float* b2,
        const float* w3,
        const float* b3
    );

    void load_bytes(const std::uint8_t* data, std::size_t n);

    void load_file(const std::string& path);

    [[nodiscard]] std::vector<std::uint8_t> save_bytes() const;

    void save_file(const std::string& path) const;

    void reset() noexcept;

    [[nodiscard]] bool is_loaded() const noexcept;

    // Compute seat-major 4x4 placement probability matrix (probs[seat][rank]) via
    // MLP or fallback.
    void eval_probs_mlp_only(
        const std::int32_t sc_pts[4],
        const std::uint8_t init_wind[4],
        int gk,
        int honba,
        int kyo,
        const RuleParams& r,
        float out_probs[4][4]
    ) const noexcept;

    // Compute exact post-kyoku placement probabilities (Layer-0 exact termination
    // + Layer-1 MLP).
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
    ) const noexcept;

    [[nodiscard]] GrpEvalResult eval_mlp_only(
        const std::int32_t sc_pts[4],
        const std::uint8_t init_wind[4],
        int gk,
        int honba,
        int kyo,
        const float payoff[4],
        const RuleParams& r = RuleParams{}
    ) const noexcept;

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
    ) const noexcept;

    // Price a post-kyoku state with EACH seat's active A4 u4 payoff profile (1
    // MLP pass total).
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
    ) const noexcept;

    // Fast finite-difference V_grp + Jacobian dV_grp/d_pts (units: utility per 1
    // point) priced strictly with EACH seat's active A4 u4 payoff profile (< 1.5
    // us per call via L1-shared batch-4 AVX-512 matmul). Zero-sum +-8000 pt
    // symmetric perturbations capture both upside gain and downside cliff
    // exposure (e.g. Oorasu 1st-place protection and 4th avoidance).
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
    ) const noexcept;

    // Convenience overload accepting a shared 4-rank u4 payoff vector across all
    // 4 seats.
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
    ) const noexcept;

private:
    static inline float dot4(const float a[4], const float b[4]) noexcept;

    static inline float silu_f32(float x) noexcept;

    static void marginalize_p24(
        const float p24[24],
        const std::uint8_t iw[4],
        float out_probs[4][4]
    ) noexcept;

    static void softmax24(const float lg[24], float p24[24]) noexcept;

    static void eval_plackett_luce_24(
        const std::int32_t sc_pts[4],
        const std::uint8_t iw[4],
        int gk,
        const RuleParams& r,
        float p24[24]
    ) noexcept;

    void pack_aligned_weights() noexcept;

    // 4-row register-blocked matrix-vector kernels for full AVX-512 FMA port
    // saturation.
    template <int kIn, int kOut, bool kSilu>
    static void linear_matvec_blocked4(
        const float* __restrict__ in,
        const float* __restrict__ w,
        const float* __restrict__ b,
        float* __restrict__ out
    ) noexcept;

    // Batched 4-state matmul reading every weight row once for all 4 inputs (4x
    // L1 reuse).
    template <int kIn, int kOut, bool kSilu>
    static void linear_matmul_b4(
        const float in[4][kIn],
        const float* __restrict__ w,
        const float* __restrict__ b,
        float out[4][kOut]
    ) noexcept;

    void eval_mlp_single_p24(const float x32[32], float p24[24]) const noexcept;

    void eval_mlp_batch4_p24(const float x32[4][32], float p24[4][24]) const noexcept;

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
