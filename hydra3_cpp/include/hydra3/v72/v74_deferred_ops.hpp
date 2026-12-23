#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "hydra3/v72/v72_config.hpp"
#include "mahcu/state.hpp"

namespace hydra3::v72 {

#if defined(__CUDACC__)
#define HYDRA3_V74_HD __host__ __device__
#else
#define HYDRA3_V74_HD
#endif

inline constexpr int kV74MaxRidgeChannels = 64;
inline constexpr int kV74DrawCvTiles = 37;
inline constexpr int kV74OppCvCategories = 4;
inline constexpr int kV74NumUtilProfiles = 6;

// A6b: 4-category (0=discard, 1=riichi, 2=meld, 3=other) stop-grad opponent action CV.
// Backward Semi-MDP trace over [T, B] with acting seat strictly zeroed at every tick,
// guaranteeing E[delta_opp | w_t] == 0 across all 3 opponents and all 4 decision categories.
// Provide either (v_exp4_rel_tb, q_chosen4_rel_tb) in actor-relative seat order [T, B, 4]
// or precomputed opp_diff_abs_tb4 = v_exp - q_ch in absolute seat order [T, B, 4].
struct Vr3OppCv4CatArgs {
    const std::uint8_t* actor_seat_tb = nullptr;  // [T, B] acting seat in 0..3
    const std::uint8_t* cat_win_tb = nullptr;  // [T, B] low 2 bits = category in 0..3
    const std::uint8_t* valid_tb = nullptr;  // optional [T, B] non-zero when active
    const std::uint8_t* term_done_tb = nullptr;  // optional [T, B] non-zero on hanchan end
    const std::uint8_t* kyoku_done_tb = nullptr;  // optional [T, B] non-zero on kyoku end
    const std::uint8_t* hero_mask_tb = nullptr;  // optional [T, B] gates adv_io_tb write only
    const std::uint8_t* legal_count_tb = nullptr;  // optional [T, B] masks diffs when lc < 2
    const float* v_exp4_rel_tb = nullptr;  // optional [T, B, 4] actor-relative V_exp(w_t)
    const float* q_chosen4_rel_tb = nullptr;  // optional [T, B, 4] actor-relative Q(w_t, A_t)
    const float* opp_diff_abs_tb4 = nullptr;  // optional [T, B, 4] fallback abs-seat (V - Q)
    float* adv_io_tb = nullptr;  // optional [T, B] adds gamma_chance * dot(w_opp_cat4, x_t)
    float* opp_trace_out_tb4 = nullptr;  // optional [T, B, 4] unit 4-cat traces for ridge fit
    int horizon = 0;
    int games = 0;
    float gamma = 1.0F;
    float gae_lambda = 0.95F;
    float c_inter = 1.0F;  // Decoupled-GAE lam_inter / lam_intra applied to tr on kyoku_done
    float vgrp_keep = 1.0F;  // 1 - vgrp_blend; when < 1.0 scales both tr and ar on kyoku_done
    float gamma_chance = 1.0F;  // lagged OOS chance shrinkage gate in [0, 1]
    float w_opp_cat4[kV74OppCvCategories] = {0.0F, 0.0F, 0.0F, 0.0F};
    bool clamp_weights_01 = true;  // trust-region [0, 1] clamp matching TPU opp_col_slice
};

void launch_v74_vr3_opp_cv_4cat(const Vr3OppCv4CatArgs& a, cudaStream_t stream);

// A6c: Physical-wall conditional expectation subtraction for DrawCV-37:
//   delta[b, r] = d_hat[b, obs, r] - sum_{k=0..36} (U_k / sum_j U_j) * d_hat[b, k, r]
// Emits exact 0.0 on invalid draws (draw_valid == 0, sum U_k <= 0.5, obs not in [0..36],
// or draw_seat >= 4). Rotates into absolute seats when actor_seat_b != nullptr, and splits
// absolute-seat delta into [B, 4, 2] (col 0 = own draw, col 1 = opponent draw).
struct Vr3DrawCv37TraceArgs {
    const float* d_hat_b37_4 = nullptr;  // [B, 37, 4] head predictions
    const std::int8_t* obs_tile37_b = nullptr;  // [B] drawn tile id in 0..36 (< 0 invalid)
    const std::uint8_t* u37_b37 = nullptr;  // [B, 37] unseen physical-wall counts U_k
    const std::uint8_t* draw_seat_b = nullptr;  // [B] absolute seat 0..3 that drew the tile
    const std::uint8_t* draw_valid_b = nullptr;  // [B] non-zero on valid wall draws
    const std::uint8_t* actor_seat_b = nullptr;  // optional [B] rotates rel -> abs seats
    float* delta_out_b4 = nullptr;  // optional [B, 4] zero-mean draw CV
    float* split_own_opp_out_b4x2 = nullptr;  // optional [B, 4, 2] (own_draw, opp_draw)
    int batch = 0;
};

void launch_v74_draw_cv37_trace(const Vr3DrawCv37TraceArgs& a, cudaStream_t stream);

// A6c: Exact centered MSE (huber_delta <= 0) or Huber (huber_delta > 0) head loss & backward:
//   c_hat = d_hat[obs] - E_{k ~ U}[d_hat[k]]
//   L_b = mean_{r=0..3} rho(c_hat[r] - target[r]) + 0.5 * gauge_weight * mean_r(d_mean[r]^2)
// Exact gauge invariance under d_hat[b, :, r] + c(b, r) when gauge_weight == 0.
struct Vr3DrawCv37LossBwdArgs {
    const float* d_hat_b37_4 = nullptr;  // [B, 37, 4] head predictions
    const std::int8_t* obs_tile37_b = nullptr;  // [B] observed tile in 0..36
    const std::uint8_t* u37_b37 = nullptr;  // [B, 37] unseen physical-wall counts
    const std::uint8_t* draw_seat_b = nullptr;  // [B] drawing seat 0..3
    const std::uint8_t* draw_valid_b = nullptr;  // [B] non-zero on valid draws
    const float* target_dv4_b4 = nullptr;  // [B, 4] stop-grad target value delta
    float* d_d_hat_out = nullptr;  // [B, 37, 4] overwritten gradient w.r.t. d_hat
    float* loss_out2 = nullptr;  // optional [2] atomicAdd {weighted_loss_sum, valid_cnt}
    int batch = 0;
    float weight = 1.0F;
    float loss_scale = 1.0F;
    float huber_delta = 0.0F;  // <= 0.0F -> exact centered MSE; > 0.0F -> centered Huber
    float gauge_weight = 0.0F;  // optional quadratic mean-anchoring penalty on d_mean
};

void launch_v74_draw_cv37_loss_bwd(const Vr3DrawCv37LossBwdArgs& a, cudaStream_t stream);

// A6a: K-fold out-of-sample ridge-shrunk OLS solver for C <= kV74MaxRidgeChannels (64),
// covering 20ch VR-2, 28ch AIVAT-28, + 1 imag_deal + 4cat opp CV + 2ch DrawCV-37.
// Accepts either pre-aggregated K-fold FP64 Grams (xty = X^T W (-y)) or direct samples.
struct Vr3AivatOosRidgeArgs {
    const double* fold_xtx = nullptr;  // Mode 1: [K, C, C] weighted X^T X per fold
    const double* fold_xty = nullptr;  // Mode 1: [K, C] weighted X^T (-y) per fold
    const double* fold_cnt = nullptr;  // Mode 1: [K] total weight sum per fold
    const double* fold_x_sum = nullptr;  // optional [K, C] sum w_i x_i for centered OOS cov
    const double* fold_y_sum = nullptr;  // optional [K] sum w_i y_i for centered OOS cov
    const float* samples_x = nullptr;  // Mode 2: [N, C] row-major CV traces
    const float* samples_y = nullptr;  // Mode 2: [N] raw advantage / target residual y
    const float* sample_weights = nullptr;  // optional [N] non-negative omega_i weights
    int num_samples = 0;
    int num_channels = 0;
    int num_folds = 4;
    const float* w_lag_prev = nullptr;  // optional [C] previous-gen w_lag when num_folds == 1
    float* w_out = nullptr;  // [C] final weights (scaled by gamma_oos if apply_shrinkage)
    float* w_raw_out = nullptr;  // optional [C] unshrunk full-fit correlation-ridge weights
    float max_abs_w = 4.0F;
    double corr_ridge = 0.002;
    double min_count = 16.0;
    int opp_col_begin = -1;  // optional [begin, end) clamped to [0.0, 1.0] (A6b)
    int opp_col_end = -1;
    int imag_deal_col = -1;  // optional col fallback when G[col, col] <= 1e-12
    float init_imag_deal_w = 0.0F;
    bool apply_shrinkage = true;
};

struct Vr3AivatOosRidgeResult {
    float w_l2 = 0.0F;
    float gamma_oos = 0.0F;
    double cov_oos = 0.0;
    double var_oos = 0.0;
    int active_channels = 0;
};

Vr3AivatOosRidgeResult solve_v74_aivat_oos_ridge_host(const Vr3AivatOosRidgeArgs& a);

// D3: GPU ring archive capturing South-3/South-4 (round >= 6) mahcu::State snapshots and
// probabilistically resetting finished non-heldout hanchans without mutating live hands.
struct D3OorasuArchive {
    mahcu::State* d_states = nullptr;  // [capacity] device snapshot ring
    std::int32_t* d_prof_id4_opt = nullptr;  // optional [capacity, 4] A4 seat profile IDs
    std::uint32_t* d_write_cursor = nullptr;  // [1] monotonic atomic write count
    std::uint32_t* d_total_replayed = nullptr;  // optional [1] atomic replay counter
    int capacity = 0;
};

D3OorasuArchive v74_d3_archive_alloc(int capacity, bool with_prof_id4 = false);
void v74_d3_archive_free(D3OorasuArchive& archive);
void v74_d3_archive_clear_async(const D3OorasuArchive& archive, cudaStream_t stream);

struct D3CaptureS34Args {
    D3OorasuArchive archive{};
    const mahcu::State* live_states = nullptr;  // [games] device states
    const std::uint8_t* kyoku_done_mask = nullptr;  // optional [games] capture on kyoku_done
    const std::uint8_t* term_done_mask = nullptr;  // optional [games] skip terminated lanes
    const std::int32_t* live_prof_id4_opt = nullptr;  // optional [games, 4]
    int games = 0;
    int min_round = 6;  // 6 = South-3, 7 = South-4 (Oorasu)
};

void launch_v74_d3_capture_s34(const D3CaptureS34Args& a, cudaStream_t stream);

struct D3ResetFinishedLanesArgs {
    D3OorasuArchive archive{};
    mahcu::State* live_states = nullptr;  // [games] only finished non-heldout lanes written
    const std::uint8_t* term_done_mask = nullptr;  // optional [games] (else state.terminated)
    const std::uint8_t* heldout_mask = nullptr;  // optional [games] non-zero lanes skipped
    std::int32_t* live_prof_id4_opt = nullptr;  // optional [games, 4] restored on reset
    std::uint8_t* was_reset_out_opt = nullptr;  // optional [games] 1 if reset from archive
    int games = 0;
    float s34_reset_prob = 0.0F;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
};

void launch_v74_d3_reset_finished_lanes(const D3ResetFinishedLanesArgs& a, cudaStream_t stream);

// A4: Multi-utility training payoff profiles matching TPU MULTI_UTILITY_PROFILES & payoff_vector.
enum class V74UtilProfile : std::uint8_t {
    Arena = 0U,
    MiaiA = 1U,
    Avoid4 = 2U,
    Tenhou = 3U,
    MeanRank = 4U,
    MiaiB = 5U,
};

HYDRA3_V74_HD constexpr V72PayoffVec v74_util_profile_payoff(
    V74UtilProfile profile,
    float uma_lambda = 8.5F
) noexcept {
    if (profile == V74UtilProfile::MiaiA) {
        return V72PayoffVec{{1.432023F, 0.100000F, -0.344008F, -0.788015F}};
    }
    if (profile == V74UtilProfile::Avoid4) {
        return V72PayoffVec{{0.579565F, 0.579565F, 0.579565F, -1.338695F}};
    }
    if (profile == V74UtilProfile::Tenhou) {
        return V72PayoffVec{{1.0F, 0.5F, 0.0F, -(uma_lambda / 6.0F)}};
    }
    if (profile == V74UtilProfile::MeanRank) {
        return V72PayoffVec{{1.0F, 1.0F / 3.0F, -1.0F / 3.0F, -1.0F}};
    }
    if (profile == V74UtilProfile::MiaiB) {
        return V72PayoffVec{{1.214451F, 0.471484F, -0.271484F, -1.014451F}};
    }
    return V72PayoffVec{{1.0F, 0.6F, 0.0F, -1.2F}};
}

#undef HYDRA3_V74_HD

struct A4MultiUtilPayoffArgs {
    const std::uint8_t* profile_id_in = nullptr;  // optional [B, 4] (or [B] if !per_seat)
    const std::uint8_t* reset_mask_opt = nullptr;  // optional [B] skip sampling when 0
    const std::uint8_t* term_rank4_abs_opt = nullptr;  // optional [B, 4] abs-seat ranks 0..3
    std::uint8_t* profile_id_out = nullptr;  // optional [B, 4] (or [B] if !per_seat)
    float* u4_out_b4x4 = nullptr;  // optional [B, 4, 4] per-(lane, seat) payoff vectors
    float* u4_lane_out_b4 = nullptr;  // optional [B, 4] seat-0 / per-lane payoff vector
    float* term_payoff_out_b4 = nullptr;  // optional [B, 4] realized u4[g, s, rank4[g, s]]
    int games = 0;
    float uma_lambda = 8.5F;
    float profile_probs[kV74NumUtilProfiles] = {1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    bool per_seat = true;  // true: independent seat profiles [B, 4]; false: shared per lane
};

void launch_v74_multi_util_payoffs(const A4MultiUtilPayoffArgs& a, cudaStream_t stream);

// A4: Zero-sum actor-only style shaping matching TPU trainer.py:
//   +b winner / -b/3 others for open_win_bonus and dama_win_bonus;
//   -p declarer / +p/3 others for riichi_penalty.
// When actor_seat_tb != nullptr, runs the exact backward Semi-MDP GAE trace over [T, B]
// and adds strictly to adv_io_tb without touching critic returns or placement targets.
struct StyleShapingBonusArgs {
    const std::uint8_t* open_win4_tb = nullptr;  // optional [T, B, 4] non-zero for open agari
    const std::uint8_t* dama_win4_tb = nullptr;  // optional [T, B, 4] non-zero for dama agari
    const std::uint8_t* riichi_decl4_tb = nullptr;  // optional [T, B, 4] non-zero on riichi
    const std::uint8_t* actor_seat_tb = nullptr;  // optional [T, B] enables backward GAE trace
    const std::uint8_t* valid_tb = nullptr;  // optional [T, B]
    const std::uint8_t* term_done_tb = nullptr;  // optional [T, B]
    const std::uint8_t* kyoku_done_tb = nullptr;  // optional [T, B]
    const std::uint8_t* hero_mask_tb = nullptr;  // optional [T, B] gates adv_io_tb write only
    float* bonus4_out_tb4 = nullptr;  // optional [T, B, 4] zero-sum per-step shaping
    float* adv_bonus_out_tb = nullptr;  // optional [T, B] backward-scanned actor bonus trace
    float* adv_io_tb = nullptr;  // optional [T, B] in-place actor advantage += adv_bonus
    int horizon = 1;
    int games = 0;
    float open_win_bonus = 0.0F;
    float dama_win_bonus = 0.0F;
    float riichi_penalty = 0.0F;
    float gamma = 1.0F;
    float gae_lambda = 0.95F;
    float c_inter = 1.0F;  // Decoupled-GAE lam_inter / lam_intra applied to gae on kyoku_done
    float vgrp_keep = 1.0F;  // 1 - vgrp_blend; when < 1.0 scales both gae and ar on kyoku_done
};

void launch_v74_style_shaping_bonus(const StyleShapingBonusArgs& a, cudaStream_t stream);

}  // namespace hydra3::v72
