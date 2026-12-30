#pragma once

namespace hydra3::v8_joint_dfa {

struct SeatSpec {
    int rc_o = 13;
    std::array<double, kTileFaces> theta{};
    bool tenpai_required = true;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;
    u64 genbutsu_mask = 0ULL;
    bool use_tenpai_mixture = false;
    bool mix_shared_theta = true;
    double mix_b0 = 0.0;
    double mix_b1 = 0.0;
    std::array<double, kTileFaces> theta_tenpai{};

    bool set_odds(const double odds34[kTileFaces]) noexcept {
        if (odds34 == nullptr) {
            theta.fill(0.0);
            return true;
        }
        for (int t = 0; t < kTileFaces; ++t) {
            const double b = odds34[t];
            if (!std::isfinite(b) || b < 0.0) {
                return false;
            }
            theta[static_cast<std::size_t>(t)] = (b > 0.0) ? std::log(b) : detail::kNegInf;
        }
        return true;
    }
};

struct JointTableSpec {
    std::array<u8, kTileFaces> supply{};
    std::array<SeatSpec, kOpponents> seats{};
};

using Joint3SeatSpec = JointTableSpec;

struct JointWorldSample {
    std::array<std::array<u8, kTileFaces>, kOpponents> hands{};
    std::array<u8, kTileFaces> wall{};
    std::array<u8, kOpponents> seat_order = {0U, 1U, 2U};
    double log_Z0_c = detail::kNegInf;
    double log_Z1_r1 = detail::kNegInf;
    double log_Z2_r2 = detail::kNegInf;
    double log_R = detail::kNegInf;
    double log_q_seq = detail::kNegInf;
    double log_weight = detail::kNegInf;
    bool valid = false;
    bool seq_stats_valid = false;
    u64 tilted_plan_tag = 0ULL;
    u8 tilted_dirty_mask = 0U;
};

struct RejectionSampleResult {
    JointWorldSample sample{};
    u64 attempts = 0ULL;
    u64 dead_ends = 0ULL;
    double log_U1 = detail::kNegInf;
    double log_U2 = detail::kNegInf;
    bool accepted = false;
};

struct PseudolikelihoodResult {
    double nll_pl = detail::kPosInf;
    std::array<double, kOpponents> seat_nll{};
    std::array<std::array<double, kTileFaces>, kOpponents> expected_counts{};
    std::array<std::array<double, kTileFaces>, kOpponents> grad_theta{};
    bool valid = false;
};

struct MarkedSuitDfaCensus {
    u32 raw_states = 0U;
    u32 min_states = 0U;
    u32 fwd_states = 0U;
    u32 max_layer_width = 0U;
    u32 total_edges = 0U;
    u32 num_terms = 0U;
    std::size_t lut_bytes = 0U;
};

struct BagRootDpCache {
    bool valid = false;
    int rc_o = 0;
    bool include_copy_mult = true;
    double log_scale = 0.0;
    u8 root_avail[kTileFaces] = {};
    u8 root_orig_cap[kTileFaces] = {};
    double theta[kTileFaces] = {};
    double root_bh_pow[kTileFaces][5] = {};
    double root_w_hat[kTileFaces][5] = {};
    double root_log_w[kTileFaces][5] = {};
    double root_dp[kTileFaces + 1][kMaxConcealed + 1] = {};
};
}  // namespace hydra3::v8_joint_dfa
