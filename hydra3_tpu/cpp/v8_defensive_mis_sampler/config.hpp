#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "v8_joint_dfa_sampler.hpp"
#include "v8_marked_wait_dora_dfa.hpp"

namespace hydra3::v8_joint_dfa {

struct DefensiveMisConfig {
    int target_seat = 0;  // in {0, 1, 2}, chosen strictly from public info
    u64 req_wait_mask = 0ULL;  // shortlist discard faces A (34-bit)
    std::array<u8, kTileFaces> dora_mult34{};
    u8 d_meld = 0;  // target_seat exposed meld dora
    u8 red_unseen_mask3 = 0;  // 3-bit mask of unseen 0m/0p/0s in table supply
    int k_ordinary = 128;
    int k_marked_ron = 32;
    int k_marked_hv = 32;
    double scarcity_delta = 0.25;
};

struct DefensiveMisSample {
    u8 hands34[3][kTileFaces]{};
    u8 wall34[kTileFaces]{};
    u8 hands37[3][37]{};
    u8 wall37[37]{};
    u8 branch_id = 0;  // 0=ordinary, 1=marked_ron, 2=marked_hv
    bool valid = false;
    bool in_e = false;
    bool in_v = false;
    double log_w_mis = -std::numeric_limits<double>::infinity();
    double log_w_base = -std::numeric_limits<double>::infinity();
    double ratio_rmix_over_r0 = 1.0;
};

struct DefensiveMisWorkspace {
    JointDfaWorkspace joint_ws;
    ScarcityPlan scarcity_plan;
    detail_v8_mwd::SharedTargetPairDags shared_pair_dags;
    MarkedWaitPartitionWorkspace wait_ws0;  // for bag/main theta of seat0_tilted
    MarkedWaitPartitionWorkspace wait_ws1;  // for theta_tenpai if 2-branch mixture
    MarkedDoraWorkspace dora_ws0;  // for bag/main theta of seat0_tilted
    MarkedDoraWorkspace dora_ws1;  // for theta_tenpai if 2-branch mixture
    SeatRootDpCache seat1_root_cache;
    SeatRootDpCache seat2_root_cache;
};

struct DefensiveMisBatchSummary {
    int k_eff[3]{0, 0, 0};
    double lam[3]{0.0, 0.0, 0.0};
    double p_e = 0.0;
    double p_v = 0.0;
    double log_a0_c = 0.0;
    u64 eff_g_mask = 0ULL;
    u64 req_eff = 0ULL;
    u8 eff_red_mask3 = 0U;
    int valid_count = 0;
    int dead_end_count = 0;
    bool ok = false;
};

struct DefensiveMisWorldEval {
    double log_w_base = 0.0;
    double log_w_mis = 0.0;
    double ratio_rmix_over_r0 = 1.0;
    bool in_e = false;
    bool in_v = false;
    bool valid = false;
};

// Exact total dora count for a 37-tile concealed hand (0..33 plain counts, 34..36 red-5 flags):
// counts d_meld + sum_f dora_mult34[f] * (h37[f] + red_cnt(f)) + red-5 bonus (+1 per unseen red-5).
inline int dora_count_37(
    const u8 h37[37],
    const std::array<u8, kTileFaces>& dora_mult34,
    u8 d_meld,
    u8 red_unseen_mask3
) noexcept {
    int total = static_cast<int>(d_meld);
    for (int f = 0; f < kTileFaces; ++f) {
        int cnt = static_cast<int>(h37[f]);
        if (f == 4 || f == 13 || f == 22) {
            const int suit = f / 9;
            const int red = static_cast<int>(h37[34 + suit]);
            cnt += red;
            if (((red_unseen_mask3 >> static_cast<unsigned>(suit)) & 1U) != 0U) {
                total += red;
            }
        }
        total += static_cast<int>(dora_mult34[static_cast<std::size_t>(f)]) * cnt;
    }
    return total;
}

}  // namespace hydra3::v8_joint_dfa
