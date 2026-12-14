#pragma once

#include <cstdint>

#include "mahcu/common.hpp"

namespace mahcu {

// Optional South-4 / West Oorasu per-world terminal utility aggregation specification.
// When enabled, `compute_analytical_dealin_table` evaluates exact single/double/triple Ron
// score transfers, game-end conditions (Tobi / Agariyame / >=30k / West-4), and rank payoffs
// INSIDE every sampled world k before averaging (eliminating Jensen's inequality error from
// averaging Ron points prior to computing rank utility).
struct OorasuDealInSpec {
    bool enabled = false;
    float payoff[kPlayers] = {1.0F, 0.5F, 0.0F, -1.5F};
};

// Exact Rao-Blackwellized 34-face immediate deal-in / Ron expectation table
// aggregated across K sampled belief worlds on GPU (< 0.1 ms, STACK: 0).
struct DealInTable34 {
    float deal_in_prob[kTileTypes] = {};  // P(at least one opp Rons face t)
    float expected_ron_pts[kTileTypes] = {};  // E[total Ron pts paid | Ron on face t]
    float opp_ron_prob[kTileTypes][3] = {};  // per rel opp (0=shimo, 1=toimen, 2=kami)
    float opp_ron_pts[kTileTypes][3] = {};  // E[pts paid to rel opp | rel opp Rons face t]
    float expected_ron_pts_red5[3] = {};  // E[total Ron pts paid | Ron on 0m/0p/0s]
    float opp_ron_pts_red5[3][3] = {};  // E[pts paid to rel opp | Ron on 0m/0p/0s]
    std::uint32_t world_count = 0U;
    std::uint32_t tenpai_opp_worlds[3] = {};  // count of worlds where rel opp is tenpai & !furiten
    // Exact empirical joint distribution over the 8 (opp0, opp1, opp2) tenpai bitmasks
    // INCLUDING furiten opponents (for exact Ryukyoku noten payments and dealer renchan).
    std::uint32_t joint_tenpai_mask_worlds[8] = {};
    // Exact conditional Haitei joint tenpai histogram given NO opponent Rons face t:
    // cond_no_ron_tenpai_mask_worlds[t][mask] = worlds where nobody Rons t AND tenpai bitmask==mask.
    std::uint32_t cond_no_ron_tenpai_mask_worlds[kTileTypes][8] = {};
    // Exact per-world Oorasu Ron terminal & continuation utility sums (populated when
    // OorasuDealInSpec::enabled == true, including simultaneous double/triple Ron & head-bump).
    std::uint32_t oorasu_per_world_valid = 0U;
    float oorasu_ron_term_util_sum[kTileTypes] = {};
    float oorasu_ron_cont_util_sum[kTileTypes] = {};
    std::uint32_t oorasu_ron_term_worlds[kTileTypes] = {};
    std::uint32_t oorasu_ron_cont_worlds[kTileTypes] = {};
    float oorasu_ron_term_util_sum_red5[3] = {};
    float oorasu_ron_cont_util_sum_red5[3] = {};
    std::uint32_t oorasu_ron_term_worlds_red5[3] = {};
    std::uint32_t oorasu_ron_cont_worlds_red5[3] = {};
};

// Device pointer views for injecting K sampled hidden worlds into lanes [0..num_worlds-1]
// of a fast-eligible CudaBatch already cloned from Hero's public root state.
//
// Conservation contract (caller-enforced, verified in unit tests):
// - opp_hands_3x34[k, r, f] holds concealed counts (0..4) for rel opp r in {0,1,2} (shimo,toimen,kami).
// - opp_aka_3x3[k, r, s] holds 0/1 concealed red-5 ownership for suit s in {0=m, 1=p, 2=s}.
// - wall_bag_34[k, f] holds remaining unseen counts (0..4) for live wall + unseen dead wall.
// - wall_aka_3[k, s] holds 0/1 remaining unseen red-5 indicator in the wall bag.
// - world_seeds[k] seeds the deterministic Fisher-Yates shuffle of wall_bag into deck[] and ura-dora.
struct BeliefWorldInjectViews {
    const std::uint8_t* opp_hands_3x34 = nullptr;  // [K * 3 * 34]
    const std::uint8_t* opp_aka_3x3 = nullptr;  // [K * 3 * 3]
    const std::uint8_t* wall_bag_34 = nullptr;  // [K * 34]
    const std::uint8_t* wall_aka_3 = nullptr;  // [K * 3] (optional; nullptr -> 0)
    const std::uint64_t* world_seeds = nullptr;  // [K]
    int hero_seat = 0;  // absolute seat [0..3]
    int num_worlds = 0;  // K <= batch.games
};

// Compact 32-byte per-lane state summary extracted on GPU for search rollouts & eval pre-filtering,
// eliminating full 2,256-byte State unpacking on every ply (STACK: 0).
struct LaneRolloutMeta {
    std::int32_t scores[kPlayers] = {};
    std::int32_t honba = 0;
    std::uint8_t init_wind[kPlayers] = {};
    std::int8_t round = 0;
    std::int8_t kyotaku = 0;
    std::int8_t current_player = 0;
    std::uint8_t done = 0U;  // bit0=terminated, bit1=truncated
    std::int8_t live_wall = 0;
    std::uint8_t riichi_mask = 0U;  // bit p = players.riichi[p]
    std::uint8_t open_meld_mask =
        0U;  // bits 0..3 = seat p has >=1 meld; bits 4..7 = seat p has >=2 melds
    std::uint8_t pad1 = 0U;
};

}  // namespace mahcu
