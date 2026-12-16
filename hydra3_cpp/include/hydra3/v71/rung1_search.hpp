#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/rl.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

namespace hydra3::v71 {

// Rung-1 Hydra-Search configuration (test-time compute on existing v7.1.1 checkpoints).
// Disabled by default so all existing eval/serving paths remain bit-identical.
struct V71Rung1SearchConfig {
    bool enabled = false;
    int num_worlds = 64;  // K paired CRN worlds (64 fast / 128 deep)
    int max_candidates = 4;  // top-m actions expanded in 1-orbit rollout (<= 1 => Oorasu-only)
    int max_orbit_plies = 12;  // safety cap on blind opponent steps (1 orbit + call chains)
    int search_hero_turns = 1;  // Hero non-win turns before priv_ema leaf cutoff (1 or 2 orbits)
    int stage2_hero_turns = 0;  // >0 overrides Hero turns on Stage-2 (e.g. 3-16 = Ataraxos deep)
    int stage2_max_plies = 0;  // >0 overrides max plies on Stage-2 (e.g. 32-64)
    int anytime_rounds = 1;  // >1 pools R fresh Stage-2 world batches (R*K2 worlds, 0 extra VRAM)
    int exact_endgame_wall = 12;  // play all the way to settlement when live_wall <= N (0=off)
    int stage1_worlds = 0;  // >0 enables 2-stage unbiased Sequential Halving (e.g. 32 -> 128)
    int stage1_candidates = 6;  // Stage-1 wide screening candidate count (e.g. 6 -> max_candidates)
    int stage1_max_plies = 0;  // >0 overrides max plies on Stage-1 screening (0 => max_orbit_plies)
    float stage1_ucb_z = 1.5F;  // Stage-1 early-exit UCB multiplier on paired SE
    float stage1_logit_gap =
        0.0F;  // >0 prunes Stage-1 candidates > gap below top1 (keeps top2 & safest)
    float voi_z_thresh = 1.2F;  // Tier-0 VoI early exit logit gap on non-tactical turns
    float voi_tactical_z_thresh = 2.5F;  // early exit on >92% confident tactical/call turns
    float b2a_tactical_thresh = 0.35F;  // max opp B2a tenpai prob that promotes turn to tactical
    float tau_search = 12.0F;  // God-Equation variational temperature (Tenhou 10d pts)
    float sparta_margin_pt = 1.5F;  // minimum paired CRN advantage (pt) to override prior top-1
    float sparta_z = 1.5F;  // paired SE multiplier for SPARTA safety guard
    float ppo_lambda = 8.5F;  // Tenhou 10d utility weight: [90, 45, 0, -15 * lambda]
    float oorasu_tau = 2.0F;  // South-4 Oorasu pMCPA temperature for exact Ron/Tsumo win choices
    float oorasu_sashikomi_tau = 20.0F;  // conservative South-4 discard Sashikomi temperature
    float vrpo_q_weight = 0.5F;  // blend weight for VRPO Q-head when paired with 1-orbit rollout
    float sir_clip_lo = 0.20F;  // defensive IS lower clip for Bayesian Riichi-tile reweighting
    float sir_clip_hi = 4.00F;  // defensive IS upper clip for Bayesian Riichi-tile reweighting
    float sir_prior_mix = 0.0F;  // Obscuro B.3.2 defensive blend of uniform prior with SIR weights
    float public_leaf_blend = 0.0F;  // blend weight for actor's public value_4c head at leaf cutoff
    float rollout_opp_temp = 0.0F;  // >0 enables CRN-paired stochastic opponent rollouts (0=argmax)
    float magnet_alpha = 0.0F;  // Ataraxos Dual-KL weight on magnet_ckpt log-prior
    float risk_beta = 0.0F;  // LuckyJ OLSS risk-averse penalty on worst opponent-group shortfall
    float sepot_bias = 1.25F;  // SePoT logit transform strength (aggro/menzen-dama/push archetypes)
    float budget_ms = 0.0F;  // >0 enforces anytime per-turn wall budget (e.g. 4500ms for 5s clock)
    bool enable_sepot_styles = false;  // Zero-VRAM SePoT 4-archetype opponent transforms (1 fwd)
    bool crn_opp_groups = false;  // Pair identical worlds across all OLSS/SePoT opponent groups
    bool stage1_multi_opp =
        false;  // Enable multi-style OLSS/SePoT opponents during Stage-1 halving
    bool enable_abd_hero_matrix =
        false;  // ABD Cross-Fitted Hero x Opponent continuation matrix (requires s2-hero-turns >= 2)
    bool riichi_exact_settle =
        false;  // Auto-extend Stage-2 to full settlement when top cands compare Riichi vs Dama
    bool no_riichi_upgrade =
        false;  // Preserve champion Dama traps by blocking non-Riichi -> Riichi overrides
    float minimax_opp_tol =
        -1.0F;  // >=0: Lean 4 Thm 8 hard convex-hull gate requiring min_g dq_g >= -minimax_opp_tol
    bool mixed_opp_seats =
        false;  // Add heterogeneous mixed-table group (3 distinct opp models per table) to rollouts
    bool obscuro_purify =
        false;  // require challenger stability across both halves of anytime rounds
    bool enable_sir_riichi = false;  // Bayesian P_actor(Riichi+tile | w_k) belief reweighting
    bool enable_sir_tedashi = false;  // extend SIR likelihood to non-Riichi latest tedashi discards
    int mcmc_steps = 0;  // >0 runs Hybrid IMH + RingSwap MCMC sweeps on Stage-2 worlds
    bool mcmc_tedashi = false;  // include non-Riichi latest tedashi discards in MCMC likelihood
    float mcmc_anchor_frac = 0.25F;  // Obscuro B.3.2 defensive prior-anchor fraction during MCMC
    bool riichi_only = false;  // restrict rollout strictly to opp Riichi / All-Last / late-wall
    bool tactical_only = false;  // skip rollout on quiet turns (non-tactical & max B2a < thresh)
    bool enable_oorasu_sashikomi = true;
    bool enable_1orbit_rollout = true;
    bool include_safest_discard = true;  // include min deal-in discard in top-m under opp threat
    bool prefer_bf16_vbank = true;  // RTX 5070 inference-only fused BF16 opt-in
    PrecisionMode precision = PrecisionMode::Bf16Sr;
    std::string grp_path;  // optional grp_v71.bin for calibrated GRP + residual priv_ema
    std::string vrpo_q_ckpt;  // optional Phase-5A *.vrpo_q.safetensors privileged Q-head
    std::string magnet_ckpt;  // optional BC anchor checkpoint for Ataraxos Dual-KL mirror descent
    std::vector<std::string> opp_ckpts;  // optional Phase-5B exploiter checkpoints for OLSS Stage-2
    std::vector<std::string> hero_cont_ckpts;  // optional Hero continuation ckpts for ABD Matrix
    mahcu::RuleConfig rules{};  // ruleset forwarded to All-Last Oorasu pMCPA (default: Tenhou red)
    int round_limit = 7;  // default round limit for Oorasu pMCPA (7=South-4, 3=East-4 tonpuusen)
};

struct V71Rung1SearchStats {
    std::uint64_t total_turns = 0U;
    std::uint64_t voi_early_exits = 0U;
    std::uint64_t oorasu_win_turns = 0U;
    std::uint64_t oorasu_sashikomi_turns = 0U;
    std::uint64_t rollout_turns = 0U;
    std::uint64_t sh_early_exits = 0U;
    std::uint64_t sir_reweighted_turns = 0U;
    std::uint64_t mcmc_turns = 0U;
    std::uint64_t mcmc_proposals = 0U;
    std::uint64_t mcmc_accepts = 0U;
    std::uint64_t ponder_steps = 0U;
    std::uint64_t ponder_hits = 0U;
    std::uint64_t sparta_overrides = 0U;
    std::uint64_t sparta_vetoes = 0U;
    double total_ms = 0.0;
    double world_sample_ms = 0.0;
    double dealin_ms = 0.0;
    double rollout_ms = 0.0;
};

// Host buffers for K sampled hidden worlds satisfying exact 136-tile Mahjong conservation.
struct V71BeliefSampleResult {
    int num_worlds = 0;
    std::vector<std::uint8_t> opp_hands_3x34;  // [K, 3, 34]
    std::vector<std::uint8_t> opp_aka_3x3;  // [K, 3, 3]
    std::vector<std::uint8_t> wall_bag_34;  // [K, 34]
    std::vector<std::uint8_t> wall_aka_3;  // [K, 3]
    std::vector<std::uint64_t> world_seeds;  // [K]
    std::array<std::uint32_t, 3> tenpai_worlds{};
    int adapted_survivors = -1;  // >= 0 after adapt_v71_pondered_worlds; -1 for fresh samples
};

// Samples K tile-conserved hidden opponent hands + unseen wall bags conditioned on
// v7.1.1 belief heads:
//   - b1_logits_34x4 [34, 4]: class 0=wall, 1=shimo, 2=toimen, 3=kami (optional; nullptr => uniform)
//   - b2a_logits_3 [3]:       tenpai logit per relative opp (optional; nullptr => riichi-only)
//   - b2b_logits_3x34 [3,34]: conditional wait logit P(wait f | tenpai) (optional)
// Uses constructive tenpai hand assembly (for Riichi / B2a-tenpai opponents) followed by
// 6-iteration Bregman/Sinkhorn projection and exact capacity-preserving discrete sampling.
void sample_v71_belief_worlds_host(
    const mahcu::State& root,
    int hero_seat,
    const float* b1_logits_34x4,
    const float* b2a_logits_3,
    const float* b2b_logits_3x34,
    int num_worlds,
    std::uint64_t seed,
    V71BeliefSampleResult& out
);

// Pure-host conservation verifier for world `world_idx` in `worlds`.
// Asserts:
//   - total tiles across hero + 3 opps + melds + uncalled rivers + omote dora + wall_bag == 136
//   - exactly 4 copies of every face 0..33
//   - exactly 1 copy of each red-5 {0m, 0p, 0s} and red-5 ownership implies face-5 count >= 1
//   - every opponent r has concealed count == 13 - 3 * meld_counts[opp]
//   - wall_bag sum == (next_deck_ix + 1) - n_visible_dora - total_kans
[[nodiscard]] bool verify_v71_belief_world_conservation(
    const mahcu::State& root,
    int hero_seat,
    const V71BeliefSampleResult& worlds,
    int world_idx,
    std::string* err_out = nullptr
);

// Maps a v7.1 fused-Riichi action ID (0..124) to its discarded tile37 (0..36), or 255 if non-discard.
[[nodiscard]] std::uint8_t v71_action_to_discard_tile37(
    int action_id,
    const mahcu::State& root
) noexcept;

// Applies one exact 136-tile & red-5 conserving physical RingSwap move (arXiv:2311.14651)
// on world `world_idx` between opponent `target_rel` (0..2) and another unseen bag (wall=0 or
// another non-Riichi opponent). Writes the proposed world into `dst_*` and returns the exact
// log B1 prior ratio log(P_b1(w') / P_b1(w)) for Metropolis-Hastings detailed balance.
[[nodiscard]] float propose_v71_ringswap_world(
    const V71BeliefSampleResult& src,
    int world_idx,
    int target_rel,
    std::uint8_t non_riichi_mask,
    const float* b1_logits_34x4,
    std::uint64_t rng_seed,
    std::uint8_t* dst_opp_hands_3x34,
    std::uint8_t* dst_opp_aka_3x3,
    std::uint8_t* dst_wall_bag_34,
    std::uint8_t* dst_wall_aka_3
) noexcept;

// Key identifying the public table state + Hero hand of a pondered K-world belief bank.
struct V71PonderSlotKey {
    int hero_seat = -1;
    int round = -1;
    int honba = -1;
    int live_wall = -1;
    int total_discards = -1;
    int total_melds = -1;
    int dora_len = -1;
    std::uint8_t riichi_mask = 0U;
    std::uint64_t river_hash = 0ULL;
    std::array<std::int8_t, mahcu::kTileTypesWithRed> hero_hand37{};
};

[[nodiscard]] V71PonderSlotKey make_v71_ponder_key(const mahcu::State& st, int hero_seat) noexcept;

// Adapts a pondered K-world belief bank from `prev_key` (opponent turn / pre-draw) to `root`
// (Hero claim or draw turn), preserving 100% exact 136-tile & red-5 conservation via exact
// wall-draw subtraction + SMC resampling of non-surviving particles.
// Returns surviving particle count (>= 0) on success, or -1 if incompatible / <25% survival.
[[nodiscard]] int adapt_v71_pondered_worlds(
    const mahcu::State& root,
    int hero_seat,
    const V71PonderSlotKey& prev_key,
    const V71BeliefSampleResult& prev_worlds,
    std::uint64_t resample_seed,
    V71BeliefSampleResult& out_worlds
);

// Precomputed root actor + belief forward outputs supplied by batched multi-game evaluators
// to bypass redundant batch=1 root inference inside V71Rung1SearchRunner.
struct V71PrecomputedRoot {
    int lc = 0;
    bool has_beliefs = false;
    std::vector<float> raw_logits;
    std::vector<std::int8_t> raw_desc;
    std::array<float, 34U * 4U> b1{};
    std::array<float, 3U> b2a{};
    std::array<float, 3U * 34U> b2b{};
};

// Test-time Rung-1 Hydra-Search runner over existing v7.1.1 actor (+ optional priv_ema critic).
class V71Rung1SearchRunner {
public:
    V71Rung1SearchRunner(
        const mahcu::Tables& tables,
        const V71PolicyParams& actor,
        const V71PolicyParams* priv_critic,
        V71Rung1SearchConfig cfg,
        cudaStream_t stream = nullptr
    );
    ~V71Rung1SearchRunner();

    V71Rung1SearchRunner(const V71Rung1SearchRunner&) = delete;
    V71Rung1SearchRunner& operator=(const V71Rung1SearchRunner&) = delete;
    V71Rung1SearchRunner(V71Rung1SearchRunner&&) = delete;
    V71Rung1SearchRunner& operator=(V71Rung1SearchRunner&&) = delete;

    static constexpr std::uint32_t kUnsetPonderSlot = 0xFFFFFFFFU;

    // Selects a legal v7.1 fused-Riichi action (0..124) for `root.current_player`.
    [[nodiscard]] int select_action(
        const mahcu::State& root,
        std::uint64_t turn_seed,
        mahcu::DealInTable34* dealin_out = nullptr,
        std::uint32_t ponder_slot = kUnsetPonderSlot
    );

    // Same as select_action, reusing batched root actor+belief outputs to skip batch=1 root fwd.
    [[nodiscard]] int select_action_precomputed(
        const mahcu::State& root,
        const V71PrecomputedRoot& pre,
        std::uint64_t turn_seed,
        mahcu::DealInTable34* dealin_out = nullptr,
        std::uint32_t ponder_slot = kUnsetPonderSlot
    );

    // Opponent-turn persistent SMC + RingSwap MCMC belief pondering for `slot`.
    // Runs `mcmc_steps` sweeps on `pub_state` during opponent think time and caches converged
    // worlds for instant zero-latency reuse when Hero's turn arrives. Returns total sweeps cached.
    [[nodiscard]] int ponder_step(
        std::uint32_t slot,
        const mahcu::State& pub_state,
        int mcmc_steps,
        std::uint64_t seed
    );

    void clear_ponder_slot(std::uint32_t slot) noexcept;

    [[nodiscard]] const V71Rung1SearchConfig& config() const noexcept {
        return cfg_;
    }

    [[nodiscard]] const V71Rung1SearchStats& stats() const noexcept {
        return stats_;
    }

    void reset_stats() noexcept {
        stats_ = {};
    }

private:
    struct Impl;
    V71Rung1SearchConfig cfg_{};
    V71Rung1SearchStats stats_{};
    std::unique_ptr<Impl> impl_;
};

// Paired 4-seat duplicate evaluation: focal seat plays V71Rung1SearchRunner while the other
// 3 seats play batched 0-ply `reference`. Uses identical duplicate wall seeds as evaluate_v71_paired_gpu.
[[nodiscard]] V71EvalResult evaluate_v71_rung1_paired(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams* cand_priv_critic,
    const V71PolicyParams& reference,
    const V71Rung1SearchConfig& search_cfg,
    int blocks,
    std::uint64_t seed,
    int cohort_blocks = 16,
    cudaStream_t stream = nullptr,
    V71Rung1SearchStats* search_stats_out = nullptr
);

}  // namespace hydra3::v71
