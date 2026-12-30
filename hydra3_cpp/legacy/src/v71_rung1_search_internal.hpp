#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/phase5.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"

namespace hydra3::v71 {
namespace rung1_detail {

inline constexpr std::size_t kTokFloats =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);  // 2496
inline constexpr std::size_t kMaxCandPerDec = 128U;
inline constexpr std::uint8_t kDescKindCallFirst = 4U;
inline constexpr std::uint8_t kDescKindCallLast = 8U;
inline constexpr std::uint8_t kDescKindRiichi = 3U;
inline constexpr std::uint8_t kDescKindRon = 9U;
inline constexpr std::uint8_t kDescKindTsumo = 10U;

inline void cp_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    cudaMemcpyKind kind,
    cudaStream_t s
) {
    if (bytes > 0U) {
        cuda_check(cudaMemcpyAsync(dst, src, bytes, kind, s), "v71 rung1 memcpy");
    }
}

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    std::size_t count = 0U;

    PinnedBuf() = default;

    explicit PinnedBuf(std::size_t n) {
        if (n > 0U) {
            void* raw = nullptr;
            cuda_check(cudaHostAlloc(&raw, n * sizeof(T), cudaHostAllocDefault), "r1 pinned alloc");
            ptr = static_cast<T*>(raw);
            count = n;
        }
    }

    ~PinnedBuf() {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
        }
    }

    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    PinnedBuf(PinnedBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0U;
    }

    PinnedBuf& operator=(PinnedBuf&& o) noexcept {
        if (this != &o) {
            if (ptr != nullptr) {
                (void)cudaFreeHost(ptr);
            }
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0U;
        }
        return *this;
    }

    [[nodiscard]] T* data() noexcept {
        return ptr;
    }

    [[nodiscard]] const T* data() const noexcept {
        return ptr;
    }

    [[nodiscard]] T* begin() noexcept {
        return ptr;
    }

    [[nodiscard]] T& operator[](std::size_t i) noexcept {
        return ptr[i];
    }

    [[nodiscard]] const T& operator[](std::size_t i) const noexcept {
        return ptr[i];
    }
};

[[nodiscard]] V71KyokuState kyoku_state_from_lane_meta(const mahcu::LaneRolloutMeta& m) noexcept;

[[nodiscard]] inline float rank_util_10d(int rk, float lam) noexcept {
    return (rk == 0) ? 90.0F : ((rk == 1) ? 45.0F : ((rk == 2) ? 0.0F : (-15.0F * lam)));
}

[[nodiscard]] inline float p4_util_10d(const std::array<float, 4>& p4, float lam) noexcept {
    return p4[0] * rank_util_10d(0, lam) + p4[1] * rank_util_10d(1, lam) +
        p4[2] * rank_util_10d(2, lam) + p4[3] * rank_util_10d(3, lam);
}

[[nodiscard]] V71KyokuState kyoku_state_from_mahcu(const mahcu::State& st) noexcept;

[[nodiscard]] V71KyokuState kyoku_start_state_from_mahcu(const mahcu::State& root) noexcept;

[[nodiscard]] std::array<float, 4> residual_softmax4(
    const float* delta_z,
    const std::array<float, 4>& q_k
) noexcept;

[[nodiscard]] V71OorasuDecisionMeta convert_oorasu_meta(const mahcu::MahcuOorasuMeta& src) noexcept;

[[nodiscard]] std::vector<float> log_softmax_vec(const std::vector<float>& z);

[[nodiscard]] double crn_unit_uniform(std::uint64_t seed, int world_k, int ply, int seat) noexcept;

[[nodiscard]] float sepot_hero_logit_delta(
    std::uint8_t kind,
    int act_id,
    int plan,
    float b
) noexcept;

[[nodiscard]] float sepot_logit_delta(std::uint8_t kind, int act_id, int style, float b) noexcept;

struct ObsOppInfo {
    int opp = -1;
    int rel = 0;
    bool is_riichi = false;
    int r_idx = -1;
    int obs_t37 = -1;
    bool obs_tsumo = false;
    int post_turns = 0;
};

struct PairedStats {
    std::vector<float> dq_mean;
    std::vector<float> dq_min;
    std::vector<float> dq_se;
    std::vector<float> z_god;
};

[[nodiscard]] PairedStats compute_paired_stats(
    const std::vector<float>& raw_logits,
    const std::vector<float>& magnet_logp,
    float magnet_alpha,
    const std::vector<int>& top_cands,
    const std::vector<float>& lane_util,
    int cur_k,
    const std::vector<float>& world_weights,
    int n_opp_groups,
    int group_stride,
    int crn_groups,
    float risk_beta,
    float tau_search
);

[[nodiscard]] int select_god_equation_sparta(
    const std::vector<float>& raw_logits,
    const std::vector<float>& magnet_logp,
    const std::vector<int>& top_cands,
    const std::vector<float>& lane_util,
    int cur_k,
    const std::vector<float>& world_weights,
    int n_opp_groups,
    int group_stride,
    int crn_groups,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
);

// Compute the exact worst-case rollout batch size across Stage-1 halving and Stage-2 search.
// Stage-1 clamps init_k to [2, max_k] when 0 < stage1_worlds < max_k, and build_rollout_shortlist
// clamps candidate count to at least 2, so max_b must use the same effective bounds to prevent
// host pinned-buffer and GPU arena overflow when stage1_worlds == 1.
[[nodiscard]] inline int compute_rung1_max_b(
    int max_k,
    int max_m,
    const V71Rung1SearchConfig& cfg,
    bool has_priv
) noexcept {
    int s1_b = 1;
    if (cfg.enable_1orbit_rollout && has_priv && cfg.stage1_worlds > 0) {
        const int eff_s1_k = (cfg.stage1_worlds < max_k) ? std::clamp(cfg.stage1_worlds, 2, max_k)
                                                         : std::min(max_k, cfg.stage1_worlds);
        const int eff_s1_m = std::max(2, cfg.stage1_candidates);
        s1_b = eff_s1_k * eff_s1_m;
    }
    return std::max({1, max_k * max_m, s1_b});
}

struct RootEvalOut {
    int lc = 0;
    int top1 = 0;
    float top1_z = -std::numeric_limits<float>::infinity();
    float top2_z = -std::numeric_limits<float>::infinity();
    bool can_win = false;
    bool has_call_or_riichi = false;
    bool has_beliefs = false;
    std::vector<float> raw_logits;
    std::vector<std::int8_t> raw_desc;
    std::vector<int> cand_act;
    std::vector<std::uint8_t> cand_kind;
    std::array<float, 34U * 4U> b1{};
    std::array<float, 3U> b2a{};
    std::array<float, 3U * 34U> b2b{};
    V71OorasuDecisionMeta ometa{};
};

}  // namespace rung1_detail

struct V71Rung1SearchRunner::Impl {
    const mahcu::Tables* tables_ptr = nullptr;
    const V71PolicyParams* actor = nullptr;
    const V71PolicyParams* priv = nullptr;
    cudaStream_t stream = nullptr;
    int max_k = 64;
    int max_m = 4;
    int max_b = 256;
    int roll_act_cap = 256 * kMaxLegalCandsV71;

    V71PolicyRunner runner;
    V71ForwardWorkspace root_ws;
    V71SharedForwardWorkspace roll_ws;
    V71OorasuPmcpaRunner oorasu;

    mahcu::CudaBatch root_batch;
    mahcu::CudaBatch worlds_batch;
    mahcu::CudaBatch tiled_batch;

    GpuArena arena;
    mahcu::CompactArchiveViews root_turn{};
    kernels::BcV71GatherViews root_gv{};
    std::uint32_t* d_root_idx = nullptr;
    std::uint32_t* d_root_row0 = nullptr;
    std::uint16_t* d_root_slot0 = nullptr;
    std::uint8_t* d_root_seat0 = nullptr;
    mahcu::MahcuOorasuMeta* d_oorasu_meta = nullptr;
    std::uint32_t* d_oorasu_any = nullptr;
    float* d_root_logits = nullptr;
    float* d_b1_logits = nullptr;
    float* d_b2a_logits = nullptr;
    float* d_b2b_logits = nullptr;

    std::uint8_t* d_opp_hands = nullptr;
    std::uint8_t* d_opp_aka = nullptr;
    std::uint8_t* d_wall_bag = nullptr;
    std::uint8_t* d_wall_aka = nullptr;
    std::uint64_t* d_world_seeds = nullptr;
    mahcu::DealInTable34* d_dealin = nullptr;

    mahcu::CompactArchiveViews roll_turn{};
    kernels::BcV71GatherViews roll_gv{};
    std::uint32_t* d_seq_idx = nullptr;
    float* d_roll_logits = nullptr;
    mahcu::i32* d_roll_actions = nullptr;
    float* d_roll_priv_f32 = nullptr;

    float* d_priv_tok_f32 = nullptr;
    float* d_priv_feat_f32 = nullptr;
    float* d_priv_v4_out = nullptr;
    mahcu::LaneRolloutMeta* d_lane_meta = nullptr;
    int* d_ready_r = nullptr;
    int* d_ready_sl = nullptr;

    bool has_vrpo_q = false;
    int vrpo_rank = 0;
    std::size_t vrpo_off_w_act = 0U;
    std::size_t vrpo_off_u_priv = 0U;
    std::size_t vrpo_off_u_act = 0U;
    std::size_t vrpo_off_bias = 0U;
    std::size_t vrpo_numel = 0U;
    GpuArena vrpo_arena;
    float* d_vrpo_ema = nullptr;
    float* d_vrpo_base_logits = nullptr;
    float* d_vrpo_q_pred = nullptr;
    std::int8_t* d_vrpo_desc = nullptr;
    std::uint32_t* d_vrpo_off = nullptr;
    std::uint8_t* d_vrpo_lc = nullptr;
    std::vector<float> h_vrpo_base;
    std::vector<float> h_vrpo_q;
    std::vector<std::int8_t> h_vrpo_desc;
    std::vector<std::uint32_t> h_vrpo_off;
    std::vector<std::uint8_t> h_vrpo_lc;

    std::unique_ptr<V71PolicyParams> magnet_model;
    std::vector<std::unique_ptr<V71PolicyParams>> opp_models;
    std::vector<std::unique_ptr<V71PolicyParams>> hero_cont_owned;
    std::vector<const V71PolicyParams*> hero_cont_ptrs;

    struct PonderSlotState {
        V71PonderSlotKey key{};
        V71BeliefSampleResult worlds{};
        int sweeps = 0;
        bool valid = false;
    };

    std::unordered_map<std::uint32_t, PonderSlotState> ponder_slots;

    V71BeliefSampleResult sampled{};
    rung1_detail::PinnedBuf<std::uint32_t> h_bcur_pin;
    rung1_detail::PinnedBuf<mahcu::LaneRolloutMeta> h_lane_meta;
    rung1_detail::PinnedBuf<int> h_ready_r;
    rung1_detail::PinnedBuf<int> h_ready_sl;
    rung1_detail::PinnedBuf<std::uint16_t> h_roll_slot;
    rung1_detail::PinnedBuf<std::uint32_t> h_roll_off;
    rung1_detail::PinnedBuf<std::uint8_t> h_roll_lc;
    rung1_detail::PinnedBuf<std::int8_t> h_roll_desc;
    rung1_detail::PinnedBuf<float> h_roll_logits;
    rung1_detail::PinnedBuf<mahcu::i32> h_roll_actions;
    rung1_detail::PinnedBuf<float> h_priv_v4;

    struct RolloutPickCtx {
        int total_b = 0;
        int eff_k = 0;
        int hero = 0;
        int ply = 0;
        std::uint64_t turn_seed = 0ULL;
        float opp_temp = 0.0F;
        int sepot_groups = 0;
        float sepot_bias = 1.25F;
        int hero_sepot_plan = 0;
    };

    static mahcu::EngineConfig make_eng_cfg() noexcept {
        mahcu::EngineConfig ec{};
        ec.fused_riichi = true;
        return ec;
    }

    static V71OorasuOptions make_oorasu_opt(const V71Rung1SearchConfig& cfg) {
        V71OorasuOptions o{};
        o.enabled = true;
        o.tau_al = cfg.oorasu_tau;
        o.sashikomi_tau = cfg.oorasu_sashikomi_tau;
        o.ppo_lambda = cfg.ppo_lambda;
        o.grp_path = cfg.grp_path;
        return o;
    }

    [[nodiscard]] int effective_opp_groups(const V71Rung1SearchConfig& cfg) const noexcept {
        const int n_models = 1 + static_cast<int>(opp_models.size());
        const int base = (cfg.mixed_opp_seats && !opp_models.empty()) ? (n_models + 1) : n_models;
        return cfg.enable_sepot_styles ? std::max(4, base) : base;
    }

    [[nodiscard]] int effective_hero_plans(const V71Rung1SearchConfig& cfg) const noexcept {
        if (!cfg.enable_abd_hero_matrix) {
            return 1;
        }
        return hero_cont_ptrs.empty() ? 3 : (1 + static_cast<int>(hero_cont_ptrs.size()));
    }

    // Workspace lifecycle & root / world I/O (v71_rung1_search_ws.cpp)
    Impl(
        const mahcu::Tables& tables,
        const V71PolicyParams& actor_in,
        const V71PolicyParams* priv_in,
        const V71Rung1SearchConfig& cfg,
        cudaStream_t stream_in
    );
    void allocate_arena_views();
    void load_aux_models(const V71Rung1SearchConfig& cfg);
    V71OorasuDecisionMeta extract_root_oorasu_only(const mahcu::State& root, int hero);
    rung1_detail::RootEvalOut hydrate_precomputed_root(
        const mahcu::State& root,
        int hero,
        bool is_all_last,
        bool need_root_tok,
        const V71PrecomputedRoot& pre
    );
    rung1_detail::RootEvalOut eval_root_with_beliefs(
        const mahcu::State& root,
        int hero,
        bool is_all_last
    );
    void upload_and_inject_sampled_worlds(const mahcu::State& root, int hero, int eff_k);
    void sample_crn_grouped_worlds(
        const mahcu::State& root,
        int hero,
        const rung1_detail::RootEvalOut& re,
        std::uint64_t turn_seed,
        int cur_k,
        int n_groups
    );

    // Belief refinement: SIR & hybrid Independent-MH/RingSwap MCMC (v71_rung1_search_belief.cpp)
    mahcu::DealInTable34 sample_inject_and_dealin(
        const mahcu::State& root,
        int hero,
        const rung1_detail::RootEvalOut& re,
        std::uint64_t turn_seed,
        int cur_k,
        V71Rung1SearchStats& stats
    );
    std::uint32_t gather_roll_rows_sync(const std::vector<std::uint32_t>& rows);
    void build_obs_pre_states(
        const mahcu::State& root,
        const V71BeliefSampleResult& worlds_src,
        const rung1_detail::ObsOppInfo& info,
        std::size_t k_sz,
        const mahcu::RuleConfig& rules,
        std::vector<mahcu::State>& pre_states
    ) const;
    std::vector<double> eval_obs_loglik_batch(
        const mahcu::State& root,
        const V71BeliefSampleResult& worlds_src,
        int cur_k,
        const std::vector<rung1_detail::ObsOppInfo>& obs_opps
    );
    void refine_worlds_mcmc(
        const mahcu::State& root,
        int hero,
        const rung1_detail::RootEvalOut& re,
        std::uint64_t seed,
        int cur_k,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    );
    std::vector<float> compute_sir_riichi_weights(
        const mahcu::State& root,
        int hero,
        int cur_k,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    );

    // VRPO Q-head, magnet/priv leaf evaluation, and pondering (v71_rung1_search_vrpo.cpp)
    void load_vrpo_q_head(const std::string& path);
    void eval_vrpo_q_all_worlds(
        const rung1_detail::RootEvalOut& re,
        const std::array<float, 4>& qk_start,
        float ppo_lambda
    );
    std::vector<float> eval_magnet_root_logp(int lc);
    void stage_ready_priv_leaves(
        const std::vector<std::pair<int, int>>& ready_r_sl,
        std::vector<int>& priv_lanes
    );
    void eval_staged_priv_leaves(
        const std::vector<int>& priv_lanes,
        const std::array<float, 4>& qk_start,
        float ppo_lambda,
        float public_leaf_blend,
        std::vector<float>& lane_util
    );
    int score_settled_rollout_lanes(
        int total_b,
        int hero,
        int root_round,
        int root_honba,
        float ppo_lambda,
        std::vector<std::uint8_t>& lane_scored,
        std::vector<float>& lane_util
    ) const;
    void add_vrpo_shortlist_boost(
        const rung1_detail::RootEvalOut& re,
        float tau_search,
        std::vector<float>& shortlist_logits
    ) const;
    int select_vrpo_only_action(
        const mahcu::State& root,
        int hero,
        const rung1_detail::RootEvalOut& re,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    );
    bool try_load_pondered_worlds(
        std::uint32_t ponder_slot,
        const mahcu::State& root,
        int hero,
        std::uint64_t seed,
        V71Rung1SearchStats& stats
    );
    int run_ponder_step(
        std::uint32_t slot,
        const mahcu::State& pub_state,
        int mcmc_steps,
        std::uint64_t seed,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    );

    // Batched MahCu rollout simulation (v71_rung1_search_rollout.cpp)
    void pick_actions_for_bucket(
        const std::vector<int>& slots,
        const std::vector<int>& src_rs,
        const RolloutPickCtx& ctx
    );
    void forward_bucket_and_pick(
        const V71PolicyParams& model,
        const std::vector<std::uint32_t>& rows,
        const std::vector<int>& slots,
        const std::vector<int>& src_rs,
        bool already_gathered,
        std::uint32_t gathered_na,
        const RolloutPickCtx& ctx
    );
    void step_rollout_actor_rows(
        const std::vector<std::uint32_t>& actor_rows,
        const std::vector<int>& actor_slots,
        const std::vector<int>& actor_src_rs,
        bool actor_rows_gathered,
        std::uint32_t na_act,
        int total_b,
        int eff_k,
        int hero,
        int ply,
        std::uint64_t turn_seed,
        bool use_multi_opp,
        int hero_plan,
        const V71Rung1SearchConfig& cfg
    );
    std::vector<float> run_1orbit_priv_rollout(
        const mahcu::State& root,
        int hero,
        const rung1_detail::RootEvalOut& re,
        const std::vector<int>& top_cands,
        int cur_k,
        int live_wall,
        std::uint64_t turn_seed,
        int hero_turns_override,
        int max_plies_override,
        bool use_multi_opp,
        int hero_plan,
        const V71Rung1SearchConfig& cfg
    );

    // Stage-2 anytime search (v71_rung1_search_policy.cpp)
    int run_stage2_anytime(
        const mahcu::State& root,
        int hero,
        const rung1_detail::RootEvalOut& re,
        const std::vector<float>& magnet_logp,
        const std::vector<int>& top_cands,
        int live_wall,
        std::uint64_t base_seed,
        bool want_vrpo,
        bool r0_ponder_preloaded,
        std::chrono::steady_clock::time_point t_start,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    );

    // Stage-1 halving & top-level entry (v71_rung1_search.cpp)
    std::vector<int> run_stage1_halving(
        const mahcu::State& root,
        int hero,
        const rung1_detail::RootEvalOut& re,
        const std::vector<float>& magnet_logp,
        const std::vector<int>& s1_cands,
        int init_k,
        int live_wall,
        std::uint64_t turn_seed,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    );
    int select_with_root(
        const mahcu::State& root,
        int hero,
        bool is_all_last,
        const rung1_detail::RootEvalOut& re,
        std::uint64_t turn_seed,
        mahcu::DealInTable34* dealin_out,
        std::uint32_t ponder_slot,
        std::chrono::steady_clock::time_point t_start,
        const V71Rung1SearchConfig& cfg,
        V71Rung1SearchStats& stats
    );
};

}  // namespace hydra3::v71
