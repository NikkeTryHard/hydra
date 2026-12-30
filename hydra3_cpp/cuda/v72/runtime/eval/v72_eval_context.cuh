#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "v72_eval_buffers.cuh"
#include "v72_eval_detail.cuh"
#include "v72_eval_models.cuh"

namespace hydra3::v72 {

inline constexpr int kMaxEvalTicks = 4096;

struct SearchStatsAccum {
    std::uint64_t calls = 0ULL;
    std::uint64_t overrides = 0ULL;
    std::uint64_t voi_skips = 0ULL;
    std::uint64_t oorasu_calls = 0ULL;
    std::uint64_t stratified_calls = 0ULL;
    std::uint64_t cont_counts[3] = {0ULL, 0ULL, 0ULL};
    double ms_sum = 0.0;
    double ms_max = 0.0;
    double confirm_eb_sum = 0.0;
    double sparta_z_sum = 0.0;
    std::vector<double> ms_samples;

    void record(const V72SearchR34Result& sr, std::int32_t prior_act, double s_ms);
    void apply_to(V72EvalSummary& sum);
};

struct QuadSeatAccum {
    std::uint8_t rank[4] = {0U, 0U, 0U, 0U};
    std::int32_t score[4] = {25000, 25000, 25000, 25000};
    float cv[4][mahcu::kAivatChannels] = {};
    std::uint8_t seen_mask = 0U;
};

struct EvalContinuousState {
    bool bidir_unified = false;
    bool single_swap = false;
    int total_quads = 0;
    int total_games = 0;
    std::vector<QuadSeatAccum> qseats[2];
    std::vector<int> lane_quad;
    std::vector<int> lane_dir;
    int next_idx_for_seat[4] = {0, 0, 0, 0};
    int games_finished = 0;
    int base_refill_thresh = 0;
};

struct EvalRunContext {
    const V72EvalConfig& cfg;

    V72GpuTarget gpu_tgt{};
    bool is_hopper = false;
    int eff_batch_games = 0;
    bool need_v71 = false;
    bool need_v72 = false;
    bool cand_is_hydra = false;
    bool opp_is_hydra = false;
    float inv_t_c = 0.0F;
    float inv_t_o = 0.0F;
    int dir_games = 0;
    int dir_quads = 0;
    bool use_unified_bidir = false;
    int total_quads_pool = 0;
    int wave_quads = 0;
    int B = 0;
    bool agari_0ply_possible = false;
    bool fused_v72_mirror = false;
    bool opp_is_hydra_exec = false;
    mahcu::TableSet tables_owner{};
    mahcu::EngineConfig ecfg{};
    std::unique_ptr<mahcu::CudaBatch> batch;
    int compact_b_cap = 0;
    int cap_cands = 0;
    EvalSlotModel cand_m;
    EvalSlotModel opp_m;
    bool need_events = false;
    bool cand_is_v73 = false;
    bool opp_is_v73 = false;
    bool need_v73_wire = false;
    int eval_max_events = kV72MaxEvents;
    EvalBuffers buf;
    EvalStreams es;
    cudaStream_t stream = nullptr;
    cudaStream_t stream_opp = nullptr;
    cudaEvent_t ev_infer_start = nullptr;
    cudaEvent_t ev_opp_done = nullptr;
    std::unique_ptr<V72ModelParams> s_privq;
    std::unique_ptr<BNetV72Params> s_bnet;
    std::unique_ptr<V72ModelParams> s_fast;
    std::unique_ptr<V72SearchR34Engine> s_eng;
    std::vector<mahcu::LaneRolloutMeta> h_meta;
    std::vector<std::uint8_t> h_lc;
    std::vector<std::uint8_t> h_latched;
    std::vector<std::int32_t> h_merged_act;
    std::vector<mahcu::State> h_states;
    V72SearchR34Config resolved_scfg{};
    std::vector<U64> h_seeds;
    std::vector<U64> h_rng_keys;
    std::vector<std::uint8_t> h_lane_swap;
    std::vector<std::uint8_t> h_ranks;
    std::vector<std::int32_t> h_scores;
    std::vector<mahcu::AivatLaneState> h_aivat;
    U64 rng_tick = 0ULL;
    SearchStatsAccum search_acc;
    unsigned int blk_b = 0U;
    unsigned int cmp_blks = 0U;
    bool active_agari_0ply = false;

    explicit EvalRunContext(const V72EvalConfig& c);

    void compact_side_desc(bool is_cand, std::uint8_t* lc_full_opt);
    void run_infer_both(const EvalInferSide& cs, const EvalInferSide& os);
    void run_continuous(
        bool bidir_unified,
        bool single_swap,
        std::vector<QuadEvalRecord>& out_1v3,
        std::vector<QuadEvalRecord>& out_3v1
    );
    void decode_queue_idx(
        const EvalContinuousState& st,
        int k,
        int& d_out,
        int& q_out
    ) const noexcept;
    int harvest_and_stage_refill(EvalContinuousState& st, U32 pend_cnt);
    void enqueue_staged_refill(
        const EvalContinuousState& st,
        int n_refill,
        mahcu::fast::DeviceBatch& fast_fb,
        mahcu::Tables& fast_tbl
    );
    void emit_dir(const EvalContinuousState& st, int d, std::vector<QuadEvalRecord>& dst);
    std::vector<QuadEvalRecord> run_wave_direction(bool swap_seats);
    void run_eval_pass(
        bool enable_agari_pass,
        std::vector<QuadEvalRecord>& q_1v3,
        std::vector<QuadEvalRecord>& q_3v1,
        unsigned long long combat_out[2 * kEvalCombatSlots]
    );
    void apply_search_overrides(int quads_done, bool swap_seats);
    bool search_lane_is_cand(int g, bool swap_seats) const noexcept;
};

double eval_rates_to_pl120(const std::array<double, 4>& p) noexcept;

}  // namespace hydra3::v72
