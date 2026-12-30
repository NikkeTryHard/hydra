#pragma once

namespace hydra3::tpu_host {

using namespace mahcu;

class MahCuTpuPool {
public:
    MahCuTpuPool(
        const std::string& tables_dir,
        int batch_per_cohort,
        int num_cohorts,
        int num_threads,
        u64 seed,
        int rank = 0,
        int tc_mult = 16,
        bool privq_factorization_a = false,
        int crn_group = 1,
        bool fork_per_seat_draw_queues = true,
        bool enable_aivat_vr2 = false,
        int wire_version = kWireVersionV72,
        bool packed_tok_pub = false
    );
    void reset_cohort(
        int cohort,
        bool encode_priv = true,
        bool skip_compact = false,
        bool encode_belief = true
    );
    void reset_eval_quads(
        int cohort,
        u64 eval_seed,
        u64 quad_offset,
        bool encode_priv = false,
        bool skip_compact = false,
        bool swap_seats = false,
        bool indep_dir_seeds = true
    );

    struct KyokuSpecArrays {
        const i32* round_idx = nullptr;  // [N] grand kyoku 0..11
        const i32* honba = nullptr;  // [N] >= 0
        const i32* riichi_sticks = nullptr;  // [N] kyotaku sticks >= 0
        const i32* scores_4 = nullptr;  // [N, 4] 100-pt MahCu units (or 1-pt if scores_in_pts)
        const i32* init_dealer = nullptr;  // [N] East-1 initial dealer seat 0..3
        const u64* seeds = nullptr;  // [N] per-lane fresh wall RNG seeds
        bool scores_in_pts = false;
    };

    void reset_cohort_from_kyoku_specs(
        int cohort,
        const KyokuSpecArrays& specs,
        bool encode_priv = false,
        bool skip_compact = true
    );
    void reset_lanes_from_kyoku_specs(
        int cohort,
        const i32* lane_ids,
        int n_specs,
        const KyokuSpecArrays& specs,
        bool encode_priv = false,
        bool skip_compact = true
    );
    int step_and_encode(
        int cohort,
        const i32* actions_ext,
        bool encode_priv = true,
        bool auto_reset = true,
        bool skip_compact = false,
        bool stop_at_kyoku = false,
        bool compute_aivat = true,
        bool encode_belief = true,
        bool ch_local_input = false,
        const u8* hero_seat_mask = nullptr,
        StepStatsOut* out_stats = nullptr
    );
    StepPackFlatResult step_encode_and_pack_flat_u32(
        int cohort,
        const i32* actions_ext,
        const u8* seat_is_minor,
        bool per_seat_mask,
        int b_maj,
        int b_min,
        const StepEncodeOpts& step_opts = {},
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr,
        const u8* replacement_seat_is_minor = nullptr,
        const u8* hero_seat_mask = nullptr,
        StepStatsOut* out_stats = nullptr
    );
    StepPackFlatSplitResult step_encode_and_pack_flat_split(
        int cohort,
        const i32* actions_ext,
        const u8* seat_is_minor,
        bool per_seat_mask,
        int b_maj,
        int b_min,
        const StepEncodeOpts& step_opts = {},
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr,
        const u8* replacement_seat_is_minor = nullptr,
        const u8* hero_seat_mask = nullptr,
        StepStatsOut* out_stats = nullptr
    );
    StepPackFlat4Result step_encode_and_pack_flat_3opp_u32(
        int cohort,
        const StepPack3OppArgs& args
    );
    StepPackFlat4SplitResult step_encode_and_pack_flat_3opp_split(
        int cohort,
        const StepPack3OppArgs& args
    );

private:
    struct StepLaneCtx {
        int cohort = 0;
        const i32* actions_ext = nullptr;
        const u8* hero_seat_mask = nullptr;
        StepEncodeOpts opts{};
        bool do_aivat20 = false;
        bool do_aivat28 = false;
        bool do_aivat = false;
        bool do_draw37 = false;
    };

    bool step_one_lane_terminal(const StepLaneCtx& ctx, int g, int& chunk_tc);
    void step_one_lane_impl(
        const StepLaneCtx& ctx,
        int g,
        u32 (&loc_stats)[kStepStatsExtCount],
        int& chunk_tc
    );
    int step_and_encode_impl(
        int cohort,
        const i32* actions_ext,
        const StepEncodeOpts& opts,
        const RawKStageSpec& stage,
        FlatPartBuffer* direct_maj_fb,
        const u8* hero_seat_mask = nullptr,
        StepStatsOut* out_stats = nullptr
    );
    int step_and_encode_two_phase_flat_part_impl(
        int cohort,
        const i32* actions_ext,
        const u8* seat_is_minor,
        const u8* replacement_seat_is_minor,
        bool per_seat_mask,
        FlatPartBuffer& fb,
        const StepEncodeOpts& opts,
        const RawKStageSpec& stage,
        i32* comb_out,
        const u8* hero_seat_mask,
        StepStatsOut* out_stats
    );
    int step_and_encode_two_phase_flat_part4_impl(
        int cohort,
        FlatPart4Buffer& fb,
        const StepPack3OppArgs& args,
        std::array<i32, 3>& out_b_slots,
        int& out_n_strag
    );

public:
    void encode_priv_only(int cohort, bool encode_belief = true);
    void clone_crn_pairs(
        int src_cohort,
        int dst_cohort,
        const i32* src_indices,
        int num_pairs,
        u64 pair_seed_base,
        bool skip_compact = false,
        int per_seat_draw_queues = -1,
        bool resample_unseen_wall = false
    );
    void clear_fork_snaps() noexcept;
    int fork_snap_count() const noexcept;
    void save_fork_snaps(
        int src_cohort,
        const i32* src_indices,
        int dst_offset,
        int count,
        int tick_meta = -1
    );
    std::vector<i32> get_fork_snap_live_walls(int count = -1) const;
    const std::vector<i32>& fork_snap_live_walls() const noexcept;
    const std::vector<i32>& fork_snap_meta() const noexcept;
    void materialize_crn_forks(
        int dst_cohort,
        int num_pairs,
        u64 pair_seed_base,
        bool encode_priv = true,
        int src_pair_offset = 0,
        bool skip_compact = false,
        int per_seat_draw_queues = -1,
        bool encode_belief = true,
        bool resample_unseen_wall = false
    );
    void materialize_crn_forks_indexed(
        int dst_cohort,
        const i32* snap_indices,
        int num_roots,
        int k_branches,
        u64 pair_seed_base,
        bool encode_priv = true,
        bool skip_compact = false,
        int per_seat_draw_queues = -1,
        bool encode_belief = true,
        bool resample_unseen_wall = false
    );
    void materialize_imag_deals_into(
        int cohort,
        int imag_deal_m,
        u64 seed,
        ImagDealBatch& out,
        bool include_real = false,
        bool only_kyoku_done = true,
        bool store_states = false,
        int antithetic_override = -1
    );
    std::unique_ptr<ImagDealBatch> materialize_imag_deals(
        int cohort,
        int imag_deal_m,
        u64 seed,
        bool include_real = false,
        bool only_kyoku_done = true,
        bool store_states = false,
        int antithetic_override = -1
    );
    void clear_imag_deals() noexcept;
    int imag_deal_snap_count() const noexcept;
    int capture_imag_deals(int cohort, int tick_meta = -1);
    ImagDealBatch& materialize_captured_imag_deals(
        int imag_deal_m,
        u64 seed,
        bool include_real = true,
        bool store_states = false,
        int antithetic_override = -1
    );
    bool pack_partitioned_step(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min,
        bool include_tok96 = true
    );
    FlatPartBuffer& pack_rollout_step_flat_u32(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min
    );
    FlatPart4Buffer& pack_rollout_step_flat_3opp_u32(
        int cohort,
        const u8* bucket_id_u8,
        int b_h,
        int b_o0,
        int b_o1,
        int b_o2
    );
    FlatPartBuffer& pack_and_stage_flat_u32(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min,
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr
    );
    FlatPartSplitView pack_and_stage_flat_split(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min,
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr
    );
    FlatPart4Buffer& pack_and_stage_flat_3opp_u32(
        int cohort,
        const u8* bucket_id_u8,
        int b_h,
        int b_o0,
        int b_o1,
        int b_o2,
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr
    );
    FlatPart4SplitView pack_and_stage_flat_3opp_split(
        int cohort,
        const u8* bucket_id_u8,
        int b_h,
        int b_o0,
        int b_o1,
        int b_o2,
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr
    );
    FlatPartBuffer& pack_eval_step_flat_u32(
        int cohort,
        const u8* use_minor,
        const u8* done_mask,
        int b_maj,
        int b_min
    );
    FlatPartBuffer& pack_slice_actor_flat_u32(int cohort, int b_len);
    std::vector<i32> select_tv_capture(
        int cohort,
        float c_tv,
        float p_calib,
        int crn_group,
        int total_lanes,
        u64 step_seed,
        const u8* hero_mask = nullptr,
        bool uniform_train = false
    ) const;
    int select_tv_capture_into(
        int cohort,
        const TvCaptureParams& params,
        const TvCaptureOutBufs& out
    ) const;
    static int tv_heldout_mode(int crn_group, int total_lanes) noexcept;
    static bool tv_lane_selected(
        const CohortBuffers& bf,
        int g,
        int base,
        int ho_mode,
        float c_tv,
        float p_calib,
        u64 step_seed,
        const u8* hero_mask,
        bool uniform_train,
        float* out_weight
    ) noexcept;
    int select_tv_uniform_into(
        int cohort,
        TvCaptureParams params,
        const TvCaptureOutBufs& out
    ) const;
    void init_raw_k_staging(int k_steps, int num_slots = 4);
    void stage_raw_tick(
        int cohort,
        int buf_slot,
        int tick_in_k,
        int k_steps = 0,
        bool skip_belief_targets = false
    );
    RawKFlatBuffer& raw_k_buffer(int buf_slot);
    CohortBuffers& buffers(int cohort);
    const CohortBuffers& buffers(int cohort) const;
    const State& state(int cohort, int g) const;
    const Tables& tables() const noexcept;
    const RuleConfig& rules() const noexcept;
    const V72EncodeMeta& meta() const noexcept;
    int batch_per_cohort() const noexcept;
    int num_cohorts() const noexcept;
    int num_threads() const noexcept;
    void set_rollout_spin_us(int us) noexcept;
    [[nodiscard]] int rollout_spin_us() const noexcept;
    bool privq_factorization_a() const noexcept;
    int crn_group() const noexcept;
    bool fork_per_seat_draw_queues() const noexcept;
    bool enable_aivat_vr2() const noexcept;
    void set_imag_deal_anti(bool on) noexcept;
    bool imag_deal_anti() const noexcept;
    void set_aivat_v28(bool on, const std::string& vgrp_path = "");
    void set_aivat_u4(const float u4_4[4]);
    void set_aivat_u4_per_seat(const float u4_4x4[4][4]);
    bool aivat_v28() const noexcept;
    bool aivat_use_vgrp() const noexcept;
    void set_emit_draw_cv37(bool on);
    bool emit_draw_cv37() const noexcept;
    int wire_version() const noexcept;
    int max_events() const noexcept;
    bool packed_tok_pub() const noexcept;

private:
    static void zero_draw_cv37_lane(CohortBuffers& bf, int g) noexcept;
    static void zero_aivat_lane_outputs(CohortBuffers& bf, int g) noexcept;
    void reset_aivat_lane(int cohort, int g) noexcept;
    void encode_imag_row(
        const State& s,
        ImagDealBatch& out,
        int row,
        i32 cohort_id,
        i32 tick_id,
        i32 game_id,
        i32 seat_id,
        i32 draw_idx_val
    ) const noexcept;
    void reset_lane_crn(
        int cohort,
        int g,
        State& s,
        u64& sd_g,
        u32& dl_g,
        u64& gg_g
    ) const noexcept;
    static void validate_kyoku_specs(const KyokuSpecArrays& specs);
    void reset_single_lane_from_kyoku_spec(
        int cohort,
        int g,
        int spec_idx,
        const KyokuSpecArrays& specs,
        bool encode_priv
    ) noexcept;
    [[nodiscard]] int mem_copy_chunk(int total_work) const noexcept;
    static FlatPartSplitView make_flat_part_split_view(FlatPartBuffer* fb) noexcept;
    static FlatPart4SplitView make_flat_part4_split_view(FlatPart4Buffer* fb) noexcept;
    RawKFlatBuffer* prepare_raw_k_slot(const RawKStageSpec& stage);
    static void stage_single_game_into_raw_k(
        const CohortBuffers& bf,
        u32* base,
        const FlatRawKLayout& RL,
        std::size_t dst_g,
        std::size_t gu,
        bool skip_belief_targets
    ) noexcept;
    static void pack_single_game_into_flat_maj(
        const CohortBuffers& bf,
        FlatPartBuffer& fb,
        std::size_t ju,
        std::size_t gu
    ) noexcept;
    void finalize_direct_maj_flat_part(FlatPartBuffer& fb) noexcept;
    void stage_raw_tick_into(
        const CohortBuffers& bf,
        RawKFlatBuffer& rk,
        std::size_t tick_base_g,
        bool skip_belief_targets
    );
    static void pack_flat_part_slot_range_no_stage(
        const CohortBuffers& bf,
        FlatPartBuffer& fb,
        int n_maj,
        int n_min,
        int work_maj,
        int lo,
        int hi
    ) noexcept;
    template <bool HasStage>
    void pack_flat_part_payload_impl(
        const CohortBuffers& bf,
        FlatPartBuffer& fb,
        int n_maj,
        int n_min,
        RawKFlatBuffer* rk,
        std::size_t tick_base_g,
        bool skip_belief_targets
    );
    void pack_flat_part_payload(const CohortBuffers& bf, FlatPartBuffer& fb, int n_maj, int n_min);
    static void pack_flat_part4_slot_range_no_stage(
        const CohortBuffers& bf,
        FlatPart4Buffer& fb,
        const int n[4],
        const int off[4],
        int lo,
        int hi
    ) noexcept;
    template <bool HasStage>
    void pack_flat_part4_payload_impl(
        const CohortBuffers& bf,
        FlatPart4Buffer& fb,
        const int n[4],
        const i32* skip_gids,
        int n_skip,
        RawKFlatBuffer* rk,
        std::size_t tick_base_g,
        bool skip_belief_targets
    );
    void pack_flat_part4_payload(const CohortBuffers& bf, FlatPart4Buffer& fb, const int n[4]);
    static int validate_positive(const char* name, int val);
    void check_cohort(int c) const;
    static void scrub_pre_deal_kyoku_state(State& s) noexcept;
    static void zero_priv_lane_outputs(CohortBuffers& bf, int g) noexcept;
    void encode_pre_deal_kyoku_frozen(int cohort, int g) noexcept;
    void encode_game_into_scratch(
        int cohort,
        int g,
        bool encode_priv,
        ShantenOutV71* sh_out = nullptr,
        u64* genbutsu_out3 = nullptr,
        bool encode_belief = true
    ) noexcept;
    static void copy_encoded_lane(
        CohortBuffers& bf,
        int src_g,
        int dst_g,
        bool encode_priv,
        bool encode_belief = true
    ) noexcept;
    void compact_descriptors(int cohort) noexcept;
    TableSet table_set_;
    Tables tables_;
    RuleConfig rules_;
    EngineConfig ecfg_;
    V72EncodeMeta meta_;
    int batch_ = 0;
    int num_cohorts_ = 2;
    int tc_mult_ = 16;
    u64 base_seed_ = 1ULL;
    int rank_ = 0;
    int crn_group_ = 1;
    bool fork_per_seat_draw_queues_ = true;
    bool enable_aivat_vr2_ = false;
    bool imag_deal_anti_ = false;
    bool aivat_v28_ = false;
    bool aivat_use_vgrp_ = false;
    bool emit_draw_cv37_ = false;
    int wire_version_ = kWireVersionV72;
    int max_events_ = kMaxEventsV72;
    bool packed_tok_pub_ = false;
    WorkPool pool_;
    hydra3::vgrp::H3Grp2Mlp vgrp_mlp_;
    vr2_detail::AivatV28Config aivat_v28_cfg_{};
    std::vector<std::vector<State>> states_;
    std::vector<std::vector<u64>> seeds_;
    std::vector<std::vector<u32>> deals_;
    std::vector<std::vector<u64>> game_gen_;
    std::vector<CohortBuffers> bufs_;
    std::vector<std::vector<AivatLaneState>> aivat_states_;  // [C][B * 4] when vr2 or v28 enabled
    std::vector<std::vector<float>> aivat_kyoku_accum_;  // [C][B * 4 * 20] when enable_aivat_vr2_
    std::vector<std::vector<vr2_detail::AivatScoreUtilCache>> aivat_util_cache_;
    std::vector<State> fork_snaps_;
    std::vector<u32> fork_snap_deals_;
    std::vector<i32> fork_snap_live_walls_;
    std::vector<i32> fork_snap_meta_;  // [N * 4]: (src_cohort, game_idx, tick_meta, live_wall)
    std::vector<State> imag_snaps_;
    std::vector<i32> imag_snap_meta_;  // [N * 4]: (src_cohort, game_idx, tick_meta, dealer)
    ImagDealBatch captured_imag_buf_;
    int raw_k_default_k_ = 4;
    std::vector<std::unique_ptr<RawKFlatBuffer>> raw_k_bufs_;
};

}  // namespace hydra3::tpu_host

#include "pool_hot_inline.hpp"
