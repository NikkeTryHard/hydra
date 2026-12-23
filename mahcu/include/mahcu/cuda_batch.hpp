// Host-facing CUDA batch API. The implementation lives in batch.cu; this
// header deliberately exposes no CUDA types so benchmarks and bindings can
// include it without nvcc.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "mahcu/aivat.hpp"
#include "mahcu/common.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

namespace mahcu {

// Device-resident views for fused compacted-int8 packet appending directly into
// a GPU rollout archive (zero host copies, zero illegal-row padding).
struct CompactArchiveViews {
    std::uint16_t* tokens = nullptr;  // [cap_dec, 39, 48] bf16 bit patterns
    std::int8_t* desc_i8 = nullptr;  // [cap_act, 16] ascending-id legal descriptors
    std::uint32_t* offsets = nullptr;  // [cap_dec] start row in desc_i8
    std::uint8_t* legal_count = nullptr;  // [cap_dec] legal count 1..87
    std::uint16_t* slot = nullptr;  // [cap_dec] game lane index
    std::uint8_t* seat = nullptr;  // [cap_dec] acting player 0..3
    std::uint8_t* round_id = nullptr;  // [cap_dec] round ordinal (Phase-5 GAE hook)
    std::uint8_t* step_flags =
        nullptr;  // [cap_dec] bit0=round_start, bit1=riichi_declared, bit2=opp_riichi
    std::uint8_t* max_readout = nullptr;  // [cap_dec] unique tokens touched by legal candidates
    std::int32_t* turn_dec_map = nullptr;  // [games] optional: dec_idx for this turn or -1 if done
    std::uint32_t* d_dec_cursor = nullptr;  // [1] atomic total decision cursor
    std::uint32_t* d_act_cursor = nullptr;  // [1] atomic total legal-row cursor
    std::uint32_t* d_turn_active =
        nullptr;  // [1] active lanes emitted on this turn (zeroed inside)
    std::uint32_t cap_dec = 0U;
    std::uint32_t cap_act = 0U;
};

// Device-resident dense v7.1 [39, 64] BF16 token + [125, 16] i8 descriptor outputs.
struct PacketV71DenseViews {
    std::uint16_t* tokens_bf16 = nullptr;  // [games, 39, 64]
    std::int8_t* desc_i8 = nullptr;  // [games, 125, 16]
    const std::uint8_t* public_view_mask = nullptr;  // optional [games]
};

// Device-resident lossless v7.2 [39, 96] public + [72] PublicEventV72 + optional [39, 104] priv
// + [4, 37] B1_CD1 exact hidden-tile ownership targets (zero-copy extension over v7.1 dense).
struct PacketV72DenseViews {
    std::uint16_t* tok_v71_bf16 = nullptr;  // [games, 39, 64] (output & teacher input)
    std::int8_t* desc_i8 = nullptr;  // [games, 125, 16]
    std::uint16_t* tok_v72_pub_bf16 = nullptr;  // [games, 39, 96]
    std::uint32_t* events_u32 = nullptr;  // optional [games, 72]
    std::int32_t* event_lens = nullptr;  // optional [games]
    std::uint16_t* tok_v72_priv_bf16 = nullptr;  // optional [games, 39, 104]
    float* b1_cd1_4x37 = nullptr;  // optional [games, 4, 37]
    float* b1_row_sums_4 = nullptr;  // optional [games, 4]
    float* b1_col_sums_37 = nullptr;  // optional [games, 37]
    std::uint64_t* b2_wait_u64 = nullptr;  // optional [games, 3] structural tenpai waits
    std::uint64_t* b2_danger_u64 = nullptr;  // optional [games, 3] legal !furiten Ron danger
    // Optional Hydra3 v7.3 (wire_version=7) extensions (all default nullptr/72/false -> v7.2 exact):
    std::uint16_t* tok_ext_bf16 = nullptr;  // optional [games, 39, 16]
    std::uint16_t* cand_feat_bf16 = nullptr;  // optional [games, 125, 16]
    float* reading_opp_f32 = nullptr;  // optional [games, 3, 8]
    float* reading_tile_f32 = nullptr;  // optional [games, 34, 3]
    int max_events = 72;  // 72 (v7.2) or 96 (v7.3)
    bool enable_s3_equiv = false;  // Option S3-C in-place tok_pub sanitization
    // Optional early-compaction + async [total_cands, max_evlen] D2H hook (all default nullptr/0U).
    // When compact_desc_i8, compact_offsets, compact_lc, d_tc2_out are non-null and
    // compact_cap_cands > 0: compacts desc_i8 -> compact_desc_i8 right after v7.1 core,
    // computes exact max_evlen (when events_u32 & event_lens are non-null), queues async D2H
    // into h_tc2_pinned + records tc2_ready_event BEFORE v7.2 public/dama + v7.3 + v7.2 priv + B2,
    // and routes v73_cand_feat directly into compact mode (zero dense->compact cand_feat copy).
    std::int8_t* compact_desc_i8 = nullptr;
    std::uint32_t* compact_offsets = nullptr;
    std::uint8_t* compact_lc = nullptr;
    std::uint32_t* d_tc2_out = nullptr;
    std::uint32_t* h_tc2_pinned = nullptr;
    void* tc2_ready_event = nullptr;
    std::uint32_t compact_cap_cands = 0U;
};

// Device-resident v7.1 order-invariant 160-float privileged features + B1/B2 targets.
struct PrivBeliefV71Views {
    float* priv_f32 = nullptr;  // optional [games, 160]
    std::uint8_t* b1_owner_u8 = nullptr;  // optional [games, 34]
    std::uint8_t* b2a_tenpai_u8 = nullptr;  // optional [games, 3]
    std::uint64_t* b2b_waits_u64 = nullptr;  // optional [games, 3]
};

// Optional device-resident v8 side-band buffers streamed directly into
// packet_warp_kernel during Phase 2 (+0 B to KeptState <= 192 B SMEM).
struct MahcuV8Sideband {
    const float* seat_ext_g_4x27 = nullptr;  // [games, 4, 27] Seat rows 34..37 cols 21..47
    const float* rule_vec_g_12 = nullptr;  // [games, 12] (or [12] when rule_vec_broadcast)
    const float* phase_vec_g_8 = nullptr;  // [games, 8] Match cols 28..35
    const float* rule_ext_g_5 = nullptr;  // [games, 5] (or [5] when rule_vec_broadcast)
    const std::uint8_t* public_view_mask_g = nullptr;  // [games] non-zero -> B2_pub sanitization
    bool rule_vec_broadcast = false;  // share [12]/[5] rule vec across all games
};

// Read-only Phase-5C All-Last (Oorasu) decision metadata extracted from MahCu fast state.
struct MahcuOorasuMeta {
    std::uint8_t valid = 0U;
    std::uint8_t is_all_last = 0U;
    std::uint8_t seat = 0U;
    std::uint8_t dealer = 3U;
    std::uint8_t round_num = 0U;
    std::uint8_t kyotaku = 0U;
    std::uint8_t honba = 0U;
    std::uint8_t live_wall = 0U;
    std::uint8_t riichi_accepted = 0U;
    std::uint8_t can_ron = 0U;
    std::uint8_t can_tsumo = 0U;
    std::uint8_t ron_target_seat = 255U;
    std::uint8_t init_wind4[4] = {0U, 1U, 2U, 3U};
    std::int32_t scores4[4] = {25000, 25000, 25000, 25000};
    std::int32_t ron_pts = 0;
    std::int32_t ron_pts_ura1 = 0;
    std::int32_t tsumo_basic_pts = 0;
    std::int32_t tsumo_basic_ura1 = 0;
    std::uint8_t win_han = 0U;
    std::uint8_t win_fu = 0U;
    std::uint8_t win_yakuman = 0U;
    std::uint8_t pad0 = 0U;
};

// Optional VR-3 DrawCV-37 device output views (default all nullptr -> 0 overhead!).
// Captures exact physical unseen 37-tile counts U_k[0..36] = (unseen_at_k) U {obs_tile}
// matching hydra3_tpu/cpp/test_mahcu_tpu_host.cpp Test #30 (0-diff vs physical deck[]).
struct DrawCv37BatchOut {
    std::uint8_t* u37_u8 = nullptr;  // [B, 37] exact physical unseen counts U_k[0..36]
    std::int8_t* obs_tile_i8 = nullptr;  // [B] 0..36 when is_new_draw == 1, else -1
    std::uint8_t* is_new_draw_u8 = nullptr;  // [B] 1 iff active mid-kyoku real draw on this tick
    std::uint8_t* draw_seat_u8 = nullptr;  // [B] 0..3 absolute seat that drew obs_tile_i8
    std::uint8_t* is_rinshan_u8 = nullptr;  // optional [B] 1 iff draw was dead-wall rinshan
    const std::uint8_t* kyoku_done_b_opt = nullptr;  // optional [B] non-zero suppresses emission
    const std::uint8_t* term_done_b_opt = nullptr;  // optional [B] non-zero suppresses emission
    std::uint32_t* last_draw_key_b_io = nullptr;  // optional [B] per-lane dedup key (updated)
    bool emit_draw_cv37 = false;  // default-OFF opt-in switch

    [[nodiscard]] bool enabled() const noexcept {
        return emit_draw_cv37 &&
            (u37_u8 != nullptr || obs_tile_i8 != nullptr || is_new_draw_u8 != nullptr ||
             draw_seat_u8 != nullptr || is_rinshan_u8 != nullptr);
    }
};

// Raw device pointers exposed for zero-copy integration with the CUDA policy and
// trainer.
struct DeviceViews {
    int games = 0;
    i32* ext_actions = nullptr;
    std::uint16_t* token_bits = nullptr;
    std::int32_t* descriptors = nullptr;
    u64* lane_seeds = nullptr;
    u32* unfinished = nullptr;
    void* stream = nullptr;
};

class CudaBatch {
public:
    CudaBatch(
        const Tables& tables,
        EngineConfig config,
        int games,
        u64 base_seed,
        bool warp_layout = false
    );
    ~CudaBatch();
    CudaBatch(const CudaBatch&) = delete;
    CudaBatch& operator=(const CudaBatch&) = delete;
    CudaBatch(CudaBatch&&) noexcept;
    CudaBatch& operator=(CudaBatch&&) noexcept;

    [[nodiscard]] int games() const;

    // Deal the first wall of every game and put each lane in a decision state.
    void reset();

    // Run `decisions` actions per lane with the built-in self-play policy.
    void self_play(int decisions);

    // Lockstep step with host-supplied actions and generated round walls.
    // Terminated lanes are restarted before their next action.
    void step(const i32* actions);

    // Parity entry points: the caller supplies every wall exactly as in the
    // CPU reference, so state transitions can be compared field by field.
    void reset_with_ids(const u8* physical_ids, const int* dealers);
    void step_with_ids(const i32* actions, const u8* next_physical_ids);

    // Copy the current observations of all lanes to host memory.
    void observe(Observation* out);

    // Encode the actor token wire (bf16 bit patterns) and action descriptors
    // for every lane on the device. download_packet copies both to host.
    void encode_packet();
    void encode_packet_v8(const MahcuV8Sideband& sideband);
    void download_packet(std::uint16_t* tokens, std::int32_t* descriptors) const;

    // Small metadata reads used by the policy loop.
    void download_legal_masks(u8* out);
    void download_current_players(i8* out);
    void download_terminated(u8* out);

    // Full state download, for parity and debugging.
    void download_states(State* out);
    void download_states_on_stream(State* out, void* cuda_stream = nullptr);

    // Timing helper: reset, warm up, then time `decisions` self-play actions
    // per lane. Returns seconds and the decision count actually executed.
    double time_self_play(
        int decisions,
        int warmup,
        int observe_each,
        int packet_each,
        u64* decision_count
    );

    // Phase-cooperative look-ahead: parallelise the yaku, wait masks and
    // claim rows across lanes. Refreshes the cached look-ahead fields of every
    // lane; the default self-play step still computes them inline.
    void lookahead();
    double time_lookahead(int repeats, u64* decision_count);

    // Zero-copy, stream-ordered device APIs for pure-CUDA RL rollout and paired eval.
    // All `*_async` methods accept an optional `cudaStream_t` cast to `void*`
    // (nullptr uses CudaBatch's primary stream) and never synchronize the host.
    DeviceViews device_views();
    void reset_with_seeds_async(const u64* d_lane_seeds, void* cuda_stream = nullptr);
    void reset_with_host_seeds(const u64* h_lane_seeds);
    void reset_with_epoch_async(u64 epoch_seed, void* cuda_stream = nullptr);
    void reset_done_lanes_async(u64 epoch_seed, void* cuda_stream = nullptr);
    void step_cohort_async(
        const i32* d_actions,
        void* cuda_stream = nullptr,
        bool fused_riichi = false
    );
    void encode_packet_compact_async(
        const CompactArchiveViews& archive,
        void* cuda_stream = nullptr
    );
    void encode_packet_compact_v8_async(
        const CompactArchiveViews& archive,
        const MahcuV8Sideband& sideband,
        void* cuda_stream = nullptr
    );
    // v7.1 2-kernel zero-spill [39, 64] BF16 + fused-Riichi [K, 16] i8 encoders.
    void encode_packet_v71_async(
        const CompactArchiveViews& archive,
        void* cuda_stream = nullptr,
        const std::uint8_t* d_public_view_mask = nullptr
    );
    void encode_packet_v71_dense_async(
        const PacketV71DenseViews& views,
        void* cuda_stream = nullptr
    );
    void encode_packet_v72_dense_async(
        const PacketV72DenseViews& views,
        void* cuda_stream = nullptr,
        int active_games_opt = -1
    );
    void extract_v71_priv_and_belief_async(
        const PrivBeliefV71Views& views,
        void* cuda_stream = nullptr
    );
    void extract_outcomes_async(i32* d_scores4, u8* d_ranks4, void* cuda_stream = nullptr);
    void extract_v71_oorasu_meta_async(
        const std::uint32_t* d_rows,
        const std::uint16_t* d_slot,
        const std::uint8_t* d_seat,
        int n_rows,
        MahcuOorasuMeta* d_out,
        std::uint32_t* d_any_active,
        void* cuda_stream = nullptr
    );
    // Zero-sync GPU search primitives (Phase 2B / Rung-1 Hydra-Search).
    void upload_state_broadcast_async(
        const State& host_state,
        int num_lanes,
        void* cuda_stream = nullptr
    );
    void upload_states_async(const State* host_states, int num_lanes, void* cuda_stream = nullptr);
    void tile_worlds_from_async(
        const CudaBatch& src,
        int src_k,
        int m_actions,
        void* cuda_stream = nullptr
    );
    void tile_worlds_slice_from_async(
        const CudaBatch& src,
        int src_offset,
        int src_k,
        int m_actions,
        void* cuda_stream = nullptr,
        const std::uint64_t* d_world_seeds = nullptr
    );
    // Copy `count` arbitrary source lanes (`d_src_lanes[0..count-1]`) into paired destination
    // slots `dst_offset + i` (branch A) and `dst_offset + dst_stride + i` (branch B).
    // When `pair_seed_base != 0`, assigns both branches of pair `pair_id = dst_offset + i` the
    // exact same fresh continuation seed `lane_seed(pair_seed_base, pair_id)` so paired rollouts
    // keep shared walls across subsequent kyoku transitions.
    void copy_indexed_pairs_from_async(
        const CudaBatch& src,
        const int* d_src_lanes,
        int count,
        int dst_offset,
        int dst_stride,
        void* cuda_stream = nullptr,
        u64 pair_seed_base = 0ULL
    );
    void inject_belief_worlds_async(
        const BeliefWorldInjectViews& views,
        void* cuda_stream = nullptr
    );
    void compute_analytical_dealin_table_async(
        int hero_seat,
        int num_worlds,
        DealInTable34* d_out,
        void* cuda_stream = nullptr,
        const OorasuDealInSpec* oorasu_opt = nullptr
    );
    void extract_lane_rollout_meta_async(
        LaneRolloutMeta* d_out,
        int num_lanes,
        void* cuda_stream = nullptr
    );
    // Opt-in VR-3 DrawCV-37 physical U_k[0..36] + draw metadata capture (no-op when disabled).
    void extract_draw_cv37_async(
        const DrawCv37BatchOut& out,
        void* cuda_stream = nullptr,
        int active_games_opt = -1
    );
    void sync_draw_cv37_keys_async(
        std::uint32_t* d_last_draw_key_b,
        const std::uint8_t* d_mask_b_opt = nullptr,
        void* cuda_stream = nullptr
    );
    // Baked-in zero-bias Tier-0 GPU AIVAT (Factorization A, unified unseen pool U).
    void aivat_reset_async(
        AivatLaneState* d_states,
        const u8* d_hero_seats_opt = nullptr,
        void* cuda_stream = nullptr
    );
    void aivat_observe_post_step_async(AivatLaneState* d_states, void* cuda_stream = nullptr);
    void aivat_observe_post_step_4seat_async(
        const AivatPostStep4SeatDesc& desc,
        void* cuda_stream = nullptr
    );
    void aivat_pre_action_ura_async(
        const i32* d_actions,
        AivatLaneState* d_states,
        void* cuda_stream = nullptr
    );
    // Opaque read-only access to fast::DeviceBatch + Tables for native GPU adapters.
    void get_fast_device_handles(void* out_fast_batch, Tables* out_tables) const;
    // Mark AoSoA fast state modified directly by external kernels so host State unpack refreshes.
    void mark_fast_dirty() noexcept;
    void download_outcomes(i32* h_scores4, u8* h_ranks4);
    void synchronize();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mahcu
