#pragma once

#include "search_bank.hpp"

namespace hydra3::tpu_host {

class BeliefSearchPool {
public:
    static constexpr int kMaxSlots = 12;

    BeliefSearchPool(
        const std::string& tables_dir,
        int batch_size = 512,
        int num_threads = 0,
        const RuleConfig& rules = RuleConfig::tenhou_houou(),
        int wire_version = kWireVersionV72,
        int num_slots = 2,
        bool packed_tok_pub = false
    );

    static constexpr int kStepSerialMaxWork = 48;

    void configure_step_defaults(
        const std::vector<int>& buckets,
        const float payoff[4] = kDefaultPayoffPl120
    );

    [[nodiscard]] const std::vector<int>& cached_step_buckets() const noexcept;

    [[nodiscard]] const float* cached_step_payoff() const noexcept;

    [[nodiscard]] int step_chunk_for_work(int n_work) const noexcept;

    std::vector<i32> pop_finished_roots(int slot);

    void load_vgrp(const std::string& path);

    void set_vgrp(const H3Grp2Mlp& m);

    [[nodiscard]] const H3Grp2Mlp& vgrp() const noexcept;

    int load_stage2_wave(
        int slot,
        const Stage2WaveInput& in,
        int active_bucket = 0,
        bool auto_step_forced = false
    );

    int load_stage2_wave_ragged(
        int slot,
        const Stage2WaveRaggedInput& in,
        int active_bucket = 0,
        bool auto_step_forced = false,
        int min_bucket = 0
    );

    int step_wave(
        int slot,
        const i32* actions,
        bool actions_are_cand_idx = true,
        const float payoff[4] = kDefaultPayoffPl120,
        bool skip_hero_turn = false,
        bool auto_step_forced = false
    );

    [[nodiscard]] int count_steppable_active(int slot) const;

    [[nodiscard]] int count_nonhero_active(int slot) const;

    int eval_open_leaves_vgrp(int slot, const float payoff[4] = kDefaultPayoffPl120);

    // Pack first `bucket` lanes of `slot` into a 1D uint32 buffer matching
    // flat_part_slices(bucket, 0). Zero-copy whenever `bucket ==
    // bk.active_pub_bucket` (0 bytes copied across all Stage-2 buckets!);
    // parallelized fallback copy via WorkPool if caller requests a different
    // bucket.
    FlatPartBuffer& pack_slot_flat_pub_u32(int slot, int bucket);

    // Pack arbitrary selected `lane_ids[0..n_sel-1]` into a `bucket`-sized
    // flat_part_slices(bucket, 0) 1D uint32 buffer for 1.0x-FLOP Pluribus
    // multi-style opponent rollouts across existing buckets.
    FlatPartBuffer& pack_slot_flat_pub_indexed_u32(
        int slot,
        const i32* lane_ids,
        int n_sel,
        int bucket
    );

    // Fused step + in-place pub encoding + bucket-drop compact-swap under a
    // single GIL release. Fast path (same bucket): steps active compact lanes
    // writing updated pub features directly into *bk.cur_pub_buf in 1 barrier
    // with zero copy and act_ids == nullptr. Transition path (bucket drop):
    // compacts surviving active slots from *bk.cur_pub_buf into a distinct cached
    // FlatPartBuffer for b_s (dirty-hi tail zeroed), swaps bk.cur_pub_buf, and
    // updates bk.active_orig_idx so subsequent plies remain zero-copy with
    // act_ids == nullptr.
    StepAndPackResult step_wave_and_pack_pub(
        int slot,
        const i32* actions,
        int n_actions,
        bool actions_are_cand_idx = true,
        const int* buckets = nullptr,
        int n_buckets = 0,
        const float* payoff = kDefaultPayoffPl120,
        bool auto_step_forced = false
    );

    StepAndPackResult step_wave_and_pack_pub_fast(
        int slot,
        const i32* actions,
        int n_actions,
        bool compact_mode = true,
        bool actions_are_cand_idx = true,
        bool auto_step_forced = true
    );

    // Unified single-pass parallel step + optional unified-bucket compaction
    // across 1..3 fused portfolio slots. Eliminates per-slot <=48 serial cliffs
    // during S4W tails and prevents asymmetric (11,11,10) world-split slots from
    // independently dropping below fused_bucket.
    FusedStepGroupResult step_fused_group_and_pack_pub_fast(
        const int* slot_ids,
        int n_slots,
        const i32* actions_2d,
        int action_stride,
        bool actions_are_cand_idx = true,
        bool auto_step_forced = true,
        bool lock_unified_bucket = true
    );

    // Parallel zero-malloc tail coalescer into a pool-owned cached FlatPartBuffer
    // per dst_bucket. Copies active/published rows [0..slot.n_compacted) of each
    // slot sequentially into dst_buf at dst_bucket (zeroing [sum..dst_bucket) via
    // dirty_maj tracking) for both unpacked & packed.
    FlatPartBuffer& coalesce_slots_flat_pub_u32(const int* slot_ids, int n_slots, int dst_bucket);

    // Pack first `bucket` lanes of `slot` (including priv_extra_u16 + rel_hero)
    // into a single 1D uint32 buffer matching flat_boot_slices(bucket) in
    // parallel across `pool_`.
    FlatBootBuffer& pack_slot_flat_boot_u32(int slot, int bucket);

    // Pack arbitrary selected `lane_ids[0..n_sel-1]` (including priv_extra_u16 +
    // rel_hero) into a `bucket`-sized flat_boot_slices(bucket) 1D uint32 buffer
    // for H6 active-lane boot compaction.
    FlatBootBuffer& pack_slot_flat_boot_indexed_u32(
        int slot,
        const i32* lane_ids,
        int n_sel,
        int bucket
    );

    void encode_open_leaves_priv(int slot);

    SearchSlotBank& slot_bank(int slot);

    [[nodiscard]] const SearchSlotBank& slot_bank(int slot) const;

    [[nodiscard]] int num_slots() const noexcept;

    [[nodiscard]] const Tables& tables() const noexcept;

    [[nodiscard]] const RuleConfig& rules() const noexcept;

    [[nodiscard]] const V72EncodeMeta& meta() const noexcept;

    [[nodiscard]] int batch_size() const noexcept;

    [[nodiscard]] int num_threads() const noexcept;

    [[nodiscard]] int wire_version() const noexcept;

    [[nodiscard]] int max_events() const noexcept;

    [[nodiscard]] bool packed_tok_pub() const noexcept;

    [[nodiscard]] WorkPool& pool() noexcept;

    // Reproduces start_next_round_or_end_game's exact metadata updates (score,
    // rewards, terminated, round, honba, dealer, seat_wind, current_player,
    // step_count) on round end without shuffling the next wall or dealing 4 hands
    // that kyoku-latch immediately discards.
    static void finalize_kyoku_metadata_for_latch(State& s, const RuleConfig& rules) noexcept;

private:
    [[nodiscard]] int compute_step_chunk(int n_work) const noexcept;

    // Executes one engine step. For East 1 - South 3 (round < round_limit), steps
    // with auto_round_end=false and intercepts legal kActionKyuushu abortive
    // draws so kyoku-end latch never pays for wasted next-wall shuffle or
    // dealing. For South-4 / West (round >= round_limit), steps with
    // auto_round_end=true so renchan & West sudden-death play out to exact
    // hanchan termination (zero V_GRP approximation error on Oorasu/West).
    // Returns true iff the lane should latch.
    bool step_one_for_latch(State& s, int act, u64 seed, u32& deal) const noexcept;

    struct RiichiUraRbPre {
        bool eligible = false;
        bool is_tsumo = false;
        int winner = -1;
        int loser = -1;
        int win_tile = -1;
        int u_sampled = -1;
        int pre_dealer = 0;
        int pre_round = 0;
        int pre_round_limit = 7;
        int pre_honba = 0;
        int pre_kyotaku = 0;
        int pre_n_kan_doras = 0;
        int pre_tot_kan = 0;
        i32 total_fan_sampled = 0;
        i32 fu = 0;
        i32 pre_score[kPlayers] = {};
    };

    // Captures minimal pre-step scoring metadata for East 1 - South 3
    // single-winner non-yakuman non-pao Riichi wins with 1 ura-dora indicator so
    // exact ura-dora Rao-Blackwellization can average V_GRP / tobi terminal
    // payoff over the exact unseen deck pool without touching non-win plies.
    [[nodiscard]] RiichiUraRbPre capture_riichi_ura_rb_pre(const State& s, int act) const noexcept;

    // Exact analytical expectation E_u[U(scores_after(u))] over every unseen tile
    // in s.round.deck (live wall U dead wall excluding revealed omote dora &
    // drawn rinshans, including deck[8]). Falls back cleanly (returns false) on
    // any edge-case or consistency mismatch.
    [[nodiscard]] bool try_eval_riichi_ura_rb(
        const State& s,
        const RiichiUraRbPre& pre,
        int hero,
        const float pf[4],
        float out_util4[4],
        float out_rank4[4]
    ) const noexcept;

    struct PubBufPtrs {
        u16* tok = nullptr;
        u32* tok_tile = nullptr;
        u16* tok_meta = nullptr;
        u16* ext = nullptr;
        u16* cf = nullptr;
        u32* ev = nullptr;
        i8* db = nullptr;
        i32* el = nullptr;
        i32* lc = nullptr;
        std::size_t evu = 0;
        int wire_version = kWireVersionV72;
        bool packed_tok_pub = false;
        bool has_ext = false;
        bool has_cf = false;

        static PubBufPtrs from(FlatPartBuffer& fb) noexcept {
            const auto& L = fb.layout;
            u32* base = fb.flat_u32.ptr;
            const auto bu = static_cast<std::size_t>(L.b_maj);
            const bool he = wire_has_tok_ext(L.wire_version);
            const bool hcf = wire_has_cand_feat(L.wire_version);
            PubBufPtrs p{};
            p.packed_tok_pub = L.packed_tok_pub;
            if (L.packed_tok_pub) {
                p.tok_tile = base + L.maj_tok_tile_u32.start;
                p.tok_meta = reinterpret_cast<u16*>(base + L.maj_tok_meta_u16.start);
            } else {
                p.tok = reinterpret_cast<u16*>(base + L.maj_tok_u16.start);
            }
            p.ext = he ? reinterpret_cast<u16*>(base + L.maj_tok_ext_u16.start) : nullptr;
            p.cf = hcf ? reinterpret_cast<u16*>(base + L.maj_cand_feat_u16.start) : nullptr;
            p.ev = base + L.maj_ev_u32.start;
            p.db = reinterpret_cast<i8*>(base + L.maj_desc_bk_i8.start);
            p.el = reinterpret_cast<i32*>(base + L.meta_i32.start);
            p.lc = reinterpret_cast<i32*>(base + L.meta_i32.start + bu);
            p.evu = static_cast<std::size_t>(L.max_events);
            p.wire_version = L.wire_version;
            p.has_ext = he;
            p.has_cf = hcf;
            return p;
        }
    };

    // Returns the unique legal action id in [0, kMaxActions) when the state is
    // non-terminal, non-truncated, kActionRiichi is NOT legal (the sole action
    // that expands in encode_action_descriptors_v71), and exactly one bit is set
    // in s.legal_action_mask. Every other action in [0, kMaxActions) maps 1-to-1
    // to a single candidate row with row[kActionId] == act, guaranteeing 100%
    // bit-exact parity with NN selection at lc == 1.
    static int single_forced_action(const State& s) noexcept;

    static int collect_newly_done_roots(SearchSlotBank& bk);

    bool step_and_check_latch_into(
        SearchSlotBank& bk,
        int orig_lane,
        const PubBufPtrs& pub,
        int pub_slot,
        int act,
        int hero,
        const float pf[4],
        bool final_leaf_ply = false,
        bool skip_hero_cleanup = false,
        bool auto_step_forced = false,
        bool zero_latch_payload = true,
        bool track_root_latch = false
    ) noexcept;

    bool step_and_check_latch(
        SearchSlotBank& bk,
        int lane,
        int act,
        int hero,
        const float pf[4],
        bool final_leaf_ply = false,
        bool skip_hero_cleanup = false,
        bool auto_step_forced = false,
        bool zero_latch_payload = true,
        bool track_root_latch = false
    ) noexcept;

    static void clear_lane_pub_into(
        SearchSlotBank& bk,
        int orig_lane,
        const PubBufPtrs& pub,
        int pub_slot,
        bool zero_payload = true
    ) noexcept;

    static void clear_lane_pub(SearchSlotBank& bk, int lane) noexcept;

    void encode_lane_pub_into(
        SearchSlotBank& bk,
        int orig_lane,
        const PubBufPtrs& pub,
        int pub_slot,
        bool encode_desc = true,
        bool encode_cand_feat = true
    ) const noexcept;

    [[nodiscard]] int select_cached_bucket(int n_act) const noexcept;

    FlatPartBuffer& get_coalesce_pub_buf(int dst_bucket);

    static void copy_pub_lane(
        const PubBufPtrs& dst_pub,
        int dst_idx,
        const PubBufPtrs& src_pub,
        int src_idx
    ) noexcept;

    static void copy_pub_span(
        const PubBufPtrs& dst_pub,
        int dst_lo,
        const PubBufPtrs& src_pub,
        int src_lo,
        int count
    ) noexcept;

    static void zero_pub_lanes(const PubBufPtrs& dst_pub, int pad_lo, int pad_hi) noexcept;

    TableSet table_set_;
    Tables tables_;
    RuleConfig rules_;
    EngineConfig ecfg_;
    EngineConfig ecfg_latch_;
    V72EncodeMeta meta_;
    AgariCertRuleParams cert_rules_;
    H3Grp2Mlp vgrp_;
    int batch_size_ = 512;
    int wire_version_ = kWireVersionV72;
    int max_events_ = kMaxEventsV72;
    bool packed_tok_pub_ = false;
    WorkPool pool_;
    std::deque<SearchSlotBank> slots_;
    std::vector<std::unique_ptr<FlatPartBuffer>> coalesce_pub_cache_;
    std::vector<int> cached_step_buckets_;
    float cached_step_payoff_[4] = {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F};
};

}  // namespace hydra3::tpu_host
