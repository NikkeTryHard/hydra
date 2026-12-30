#pragma once

namespace hydra3::tpu_host {

using namespace mahcu;

struct CohortBuffers {
    int batch = 0;
    int max_tc = 0;
    int actual_tc = 0;
    int overflow_count = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;

    // 4 KiB-aligned slabs for zero-copy nanobind ndarray views & fast PCIe DMA.
    // Single contiguous flat_raw_k_slices(1, B, wire_version, packed_tok_pub) slab backs the
    // rollout/training fields below (512-byte aligned per slice) for single-upload self-play.
    FlatRawKLayout raw1_layout{};
    AlignedSlab<u32> raw1_u32;  // [raw1_layout.total_words]
    AlignedSlab<u16> tok_pub;  // [B, 39, 128] BF16 raw uint16 bits (aliases tok_pub_pad128)
    AlignedSlab<u16>
        tok_pub_pad128;  // [B, 39, 128] BF16 raw uint16 bits (aliased into raw1_u32, full 128 cols)
    AlignedSlab<u32>
        tok_tile_u32;  // [B, 384] packed tile bitfields (aliased into raw1_u32 iff packed_tok_pub)
    AlignedSlab<u16>
        tok_meta_u16;  // [B, 5, 128] BF16 meta rows 34..38 (aliased into raw1_u32 iff packed_tok_pub)
    AlignedSlab<u16> priv_extra;  // [B, 39, 16]  BF16 raw uint16 bits
    AlignedSlab<u16> tok_ext;  // [B, 39, 16]  BF16 raw uint16 bits (aliased iff wire_version >= 7)
    AlignedSlab<u16>
        cand_feat;  // [B, 32, 16]  BF16 raw uint16 bits (aliased iff wire_version >= 7)
    AlignedSlab<u32> events_u32;  // [B, max_events]
    AlignedSlab<i32> event_lens;  // [B]
    AlignedSlab<i8> desc_compact;  // [max_tc, 16]
    AlignedSlab<i8> desc_bk;  // [B, 32, 16] dense per-game descriptors (zero TPU gather_fusion.9!)
    AlignedSlab<i32>
        cand_action_id_bk;  // [B, 32] dense per-game external action IDs (-1 for padded slots)
    AlignedSlab<i32> cand_game_id;  // [max_tc] (padded slots = B sentinel)
    AlignedSlab<u8> cand_action_id;  // [max_tc] (0..124 external action id)
    AlignedSlab<i32> cand_offsets;  // [B]
    AlignedSlab<i32> legal_counts;  // [B]
    AlignedSlab<u8> b1_cd1_u8;  // [B, 4, 37]
    AlignedSlab<u64> b2_wait_u64;  // [B, 3]
    AlignedSlab<u64> b2_danger_u64;  // [B, 3]

    // Per-step metadata & rewards (computed before auto-reset!)
    AlignedSlab<i32> actor_seat;  // [B] seat taking the NEW observation's action
    AlignedSlab<i32> prev_actor_seat;  // [B] seat that took the action just stepped
    AlignedSlab<u8> term_done;  // [B] 1 if hanchan ended on step
    AlignedSlab<u8> kyoku_done;  // [B] 1 if kyoku ended on step
    AlignedSlab<u8>
        kyoku_open_mask;  // [B] 4-bit mask (1<<p) of !is_hand_concealed[p] on kyoku_done
    AlignedSlab<u8>
        kyoku_dama_win_mask;  // [B, 4] 1 iff seat p won concealed non-riichi on kyoku_done
    AlignedSlab<u8>
        kyoku_open_win_mask;  // [B, 4] 1 iff seat p won with open hand (!is_hand_concealed) on kyoku_done
    AlignedSlab<i8> term_rank4;  // [B, 4] final placement 0..3 per abs seat when term_done=1
    AlignedSlab<float> rewards4;  // [B, 4] terminal placement utility (arena PL) per abs seat
    AlignedSlab<float>
        ds4_pts;  // [B, 4] round score delta in raw 100-pt MahCu units per abs seat (* SCORE_UNIT_PTS=100.0 in Python)
    AlignedSlab<i32> scores4;  // [B, 4] raw score (in 100-pt units) of current state
    AlignedSlab<u64>
        game_wall_seed;  // [B] active hanchan wall seed (shared across CRN quad when crn_group==4)
    AlignedSlab<i32> quad_gen;  // [B] low 31-bit per-lane hanchan counter (matches across CRN quad)
    AlignedSlab<i32> round_key;  // [B] (round << 8) | min(honba, 255)
    AlignedSlab<i32> round_dealer;  // [B] current kyoku dealer seat (0..3)
    AlignedSlab<i32> init_dealer;  // [B] initial East-1 dealer seat (0..3, init_wind[d]==0)
    AlignedSlab<i32> kyotaku;  // [B] current riichi sticks on table

    // Per-step combat & style telemetry (exact parity with clearml_v72_tailer.py!)
    AlignedSlab<u8>
        step_call_opp;  // [B] 1 if any meld call (chi/pon/open-kan) was legal before step
    AlignedSlab<u8> step_call_chosen;  // [B] 1 if actor chose chi/pon/open-kan
    AlignedSlab<u8> step_riichi_opp;  // [B] 1 if riichi was legal before step
    AlignedSlab<u8> step_riichi_ch;  // [B] 1 if actor chose riichi
    AlignedSlab<u8> step_win_legal;  // [B] 1 if ron or tsumo was legal before step
    AlignedSlab<u8> step_win_chosen;  // [B] 1 if actor chose ron or tsumo
    AlignedSlab<u8> step_ron;  // [B] 1 if actor chose ron (deal-in by discarder)
    AlignedSlab<u8> step_tsumo;  // [B] 1 if actor chose tsumo
    AlignedSlab<u8> is_terminated;  // [B] 1 if lane is currently terminated (when auto_reset=false)
    AlignedSlab<u8> dead_cleared;  // [B] 1 once post-termination one-shot step flags are zeroed
    AlignedSlab<u8>
        fork_frozen;  // [B] 1 if lane froze on kyoku_done/term_done when stop_at_kyoku=true
    AlignedSlab<u8>
        call_opp_u8;  // [B] 1 if current state has legal chi/pon/open-kan (zero Python scan!)
    AlignedSlab<u8> riichi_opp_u8;  // [B] 1 if current state has legal riichi
    AlignedSlab<u8> win_opp_u8;  // [B] 1 if current state has legal ron/tsumo
    AlignedSlab<float> tv_weight_f32;  // [B] L1-cached G1-TV stratified capture weight in [1, 8]
    // Per-step cohort scalar sums: [call_opp, call_ch, riichi_opp, riichi_ch, win_leg, win_ch, ron, tsumo, kyoku, term]
    AlignedSlab<u32> step_stats_u32;  // [10]
    // Extended per-step telemetry: [0..9] + ev_trunc_cnt + 15 Hero step/kyoku/terminal counters
    AlignedSlab<u32> step_stats_ext_u32;  // [26]

    // VR-2 20-channel Tier-0++ AIVAT slabs (allocated ONLY when enable_aivat_vr2=true; zero overhead otherwise!)
    AlignedSlab<float> aivat_step_delta;  // [B, 4, 20] exact 1:1 CUDA VR-2 per-step scaled deltas
    AlignedSlab<float>
        aivat_kyoku_ch20;  // [B, 4, 20] per-kyoku accumulated scaled deltas (non-zero on kyoku_done)

    // VR-3 AIVAT-28 slabs (allocated lazily ONLY when set_aivat_v28(true) is called)
    AlignedSlab<float> aivat_delta28;  // [B, 4, 28] strictly zero-mean AIVAT-28 per-step deltas
    AlignedSlab<float> aivat_kyoku_ch28;  // [B, 4, 28] per-kyoku accumulated AIVAT-28 deltas
    AlignedSlab<float> aivat_kyoku_accum28;  // [B, 4, 28] running per-kyoku AIVAT-28 accumulator

    // VR-3 DrawCV-37 exact 37-tile draw emission slabs (allocated lazily ONLY when set_emit_draw_cv37(true))
    AlignedSlab<u8> draw_u37_u8;  // [B, 37] exact U_k[0..36] = (unseen_at_k) U {obs_tile37}
    AlignedSlab<i8> draw_obs_tile37;  // [B] 0..36 when draw_is_new==1, else -1
    AlignedSlab<u8>
        draw_is_new;  // [B] 1 iff !term_done && !kyoku_done && real draw happened on tick t
    AlignedSlab<u8> draw_seat;  // [B] 0..3 absolute seat that drew draw_obs_tile37
    AlignedSlab<u8> draw_is_rinshan;  // [B] 1 iff draw on tick t was dead-wall rinshan

    void allocate_aivat_v28() {
        const std::size_t n28 =
            static_cast<std::size_t>(batch) * 4U * static_cast<std::size_t>(kAivat28Channels);
        aivat_delta28.allocate(n28);
        aivat_kyoku_ch28.allocate(n28);
        aivat_kyoku_accum28.allocate(n28);
    }

    void release_aivat_v28() noexcept {
        aivat_delta28.reset();
        aivat_kyoku_ch28.reset();
        aivat_kyoku_accum28.reset();
    }

    void allocate_draw_cv37() {
        const std::size_t bu = static_cast<std::size_t>(batch);
        draw_u37_u8.allocate(bu * static_cast<std::size_t>(kTileTypesWithRed));
        draw_obs_tile37.allocate(bu);
        std::fill_n(draw_obs_tile37.ptr, bu, static_cast<i8>(-1));
        draw_is_new.allocate(bu);
        draw_seat.allocate(bu);
        draw_is_rinshan.allocate(bu);
    }

    void release_draw_cv37() noexcept {
        draw_u37_u8.reset();
        draw_obs_tile37.reset();
        draw_is_new.reset();
        draw_seat.reset();
        draw_is_rinshan.reset();
    }

    // Per-game scratch for parallel encode -> prefix-sum compact scatter
    std::vector<i8> scratch_desc;  // [B * 125 * 16]
    AlignedSlab<i32>
        work_gids;  // [B] compacted active lane indices for step_and_encode / encode_priv_only

    // Wave-8.5C reusable flat 1D u32 partition buffers keyed by (b_maj, b_min) (zero realloc on eval tail switch!)
    std::vector<std::unique_ptr<FlatPartBuffer>> flat_part_cache;

    FlatPartBuffer& get_flat_part_buf(int b_maj, int b_min) {
        for (auto& entry : flat_part_cache) {
            if (entry->layout.b_maj == b_maj && entry->layout.b_min == b_min &&
                entry->layout.wire_version == wire_version &&
                entry->layout.packed_tok_pub == packed_tok_pub) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatPartBuffer>();
        buf->init(b_maj, b_min, wire_version, packed_tok_pub);
        FlatPartBuffer& ref = *buf;
        flat_part_cache.push_back(std::move(buf));
        return ref;
    }

    std::vector<std::unique_ptr<FlatPart4Buffer>> flat_part4_cache;

    FlatPart4Buffer& get_flat_part4_buf(int b_h, int b_o0, int b_o1, int b_o2) {
        for (auto& entry : flat_part4_cache) {
            if (entry->layout.b[0] == b_h && entry->layout.b[1] == b_o0 &&
                entry->layout.b[2] == b_o1 && entry->layout.b[3] == b_o2 &&
                entry->layout.wire_version == wire_version &&
                entry->layout.packed_tok_pub == packed_tok_pub) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatPart4Buffer>();
        buf->init(b_h, b_o0, b_o1, b_o2, wire_version, packed_tok_pub);
        FlatPart4Buffer& ref = *buf;
        flat_part4_cache.push_back(std::move(buf));
        return ref;
    }

    // Wave-8 lazily allocated host maj/min partition slabs (eliminates TPU gather_fusion.{38..42}!)
    struct PartitionBuffers {
        int b_maj = 0;
        int b_min = 0;
        int n_maj = 0;
        int n_min = 0;
        int wire_version = kWireVersionV72;
        int max_events = kMaxEventsV72;
        bool fits = true;

        AlignedSlab<u16> maj_tok_u16;  // [b_maj, 39, 128] (aliases maj_tok_pad128_u16)
        AlignedSlab<u16> maj_tok_pad128_u16;  // [b_maj, 39, 128]
        AlignedSlab<u16> maj_tok_ext_u16;  // [b_maj, 39, 16] (iff wire_version >= 7)
        AlignedSlab<u16> maj_cand_feat_u16;  // [b_maj, 32, 16] (iff wire_version >= 7)
        AlignedSlab<u32> maj_events_u32;  // [b_maj, max_events]
        AlignedSlab<i32> maj_event_lens;  // [b_maj]
        AlignedSlab<i8> maj_desc_bk;  // [b_maj, 32, 16]
        AlignedSlab<i32> maj_legal_counts;  // [b_maj]
        AlignedSlab<i32> maj_cand_offsets;  // [b_maj]
        AlignedSlab<i32> maj_idx;  // [b_maj] (game id in 0..B-1, or B sentinel)

        AlignedSlab<u16> min_tok_u16;  // [b_min, 39, 128] (aliases min_tok_pad128_u16)
        AlignedSlab<u16> min_tok_pad128_u16;  // [b_min, 39, 128]
        AlignedSlab<u16> min_tok_ext_u16;  // [b_min, 39, 16] (iff wire_version >= 7)
        AlignedSlab<u16> min_cand_feat_u16;  // [b_min, 32, 16] (iff wire_version >= 7)
        AlignedSlab<u32> min_events_u32;  // [b_min, max_events]
        AlignedSlab<i32> min_event_lens;  // [b_min]
        AlignedSlab<i8> min_desc_bk;  // [b_min, 32, 16]
        AlignedSlab<i32> min_legal_counts;  // [b_min]
        AlignedSlab<i32> min_cand_offsets;  // [b_min]
        AlignedSlab<i32> min_idx;  // [b_min] (game id in 0..B-1, or B sentinel)

        AlignedSlab<i32> inv_slot;  // [B] slot in maj (!use_minor) or min (use_minor)
        AlignedSlab<u8> use_minor_u8;  // [B] exact 0/1 partition mask

        void ensure(int b_total, int bm, int bn, int wv = kWireVersionV72) {
            static_assert(
                kTpuTokenWidthV72 == 128 && kTpuTokenFloatsV72 == 39 * 128,
                "PartitionBuffers expects 128-wide v7.2 public wire"
            );
            if (bm < 0 || bn < 0) {
                throw std::invalid_argument(
                    "pack_partitioned_step: b_maj and b_min must be non-negative"
                );
            }
            const int vwv = validate_wire_version(wv);
            const int mev = max_events_for_wire(vwv);
            if (b_maj == bm && b_min == bn && wire_version == vwv &&
                static_cast<int>(inv_slot.count) == b_total) {
                return;
            }
            b_maj = bm;
            b_min = bn;
            wire_version = vwv;
            max_events = mev;
            const std::size_t evu = static_cast<std::size_t>(mev);
            maj_tok_pad128_u16.allocate(static_cast<std::size_t>(bm) * 39U * 128U);
            maj_tok_u16.alias(
                maj_tok_pad128_u16.owner,
                maj_tok_pad128_u16.ptr,
                static_cast<std::size_t>(bm) * static_cast<std::size_t>(kTpuTokenFloatsV72)
            );
            maj_events_u32.allocate(static_cast<std::size_t>(bm) * evu);
            maj_event_lens.allocate(static_cast<std::size_t>(bm));
            maj_desc_bk.allocate(static_cast<std::size_t>(bm) * 32U * 16U);
            maj_legal_counts.allocate(static_cast<std::size_t>(bm));
            maj_cand_offsets.allocate(static_cast<std::size_t>(bm));
            maj_idx.allocate(static_cast<std::size_t>(bm));

            min_tok_pad128_u16.allocate(static_cast<std::size_t>(bn) * 39U * 128U);
            min_tok_u16.alias(
                min_tok_pad128_u16.owner,
                min_tok_pad128_u16.ptr,
                static_cast<std::size_t>(bn) * static_cast<std::size_t>(kTpuTokenFloatsV72)
            );
            min_events_u32.allocate(static_cast<std::size_t>(bn) * evu);
            min_event_lens.allocate(static_cast<std::size_t>(bn));
            min_desc_bk.allocate(static_cast<std::size_t>(bn) * 32U * 16U);
            min_legal_counts.allocate(static_cast<std::size_t>(bn));
            min_cand_offsets.allocate(static_cast<std::size_t>(bn));
            min_idx.allocate(static_cast<std::size_t>(bn));

            if (wire_has_tok_ext(vwv)) {
                maj_tok_ext_u16.allocate(
                    static_cast<std::size_t>(bm) * static_cast<std::size_t>(kTpuTokExtFloatsV73)
                );
                min_tok_ext_u16.allocate(
                    static_cast<std::size_t>(bn) * static_cast<std::size_t>(kTpuTokExtFloatsV73)
                );
            } else {
                maj_tok_ext_u16.reset();
                min_tok_ext_u16.reset();
            }
            if (wire_has_cand_feat(vwv)) {
                maj_cand_feat_u16.allocate(
                    static_cast<std::size_t>(bm) * static_cast<std::size_t>(kTpuCandFeatFloatsV73)
                );
                min_cand_feat_u16.allocate(
                    static_cast<std::size_t>(bn) * static_cast<std::size_t>(kTpuCandFeatFloatsV73)
                );
            } else {
                maj_cand_feat_u16.reset();
                min_cand_feat_u16.reset();
            }

            inv_slot.allocate(static_cast<std::size_t>(b_total));
            use_minor_u8.allocate(static_cast<std::size_t>(b_total));
        }
    };

    PartitionBuffers part;

    void init(
        int b,
        int tc_mult = 16,
        bool enable_aivat_vr2 = false,
        int wv = kWireVersionV72,
        bool packed = false
    ) {
        static_assert(
            kTpuTokenWidthV72 == 128 && kTpuTokenFloatsV72 == 39 * 128,
            "CohortBuffers expects 128-wide v7.2 public wire"
        );
        wire_version = validate_wire_version(wv);
        validate_packed_tok_pub(wire_version, packed);
        packed_tok_pub = packed;
        max_events = max_events_for_wire(wire_version);
        batch = b;
        max_tc = b * tc_mult;
        const std::size_t bu = static_cast<std::size_t>(b);
        const std::size_t evu = static_cast<std::size_t>(max_events);

        // Back all rollout/training fields directly in ONE 4 KiB-aligned raw1_u32 slab
        // (exact flat_raw_k_slices(1, b, wire_version, packed_tok_pub) layout, 512-byte aligned).
        raw1_layout = compute_flat_raw_k_layout(1, b, wire_version, packed_tok_pub);
        raw1_u32.allocate(raw1_layout.total_words);
        auto bind_raw1 = [&](auto& slab, const SliceU32& sl, std::size_t elem_count) {
            using ElemT = std::remove_pointer_t<decltype(slab.ptr)>;
            slab.alias(
                raw1_u32.owner,
                static_cast<ElemT*>(static_cast<void*>(raw1_u32.ptr + sl.start)),
                elem_count
            );
        };
        if (packed_tok_pub) {
            tok_pub_pad128.reset();
            tok_pub.reset();
            bind_raw1(
                tok_meta_u16,
                raw1_layout.tok_meta_u16,
                bu * static_cast<std::size_t>(kTokMetaU16Elems)
            );
            bind_raw1(
                tok_tile_u32,
                raw1_layout.tok_tile_u32,
                bu * static_cast<std::size_t>(kTokTileU32Words)
            );
        } else {
            tok_meta_u16.reset();
            tok_tile_u32.reset();
            bind_raw1(tok_pub_pad128, raw1_layout.tok_pub_pad128_u16, bu * 39U * 128U);
            tok_pub.alias(
                tok_pub_pad128.owner,
                tok_pub_pad128.ptr,
                bu * static_cast<std::size_t>(kTpuTokenFloatsV72)
            );
        }
        bind_raw1(
            priv_extra,
            raw1_layout.priv_extra_u16,
            bu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72)
        );
        if (wire_has_tok_ext(wire_version)) {
            bind_raw1(
                tok_ext,
                raw1_layout.tok_ext_u16,
                bu * static_cast<std::size_t>(kTpuTokExtFloatsV73)
            );
        } else {
            tok_ext.reset();
        }
        if (wire_has_cand_feat(wire_version)) {
            bind_raw1(
                cand_feat,
                raw1_layout.cand_feat_u16,
                bu * static_cast<std::size_t>(kTpuCandFeatFloatsV73)
            );
        } else {
            cand_feat.reset();
        }
        bind_raw1(events_u32, raw1_layout.events_u32, bu * evu);
        bind_raw1(event_lens, raw1_layout.event_lens, bu);
        desc_compact.allocate(static_cast<std::size_t>(max_tc) * 16U);
        bind_raw1(desc_bk, raw1_layout.desc_bk, bu * 32U * 16U);
        cand_action_id_bk.allocate(bu * 32U);
        std::fill_n(cand_action_id_bk.ptr, bu * 32U, -1);
        cand_game_id.allocate(static_cast<std::size_t>(max_tc));
        cand_action_id.allocate(static_cast<std::size_t>(max_tc));
        cand_offsets.allocate(bu);
        bind_raw1(legal_counts, raw1_layout.legal_counts, bu);
        bind_raw1(b1_cd1_u8, raw1_layout.b1_cd1_u8, bu * 4U * 37U);
        bind_raw1(b2_wait_u64, raw1_layout.b2_wait_u32, bu * 3U);
        bind_raw1(b2_danger_u64, raw1_layout.b2_danger_u32, bu * 3U);

        bind_raw1(actor_seat, raw1_layout.actor_seat, bu);
        prev_actor_seat.allocate(bu);
        term_done.allocate(static_cast<std::size_t>(b));
        kyoku_done.allocate(static_cast<std::size_t>(b));
        kyoku_open_mask.allocate(static_cast<std::size_t>(b));
        kyoku_dama_win_mask.allocate(static_cast<std::size_t>(b) * 4U);
        kyoku_open_win_mask.allocate(static_cast<std::size_t>(b) * 4U);
        term_rank4.allocate(static_cast<std::size_t>(b) * 4U);
        rewards4.allocate(static_cast<std::size_t>(b) * 4U);
        ds4_pts.allocate(static_cast<std::size_t>(b) * 4U);
        scores4.allocate(static_cast<std::size_t>(b) * 4U);
        game_wall_seed.allocate(static_cast<std::size_t>(b));
        quad_gen.allocate(static_cast<std::size_t>(b));
        round_key.allocate(static_cast<std::size_t>(b));
        round_dealer.allocate(static_cast<std::size_t>(b));
        init_dealer.allocate(static_cast<std::size_t>(b));
        kyotaku.allocate(static_cast<std::size_t>(b));

        step_call_opp.allocate(static_cast<std::size_t>(b));
        step_call_chosen.allocate(static_cast<std::size_t>(b));
        step_riichi_opp.allocate(static_cast<std::size_t>(b));
        step_riichi_ch.allocate(static_cast<std::size_t>(b));
        step_win_legal.allocate(static_cast<std::size_t>(b));
        step_win_chosen.allocate(static_cast<std::size_t>(b));
        step_ron.allocate(static_cast<std::size_t>(b));
        step_tsumo.allocate(static_cast<std::size_t>(b));
        is_terminated.allocate(static_cast<std::size_t>(b));
        dead_cleared.allocate(static_cast<std::size_t>(b));
        fork_frozen.allocate(static_cast<std::size_t>(b));
        call_opp_u8.allocate(bu);
        riichi_opp_u8.allocate(bu);
        win_opp_u8.allocate(bu);
        tv_weight_f32.allocate(bu);
        std::fill_n(tv_weight_f32.ptr, bu, 1.0F);
        step_stats_u32.allocate(10U);
        step_stats_ext_u32.allocate(kStepStatsExtCount);
        if (enable_aivat_vr2) {
            aivat_step_delta.allocate(
                static_cast<std::size_t>(b) * 4U * static_cast<std::size_t>(kAivatChannels)
            );
            aivat_kyoku_ch20.allocate(
                static_cast<std::size_t>(b) * 4U * static_cast<std::size_t>(kAivatChannels)
            );
        }

        scratch_desc.assign(static_cast<std::size_t>(b) * 125U * 16U, 0);
        work_gids.allocate(bu);
    }
};

}  // namespace hydra3::tpu_host
