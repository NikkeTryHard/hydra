#pragma once

namespace hydra3::tpu_ext {
struct ExtCohort {
    int batch = 0;

    std::vector<mahcu::State> states;
    std::vector<mahcu::u64> seeds;
    std::vector<mahcu::u32> deals;
    std::vector<int> lane_quad;
    std::vector<int> lane_dir;
    std::vector<int> lane_seat;
    std::vector<std::array<std::uint8_t, 4>> lane_seat_policy;
    std::vector<std::int32_t> lane_step_count;
    std::vector<std::uint8_t> latched_done;
    std::vector<std::uint32_t> lane_hanchan_flags;
    std::vector<mahcu::AivatLaneState> aivat_states;

    // Cold SafeBayes pre-discard snapshots: frozen post-Riichi (valid==1) and zero-branching
    // non-Riichi last-discard (valid==2) sharing the exact same 4-slot slab (0 extra state RAM).
    std::vector<std::array<RiichiSnapSlot, mahcu::kPlayers>> riichi_snaps;
    std::vector<std::uint8_t> riichi_snap_mask;
    std::vector<std::uint8_t> riichi_pending_mask;
    std::vector<std::uint8_t> last_disc_snap_mask;

    std::vector<int> lane_action;
    std::vector<std::uint8_t> lane_alive;
    std::vector<std::uint8_t> lane_paused;
    std::vector<std::uint8_t> newly_done;
    std::vector<std::uint8_t> done_rank;
    std::vector<std::int32_t> done_score;
    std::vector<std::array<std::uint8_t, 4>> done_rank4;
    std::vector<std::array<std::int32_t, 4>> done_score4;
    std::vector<float> done_cv;
    std::vector<int> refill_lanes;

    std::vector<int> hero_nn_lanes;
    std::vector<std::uint8_t> hero_slot_policy;
    std::vector<int> opp_active_lanes;
    std::vector<int> opp_nn_lanes;
    std::vector<int> opp_quick_actions;
    std::vector<int> opp_p1_decoded;
    std::vector<int> p2_lanes;
    std::vector<std::uint8_t> p2_is_kan;
    std::vector<int> p2_opp_slot;

    int n_alive = 0;
    int n_paused = 0;
    int n_quick_bypass = 0;
    int n_hero = 0;
    int b_hero = 0;
    int n_opp = 0;
    int b_opp = 0;
    int n_opp_main = 0;
    int n_opp_strag = 0;
    int b_opp_strag = 0;
    int n_pass2 = 0;
    int b_pass2 = 0;
    int eps_active_bucket = 0;
    int eps_strag_bucket = -1;
    bool mortal_p1_checked = false;
    bool mortal_p1_split_active = false;
    bool cohort_done = true;

    // Early non-P2 Mortal split-step state: Phase-1 steps all ~97-99% non-P2 lanes and encodes
    // alive non-terminated non-P2 Hero & Mortal slots directly into final `hero_*` / `mortal_*`
    // slabs `[0..n_pre)` (zero staging copy!); Phase-2 appends ~10-30 P2 + refilled lanes at
    // `[n_pre..n)`.
    std::vector<std::uint8_t> p1_is_p2_lane;
    std::vector<std::uint8_t> p1_lane_cls;
    std::vector<int> p1_next_quick_action;
    std::vector<int> p1_hero_slot_of_lane;
    std::vector<int> p1_opp_slot_of_lane;
    std::vector<int> p1_pre_hero_lanes;
    std::vector<std::uint8_t> p1_pre_hero_policy;
    std::vector<int> p1_pre_opp_lanes;
    std::array<std::array<std::uint64_t, kExtCombatSlots>, 2> p1_combat{};

    // Dedicated lightweight Pass-2 cache (2^12 = 4,096 slots = 0.94 MiB, lazily allocated for
    // Mortal) so `check_mortal_pass2(other)` executes 1-threaded concurrently with
    // `step_and_prepare_mortal(cur)` with zero shared state and zero lock contention.
    std::unique_ptr<MortalThreadCache> p2_cache;

    // Hero v7.2 / v7.3 / v8 slabs
    int hero_cap = 0;
    int hero_wire_version = mahcu::kWireVersionV72;
    int hero_b_wire_version = mahcu::kWireVersionV72;
    bool mixed_mode = false;
    int hero_max_events = mahcu::kMaxEventsV72;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> hero_tok_pad128;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> hero_tok_ext;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> hero_cand_feat;
    hydra3::tpu_host::AlignedSlab<mahcu::u32> hero_events_u32;
    hydra3::tpu_host::AlignedSlab<mahcu::i32> hero_event_lens;
    hydra3::tpu_host::AlignedSlab<mahcu::i8> hero_desc_bk;
    hydra3::tpu_host::AlignedSlab<mahcu::i32> hero_legal_counts;
    std::vector<std::int32_t> hero_cand_actions;

    // Mortal Pass-1 and Pass-2 slabs (unpacked FP32 and lossless bit-packed u32 + f32)
    int mortal_mask_cap = 0;
    int mortal_cap = 0;
    int mortal_packed_cap = 0;
    hydra3::tpu_host::AlignedSlab<float> mortal_obs;
    hydra3::tpu_host::AlignedSlab<std::uint32_t> mortal_obs_bin;
    hydra3::tpu_host::AlignedSlab<float> mortal_obs_cont;
    hydra3::tpu_host::AlignedSlab<std::uint8_t> mortal_mask46;
    int p2_mask_cap = 0;
    int p2_cap = 0;
    int p2_packed_cap = 0;
    hydra3::tpu_host::AlignedSlab<float> p2_obs;
    hydra3::tpu_host::AlignedSlab<std::uint32_t> p2_obs_bin;
    hydra3::tpu_host::AlignedSlab<float> p2_obs_cont;
    hydra3::tpu_host::AlignedSlab<std::uint8_t> p2_mask46;

    // Epsilon 3 static-shape bucket slabs ({32,48,48}, {64,64,48}, {112,96,48}) + 2D & flat 1D packs
    int eps_cap = 0;
    std::array<std::shared_ptr<EpsilonBatchBuffers>, 3> eps_bufs;
    std::array<int, 3> eps_dirty_end{0, 0, 0};
    EpsFlatPack eps_flat_main;
    EpsFlatPack eps_flat_strag;
    Eps2DPack eps_2d_main;
    Eps2DPack eps_2d_strag;

    // Hydra 7.1.1 compact BF16 u16 tokens + i8 descriptors + pre-packed [4, b_opp, 40] u32 words
    int v71_cap = 0;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> v71_tokens_u16;
    hydra3::tpu_host::AlignedSlab<mahcu::i8> v71_cands_i8;
    hydra3::tpu_host::AlignedSlab<std::uint32_t> v71_cand_words_u32;
    hydra3::tpu_host::AlignedSlab<std::int32_t> v71_cand_actions;
    hydra3::tpu_host::AlignedSlab<std::int32_t> v71_n_legal;

    // Hydra 7.2 / 7.3 opponent slabs
    int opp_v72_cap = 0;
    int opp_wire_version = mahcu::kWireVersionV72;
    int opp_max_events = mahcu::kMaxEventsV72;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> opp_v72_tok_pad128;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> opp_v72_tok_ext;
    hydra3::tpu_host::AlignedSlab<mahcu::u16> opp_v72_cand_feat;
    hydra3::tpu_host::AlignedSlab<mahcu::u32> opp_v72_events_u32;
    hydra3::tpu_host::AlignedSlab<mahcu::i32> opp_v72_event_lens;
    hydra3::tpu_host::AlignedSlab<mahcu::i8> opp_v72_desc_bk;
    hydra3::tpu_host::AlignedSlab<mahcu::i32> opp_v72_legal_counts;
    std::vector<std::int32_t> opp_v72_cand_actions;

    [[nodiscard]] bool hero_needs_tok_ext() const noexcept {
        return hydra3::tpu_host::wire_has_tok_ext(hero_wire_version) ||
            (mixed_mode && hydra3::tpu_host::wire_has_tok_ext(hero_b_wire_version));
    }

    [[nodiscard]] bool hero_needs_cand_feat() const noexcept {
        return hydra3::tpu_host::wire_has_cand_feat(hero_wire_version) ||
            (mixed_mode && hydra3::tpu_host::wire_has_cand_feat(hero_b_wire_version));
    }

    [[nodiscard]] int effective_hero_max_events() const noexcept {
        const int ev_a = hydra3::tpu_host::max_events_for_wire(hero_wire_version);
        const int ev_b =
            mixed_mode ? hydra3::tpu_host::max_events_for_wire(hero_b_wire_version) : ev_a;
        return std::max(ev_a, ev_b);
    }

    void init(int b, int hero_wv = mahcu::kWireVersionV72, int opp_wv = mahcu::kWireVersionV72) {
        batch = b;
        hero_wire_version = hydra3::tpu_host::validate_wire_version(hero_wv);
        hero_b_wire_version = hero_wire_version;
        mixed_mode = false;
        hero_max_events = effective_hero_max_events();
        opp_wire_version = hydra3::tpu_host::validate_wire_version(opp_wv);
        opp_max_events = hydra3::tpu_host::max_events_for_wire(opp_wire_version);
        hero_cap = 0;
        opp_v72_cap = 0;
        const std::size_t bu = static_cast<std::size_t>(b);
        states.resize(bu);
        seeds.assign(bu, 0ULL);
        deals.assign(bu, 0U);
        lane_quad.assign(bu, -1);
        lane_dir.assign(bu, 0);
        lane_seat.assign(bu, 0);
        lane_seat_policy.assign(bu, std::array<std::uint8_t, 4>{0U, 1U, 1U, 1U});
        lane_step_count.assign(bu, 0);
        latched_done.assign(bu, 1U);
        lane_hanchan_flags.assign(bu, 0U);
        aivat_states.resize(bu * 4U);
        riichi_snaps.resize(bu);
        riichi_snap_mask.assign(bu, 0U);
        riichi_pending_mask.assign(bu, 0U);
        last_disc_snap_mask.assign(bu, 0U);
        clear_all_riichi_snaps();

        lane_action.assign(bu, -1);
        lane_alive.assign(bu, 0U);
        lane_paused.assign(bu, 0U);
        n_paused = 0;
        newly_done.assign(bu, 0U);
        done_rank.assign(bu, 0U);
        done_score.assign(bu, 25000);
        done_rank4.assign(bu, std::array<std::uint8_t, 4>{0U, 0U, 0U, 0U});
        done_score4.assign(bu, std::array<std::int32_t, 4>{25000, 25000, 25000, 25000});
        done_cv.assign(bu * static_cast<std::size_t>(mahcu::kAivatChannels), 0.0F);
        refill_lanes.reserve(bu);

        hero_nn_lanes.reserve(bu);
        hero_slot_policy.reserve(bu);
        opp_active_lanes.reserve(bu);
        opp_nn_lanes.assign(bu, 0);
        opp_quick_actions.assign(bu, -1);
        opp_p1_decoded.assign(bu, -1);
        p2_lanes.reserve(bu);
        p2_is_kan.reserve(bu);
        p2_opp_slot.reserve(bu);

        p1_is_p2_lane.assign(bu, 0U);
        p1_lane_cls.assign(bu, 0U);
        p1_next_quick_action.assign(bu, -1);
        p1_hero_slot_of_lane.assign(bu, -1);
        p1_opp_slot_of_lane.assign(bu, -1);
        p1_pre_hero_lanes.reserve(bu);
        p1_pre_hero_policy.reserve(bu);
        p1_pre_opp_lanes.reserve(bu);

        ensure_hero_cap(b);
    }

    void clear_riichi_snaps_lane(std::size_t gu) noexcept {
        riichi_snap_mask[gu] = 0U;
        riichi_pending_mask[gu] = 0U;
        last_disc_snap_mask[gu] = 0U;
        for (int p = 0; p < mahcu::kPlayers; ++p) {
            RiichiSnapSlot& slot = riichi_snaps[gu][static_cast<std::size_t>(p)];
            slot.valid = 0U;
            slot.d_tile37 = 0U;
            slot.is_tsumogiri = 0U;
            slot.pad = 0U;
        }
    }

    void clear_all_riichi_snaps() noexcept {
        if (!riichi_snaps.empty()) {
            std::memset(
                static_cast<void*>(riichi_snaps.data()),
                0,
                riichi_snaps.size() * sizeof(riichi_snaps[0])
            );
        }
        std::fill(riichi_snap_mask.begin(), riichi_snap_mask.end(), std::uint8_t{0U});
        std::fill(riichi_pending_mask.begin(), riichi_pending_mask.end(), std::uint8_t{0U});
        std::fill(last_disc_snap_mask.begin(), last_disc_snap_mask.end(), std::uint8_t{0U});
    }

    template <typename T>
    static void grow_slab_preserve(
        hydra3::tpu_host::AlignedSlab<T>& slab,
        std::size_t new_elems,
        std::size_t keep_elems
    ) {
        hydra3::tpu_host::AlignedSlab<T> fresh;
        fresh.allocate(new_elems);
        if (keep_elems > 0U && keep_elems <= new_elems && slab.ptr != nullptr) {
            std::memcpy(fresh.ptr, slab.ptr, keep_elems * sizeof(T));
        }
        slab = std::move(fresh);
    }

    void ensure_hero_cap(int cap, int keep_n = 0) {
        const int need = std::max(batch, cap);
        const bool has_ext = hero_needs_tok_ext();
        const bool has_cf = hero_needs_cand_feat();
        const int want_ev = effective_hero_max_events();
        const bool shape_mismatch = (has_ext != (hero_tok_ext.ptr != nullptr)) ||
            (has_cf != (hero_cand_feat.ptr != nullptr)) || (hero_max_events != want_ev);
        if (hero_cap >= need && !shape_mismatch) {
            return;
        }
        const auto ku = shape_mismatch
            ? std::size_t{0U}
            : static_cast<std::size_t>(std::clamp(keep_n, 0, std::max(0, hero_cap)));
        hero_max_events = want_ev;
        hero_cap = need;
        const std::size_t cu = static_cast<std::size_t>(need);
        const std::size_t evu = static_cast<std::size_t>(hero_max_events);
        if (ku > 0U) {
            grow_slab_preserve(hero_tok_pad128, cu * 39U * 128U, ku * 39U * 128U);
            if (has_ext) {
                grow_slab_preserve(
                    hero_tok_ext,
                    cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73),
                    ku * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73)
                );
            } else {
                hero_tok_ext.reset();
            }
            if (has_cf) {
                grow_slab_preserve(
                    hero_cand_feat,
                    cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73),
                    ku * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73)
                );
            } else {
                hero_cand_feat.reset();
            }
            grow_slab_preserve(hero_events_u32, cu * evu, ku * evu);
            grow_slab_preserve(hero_event_lens, cu, ku);
            grow_slab_preserve(hero_desc_bk, cu * 32U * 16U, ku * 32U * 16U);
            grow_slab_preserve(hero_legal_counts, cu, ku);
            hero_cand_actions.resize(cu * 32U, -1);
        } else {
            hero_tok_pad128.allocate(cu * 39U * 128U);
            if (has_ext) {
                hero_tok_ext.allocate(
                    cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73)
                );
            } else {
                hero_tok_ext.reset();
            }
            if (has_cf) {
                hero_cand_feat.allocate(
                    cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73)
                );
            } else {
                hero_cand_feat.reset();
            }
            hero_events_u32.allocate(cu * evu);
            hero_event_lens.allocate(cu);
            hero_desc_bk.allocate(cu * 32U * 16U);
            hero_legal_counts.allocate(cu);
            hero_cand_actions.assign(cu * 32U, -1);
        }
    }

    // Ensures Pass-1 Mortal slabs ONLY (never touches any `p2_*` slab/cap so `step_mortal_phase1`
    // is 100% DRF with concurrent `encode_mortal_pass2_batch`).
    void ensure_mortal_p1_cap(int cap, bool packed = false, int keep_n = 0) {
        const int need = std::max(batch, cap);
        const std::size_t cu = static_cast<std::size_t>(need);
        if (mortal_mask_cap < need) {
            const auto ku =
                static_cast<std::size_t>(std::clamp(keep_n, 0, std::max(0, mortal_mask_cap)));
            mortal_mask_cap = need;
            if (ku > 0U) {
                grow_slab_preserve(
                    mortal_mask46,
                    cu * static_cast<std::size_t>(kMortalActSpace),
                    ku * static_cast<std::size_t>(kMortalActSpace)
                );
            } else {
                mortal_mask46.allocate(cu * static_cast<std::size_t>(kMortalActSpace));
            }
        }
        if (packed) {
            if (mortal_packed_cap < need) {
                const auto ku =
                    static_cast<std::size_t>(std::clamp(keep_n, 0, std::max(0, mortal_packed_cap)));
                mortal_packed_cap = need;
                if (ku > 0U) {
                    grow_slab_preserve(
                        mortal_obs_bin,
                        cu * static_cast<std::size_t>(kMortalPackedBinU32s),
                        ku * static_cast<std::size_t>(kMortalPackedBinU32s)
                    );
                    grow_slab_preserve(
                        mortal_obs_cont,
                        cu * static_cast<std::size_t>(kMortalPackedContFloats),
                        ku * static_cast<std::size_t>(kMortalPackedContFloats)
                    );
                } else {
                    mortal_obs_bin.allocate(cu * static_cast<std::size_t>(kMortalPackedBinU32s));
                    mortal_obs_cont.allocate(
                        cu * static_cast<std::size_t>(kMortalPackedContFloats)
                    );
                }
            }
        } else {
            if (mortal_cap < need) {
                const auto ku =
                    static_cast<std::size_t>(std::clamp(keep_n, 0, std::max(0, mortal_cap)));
                mortal_cap = need;
                if (ku > 0U) {
                    grow_slab_preserve(
                        mortal_obs,
                        cu * static_cast<std::size_t>(kMortalObsFloats),
                        ku * static_cast<std::size_t>(kMortalObsFloats)
                    );
                } else {
                    mortal_obs.allocate(cu * static_cast<std::size_t>(kMortalObsFloats));
                }
            }
        }
    }

    void ensure_mortal_cap(int cap, bool packed = false) {
        ensure_mortal_p1_cap(cap, packed, 0);
        ensure_p2_cap(std::max(batch, 128), packed);
    }

    void ensure_p2_cap(int cap, bool packed = false) {
        const int need = std::max(1, cap);
        const std::size_t cu = static_cast<std::size_t>(need);
        if (p2_mask_cap < need) {
            p2_mask_cap = need;
            p2_mask46.allocate(cu * static_cast<std::size_t>(kMortalActSpace));
        }
        if (packed) {
            if (p2_packed_cap < need) {
                p2_packed_cap = need;
                p2_obs_bin.allocate(cu * static_cast<std::size_t>(kMortalPackedBinU32s));
                p2_obs_cont.allocate(cu * static_cast<std::size_t>(kMortalPackedContFloats));
            }
        } else {
            if (p2_cap < need) {
                p2_cap = need;
                p2_obs.allocate(cu * static_cast<std::size_t>(kMortalObsFloats));
            }
        }
    }

    void ensure_eps_cap(int cap, bool rel_attr_only = false) {
        const int need = std::max(batch, cap);
        if (eps_cap >= need && eps_bufs[0] != nullptr && eps_bufs[1] != nullptr &&
            eps_bufs[2] != nullptr && eps_bufs[0]->rel_attr_only == rel_attr_only) {
            return;
        }
        // Allocate fresh shared_ptr instances on capacity growth or rel_attr_only toggle so
        // existing zero-copy NumPy capsules pinned to old EpsilonBatchBuffers never dangle.
        std::array<std::shared_ptr<EpsilonBatchBuffers>, 3> fresh_bufs;
        for (std::size_t bi = 0U; bi < 3U; ++bi) {
            auto fresh = std::make_shared<EpsilonBatchBuffers>();
            const EpsBucketSpec& sp = kEpsDefaultBuckets[bi];
            fresh->ensure_capacity(need, sp.max_ev, sp.max_tr, sp.max_act, rel_attr_only);
            fresh_bufs[bi] = std::move(fresh);
        }
        for (std::size_t bi = 0U; bi < 3U; ++bi) {
            eps_bufs[bi] = std::move(fresh_bufs[bi]);
            eps_dirty_end[bi] = 0;
        }
        eps_cap = need;
    }

    void ensure_v71_cap(int cap) {
        const int need = std::max(batch, cap);
        if (v71_cap >= need) {
            return;
        }
        v71_cap = need;
        const std::size_t cu = static_cast<std::size_t>(need);
        v71_tokens_u16.allocate(cu * static_cast<std::size_t>(kV71TokenFloats));
        v71_cands_i8.allocate(cu * static_cast<std::size_t>(kV71CandFloats));
        v71_cand_words_u32.allocate(4U * cu * static_cast<std::size_t>(kV71MaxLegalCands));
        v71_cand_actions.allocate(cu * static_cast<std::size_t>(kV71MaxLegalCands));
        v71_n_legal.allocate(cu);
    }

    void ensure_opp_v72_cap(int cap) {
        const int need = std::max(batch, cap);
        if (opp_v72_cap >= need) {
            return;
        }
        opp_v72_cap = need;
        const std::size_t cu = static_cast<std::size_t>(need);
        const std::size_t evu = static_cast<std::size_t>(opp_max_events);
        opp_v72_tok_pad128.allocate(cu * 39U * 128U);
        if (hydra3::tpu_host::wire_has_tok_ext(opp_wire_version)) {
            opp_v72_tok_ext.allocate(
                cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73)
            );
        } else {
            opp_v72_tok_ext.reset();
        }
        if (hydra3::tpu_host::wire_has_cand_feat(opp_wire_version)) {
            opp_v72_cand_feat.allocate(
                cu * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73)
            );
        } else {
            opp_v72_cand_feat.reset();
        }
        opp_v72_events_u32.allocate(cu * evu);
        opp_v72_event_lens.allocate(cu);
        opp_v72_desc_bk.allocate(cu * 32U * 16U);
        opp_v72_legal_counts.allocate(cu);
        opp_v72_cand_actions.assign(cu * 32U, -1);
    }

    void ensure_opp_slabs(
        ExtOppKind kind,
        int cap,
        bool packed_mortal = false,
        bool eps_rel_attr = false
    ) {
        switch (kind) {
            case ExtOppKind::kMortal:
                ensure_mortal_cap(cap, packed_mortal);
                break;
            case ExtOppKind::kEpsilon:
                ensure_eps_cap(cap, eps_rel_attr);
                break;
            case ExtOppKind::kV71:
                ensure_v71_cap(cap);
                break;
            case ExtOppKind::kV72:
                ensure_opp_v72_cap(cap);
                break;
        }
    }
};

struct ExtHarvestResult {
    int n_quads_1v3 = 0;
    std::vector<double> quads_1v3_p;
    std::vector<double> quads_1v3_score;
    std::vector<double> quads_1v3_cv;

    int n_quads_3v1 = 0;
    std::vector<double> quads_3v1_p;
    std::vector<double> quads_3v1_score;
    std::vector<double> quads_3v1_cv;

    std::array<std::uint64_t, kExtCombatSlots> combat_1v3{};
    std::array<std::uint64_t, kExtCombatSlots> combat_3v1{};
    int games_finished = 0;
    int games_timed_out = 0;
};

struct MixedGameRecord {
    int quad = -1;
    std::uint8_t seat_o = 0U;
    std::array<std::uint8_t, 4> seat_policy{{0U, 1U, 1U, 1U}};
    std::array<std::uint8_t, 4> rank4{{0U, 0U, 0U, 0U}};
    std::array<std::int32_t, 4> score4{{25000, 25000, 25000, 25000}};
    std::array<float, 20> cv_o{};
};

static_assert(mahcu::kAivatChannels == 20, "MixedGameRecord::cv_o expects 20 AIVAT channels");

struct ExtHanchanSnap {
    mahcu::State state{};
    mahcu::u64 seed = 0;
    mahcu::u32 deal = 0;
    int quad = 0;
    int dir = 0;
    int seat = 0;
    std::uint32_t hanchan_flags = 0;
    std::array<std::uint8_t, 4> seat_policy{{0U, 1U, 1U, 1U}};
    bool valid = false;
};

struct ExtCohortTerminalResults {
    int batch = 0;
    std::vector<std::uint8_t> terminated;
    std::vector<std::uint8_t> rank4;
    std::vector<std::int32_t> score4;
    std::vector<std::int32_t> lane_quad;
    std::vector<std::int32_t> lane_dir;
    std::vector<std::int32_t> lane_seat;
    std::vector<std::int32_t> lane_step_count;
};
}  // namespace hydra3::tpu_ext
