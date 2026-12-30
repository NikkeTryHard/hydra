#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

MahCuTpuPool::MahCuTpuPool(
    const std::string& tables_dir,
    int batch_per_cohort,
    int num_cohorts,
    int num_threads,
    u64 seed,
    int rank,
    int tc_mult,
    bool privq_factorization_a,
    int crn_group,
    bool fork_per_seat_draw_queues,
    bool enable_aivat_vr2,
    int wire_version,
    bool packed_tok_pub
)
    : batch_(validate_positive("batch_per_cohort", batch_per_cohort)),
      num_cohorts_(validate_positive("num_cohorts", num_cohorts)),
      tc_mult_(validate_positive("tc_mult", tc_mult)),
      base_seed_(seed),
      rank_(rank),
      crn_group_(crn_group),
      fork_per_seat_draw_queues_(fork_per_seat_draw_queues),
      enable_aivat_vr2_(enable_aivat_vr2),
      wire_version_(validate_wire_version(wire_version)),
      max_events_(max_events_for_wire(wire_version_)),
      packed_tok_pub_(packed_tok_pub),
      pool_(
          num_threads > 0 ? num_threads
                          : std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
      ) {
    validate_packed_tok_pub(wire_version_, packed_tok_pub_);
    if (static_cast<std::int64_t>(batch_) * static_cast<std::int64_t>(tc_mult_) >
        static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("MahCuTpuPool: batch_per_cohort * tc_mult overflows int");
    }
    if (crn_group_ != 1 && crn_group_ != 4) {
        throw std::invalid_argument("MahCuTpuPool: crn_group must be 1 or 4");
    }
    if (crn_group_ == 4 && (batch_ % 4) != 0) {
        throw std::invalid_argument(
            "MahCuTpuPool: crn_group=4 requires batch_per_cohort divisible by 4"
        );
    }
    std::string err;
    if (!load_tables(tables_dir, table_set_, err)) {
        throw std::runtime_error("Failed to load MahCu tables from " + tables_dir + ": " + err);
    }
    tables_ = table_set_.view;
    rules_ = RuleConfig::tenhou_houou();
    ecfg_.rules = rules_;
    ecfg_.fused_riichi = true;
    ecfg_.crn_round_wall_key = true;
    ecfg_.per_seat_draw_queues = false;
    meta_ = V72EncodeMeta{};
    meta_.privq_factorization_a = privq_factorization_a;
    aivat_v28_cfg_.vgrp = nullptr;
    aivat_v28_cfg_.vgrp_rules = vr2_detail::vgrp_rules_from_rule_config(rules_, 7);
    aivat_v28_cfg_.use_red_fives = rules_.use_red_fives;
    aivat_v28_cfg_.vgrp_gen = 0U;
    aivat_v28_cfg_.refresh_u4_bits();

    states_.resize(static_cast<std::size_t>(num_cohorts_));
    seeds_.resize(static_cast<std::size_t>(num_cohorts_));
    deals_.resize(static_cast<std::size_t>(num_cohorts_));
    game_gen_.resize(static_cast<std::size_t>(num_cohorts_));
    bufs_.resize(static_cast<std::size_t>(num_cohorts_));
    if (enable_aivat_vr2_) {
        aivat_states_.resize(static_cast<std::size_t>(num_cohorts_));
        aivat_kyoku_accum_.resize(static_cast<std::size_t>(num_cohorts_));
        aivat_util_cache_.resize(static_cast<std::size_t>(num_cohorts_));
    }

    for (int c = 0; c < num_cohorts_; ++c) {
        states_[c].resize(static_cast<std::size_t>(batch_));
        seeds_[c].resize(static_cast<std::size_t>(batch_));
        deals_[c].assign(static_cast<std::size_t>(batch_), 0U);
        game_gen_[c].assign(static_cast<std::size_t>(batch_), 0ULL);
        bufs_[c].init(batch_, tc_mult_, enable_aivat_vr2_, wire_version_, packed_tok_pub_);
        if (enable_aivat_vr2_) {
            aivat_states_[c].resize(static_cast<std::size_t>(batch_) * 4U);
            aivat_kyoku_accum_[c].assign(
                static_cast<std::size_t>(batch_) * 4U * static_cast<std::size_t>(kAivatChannels),
                0.0F
            );
            aivat_util_cache_[c].assign(
                static_cast<std::size_t>(batch_),
                vr2_detail::AivatScoreUtilCache{}
            );
        }
    }
}

void MahCuTpuPool::reset_cohort(
    int cohort,
    bool encode_priv,
    bool skip_compact,
    bool encode_belief
) {
    check_cohort(cohort);
    auto& st = states_[cohort];
    auto& sd = seeds_[cohort];
    auto& dl = deals_[cohort];
    auto& gg = game_gen_[cohort];
    auto& bf = bufs_[cohort];
    std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
    if (encode_priv && !encode_belief) {
        // Keep belief slabs deterministically zeroed on cohort reset if reused, while skipping
        // all per-step belief target scanning and writes in step_and_encode.
        std::memset(bf.b1_cd1_u8.ptr, 0, static_cast<std::size_t>(batch_) * 4U * 37U);
        std::memset(bf.b2_wait_u64.ptr, 0, static_cast<std::size_t>(batch_) * 3U * sizeof(u64));
        std::memset(bf.b2_danger_u64.ptr, 0, static_cast<std::size_t>(batch_) * 3U * sizeof(u64));
    }
    std::atomic<int> total_tc{0};

    pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
        int chunk_tc = 0;
        for (int g = lo; g < hi; ++g) {
            reset_lane_crn(cohort, g, st[g], sd[g], dl[g], gg[g]);
            bf.prev_actor_seat.ptr[g] = static_cast<i32>(st[g].current_player);
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
            bf.kyoku_open_mask.ptr[g] = 0U;
            bf.is_terminated.ptr[g] = 0U;
            bf.dead_cleared.ptr[g] = 0U;
            bf.fork_frozen.ptr[g] = 0U;
            bf.step_call_opp.ptr[g] = 0U;
            bf.step_call_chosen.ptr[g] = 0U;
            bf.step_riichi_opp.ptr[g] = 0U;
            bf.step_riichi_ch.ptr[g] = 0U;
            bf.step_win_legal.ptr[g] = 0U;
            bf.step_win_chosen.ptr[g] = 0U;
            bf.step_ron.ptr[g] = 0U;
            bf.step_tsumo.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
                bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
                bf.term_rank4.ptr[g * 4 + p] = 0;
                bf.rewards4.ptr[g * 4 + p] = 0.0F;
                bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
            }
            if (enable_aivat_vr2_ || aivat_v28_) {
                reset_aivat_lane(cohort, g);
            }
            if (emit_draw_cv37_) {
                zero_draw_cv37_lane(bf, g);
            }
            encode_game_into_scratch(cohort, g, encode_priv, nullptr, nullptr, encode_belief);
            chunk_tc += bf.legal_counts.ptr[g];
        }
        total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
    });
    if (!skip_compact) {
        compact_descriptors(cohort);
    } else {
        bf.actual_tc = total_tc.load(std::memory_order_relaxed);
        bf.overflow_count = 0;
    }
}

// Duplicate-deal quad reset for low-variance held-out evaluation (4 games per quad
// share identical wall seed and crn_round_wall_key across seat rotations 0..3).
// Exact 1:1 CUDA eval_quad_seed parity (v72_eval_stats.hpp:16-25) with ADR-V72-038 indep_dir_seeds.
void MahCuTpuPool::reset_eval_quads(
    int cohort,
    u64 eval_seed,
    u64 quad_offset,
    bool encode_priv,
    bool skip_compact,
    bool swap_seats,
    bool indep_dir_seeds
) {
    check_cohort(cohort);
    if ((batch_ % 4) != 0) {
        throw std::invalid_argument("reset_eval_quads: batch_per_cohort must be a multiple of 4");
    }
    auto& st = states_[cohort];
    auto& sd = seeds_[cohort];
    auto& dl = deals_[cohort];
    auto& bf = bufs_[cohort];
    std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
    std::atomic<int> total_tc{0};
    const u64 dir_salt =
        (indep_dir_seeds && swap_seats) ? 0x3F1B72D19E3779B9ULL : 0x00000000E7A172D1ULL;
    const u64 base_mixed = mix_u64(eval_seed ^ dir_salt);

    pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
        int chunk_tc = 0;
        for (int g = lo; g < hi; ++g) {
            const int quad_1based = static_cast<int>(quad_offset + static_cast<u64>(g / 4)) + 1;
            sd[g] = lane_seed(base_mixed, quad_1based);
            dl[g] = 0U;
            reset_with_seed(tables_, st[g], sd[g], dl[g], ecfg_);
            bf.prev_actor_seat.ptr[g] = static_cast<i32>(st[g].current_player);
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
            bf.kyoku_open_mask.ptr[g] = 0U;
            bf.is_terminated.ptr[g] = 0U;
            bf.dead_cleared.ptr[g] = 0U;
            bf.fork_frozen.ptr[g] = 0U;
            bf.step_call_opp.ptr[g] = 0U;
            bf.step_call_chosen.ptr[g] = 0U;
            bf.step_riichi_opp.ptr[g] = 0U;
            bf.step_riichi_ch.ptr[g] = 0U;
            bf.step_win_legal.ptr[g] = 0U;
            bf.step_win_chosen.ptr[g] = 0U;
            bf.step_ron.ptr[g] = 0U;
            bf.step_tsumo.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
                bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
                bf.term_rank4.ptr[g * 4 + p] = 0;
                bf.rewards4.ptr[g * 4 + p] = 0.0F;
                bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
            }
            if (enable_aivat_vr2_ || aivat_v28_) {
                reset_aivat_lane(cohort, g);
            }
            if (emit_draw_cv37_) {
                zero_draw_cv37_lane(bf, g);
            }
            encode_game_into_scratch(cohort, g, encode_priv);
            chunk_tc += bf.legal_counts.ptr[g];
        }
        total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
    });
    if (!skip_compact) {
        compact_descriptors(cohort);
    } else {
        bf.actual_tc = total_tc.load(std::memory_order_relaxed);
        bf.overflow_count = 0;
    }
}

// Reset every lane in `cohort` to the exact start of the specified kyoku with a fresh
// shuffled wall for H3GRP2 v2 Stage-2 Markov Fresh-Wall Branching.
void MahCuTpuPool::reset_cohort_from_kyoku_specs(
    int cohort,
    const KyokuSpecArrays& specs,
    bool encode_priv,
    bool skip_compact
) {
    check_cohort(cohort);
    validate_kyoku_specs(specs);
    auto& bf = bufs_[cohort];
    std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
    std::atomic<int> total_tc{0};
    pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
        int chunk_tc = 0;
        for (int g = lo; g < hi; ++g) {
            reset_single_lane_from_kyoku_spec(cohort, g, g, specs, encode_priv);
            chunk_tc += bf.legal_counts.ptr[g];
        }
        total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
    });
    if (!skip_compact) {
        compact_descriptors(cohort);
    } else {
        bf.actual_tc = total_tc.load(std::memory_order_relaxed);
        bf.overflow_count = 0;
    }
}

// Reset a subset of lanes `lane_ids[0..n_specs-1]` in `cohort` to fresh kyoku specs so
// finished Stage-2 Markov branches immediately refill with 100% lane utilization.
void MahCuTpuPool::reset_lanes_from_kyoku_specs(
    int cohort,
    const i32* lane_ids,
    int n_specs,
    const KyokuSpecArrays& specs,
    bool encode_priv,
    bool skip_compact
) {
    check_cohort(cohort);
    if (n_specs <= 0) {
        return;
    }
    if (lane_ids == nullptr) {
        throw std::invalid_argument("reset_lanes_from_kyoku_specs: lane_ids must not be null");
    }
    validate_kyoku_specs(specs);
    for (int i = 0; i < n_specs; ++i) {
        const int g = lane_ids[i];
        if (g < 0 || g >= batch_) {
            throw std::out_of_range("reset_lanes_from_kyoku_specs: lane_id out of range");
        }
    }
    auto& bf = bufs_[cohort];
    auto run_range = [&](int lo, int hi) {
        for (int i = lo; i < hi; ++i) {
            reset_single_lane_from_kyoku_spec(cohort, lane_ids[i], i, specs, encode_priv);
        }
    };
    if (n_specs >= 16) {
        pool_.parallel_for_dynamic(n_specs, 4, run_range);
    } else {
        run_range(0, n_specs);
    }
    if (!skip_compact) {
        compact_descriptors(cohort);
    } else {
        int tot = 0;
        for (int g = 0; g < batch_; ++g) {
            tot += bf.legal_counts.ptr[g];
        }
        bf.actual_tc = tot;
        bf.overflow_count = 0;
    }
}

// Step all games in `cohort` using external action IDs (0..124) in `actions_ext[batch_]`,
// recording terminal/kyoku outcomes and combat style telemetry BEFORE auto-reset.
// Wave-8.5C:
//   - `skip_compact=true` skips serial `compact_descriptors()` while keeping `desc_bk` +
//     `cand_action_id_bk[B, 32]` + `call_opp_u8/riichi_opp_u8/win_opp_u8` 100% populated.
//   - Tracks per-lane `dead_cleared` so already-terminated lanes skip encoding AND skip
//     redundant 512 B `memset(desc_bk, 0, 512)` on every subsequent eval/fork tail step.
int MahCuTpuPool::step_and_encode(
    int cohort,
    const i32* actions_ext,
    bool encode_priv,
    bool auto_reset,
    bool skip_compact,
    bool stop_at_kyoku,
    bool compute_aivat,
    bool encode_belief,
    bool ch_local_input,
    const u8* hero_seat_mask,
    StepStatsOut* out_stats
) {
    return step_and_encode_impl(
        cohort,
        actions_ext,
        StepEncodeOpts{
            encode_priv,
            auto_reset,
            skip_compact,
            stop_at_kyoku,
            compute_aivat,
            encode_belief,
            ch_local_input
        },
        RawKStageSpec{},
        nullptr,
        hero_seat_mask,
        out_stats
    );
}

// Single GIL-released step + optional in-L1d raw-K staging + deterministic 2-bucket flat pack.
// - When seat_is_minor == nullptr && replacement_seat_is_minor == nullptr &&
//   b_maj >= batch_ && b_min == 0, fuses step, raw-K staging, and flat pack in ONE WorkPool
//   dispatch (direct_maj).
// - When seat_is_minor != nullptr (league mode, including per_seat_mask [B, 4] and optional
//   replacement_seat_is_minor [B, 4] for auto-reset term_done lanes), runs a TRUE single-
//   WorkPool-dispatch 2-phase pipeline with an in-pool spin barrier (0 extra futex wakes,
//   ~0.2 us thread-0 prefix sum, 0-byte parity with separate calls).
StepPackFlatResult MahCuTpuPool::step_encode_and_pack_flat_u32(
    int cohort,
    const i32* actions_ext,
    const u8* seat_is_minor,
    bool per_seat_mask,
    int b_maj,
    int b_min,
    const StepEncodeOpts& step_opts,
    const RawKStageSpec& stage,
    i32* comb_out,
    const u8* replacement_seat_is_minor,
    const u8* hero_seat_mask,
    StepStatsOut* out_stats
) {
    check_cohort(cohort);
    if (seat_is_minor == nullptr && replacement_seat_is_minor != nullptr) {
        throw std::invalid_argument(
            "step_encode_and_pack_flat_u32: replacement_seat_is_minor requires seat_is_minor"
        );
    }
    auto& bf = bufs_[cohort];
    auto& fb = bf.get_flat_part_buf(b_maj, b_min);
    const bool direct_maj = (seat_is_minor == nullptr) && (replacement_seat_is_minor == nullptr) &&
        (b_maj >= batch_) && (b_min == 0);
    if (direct_maj) {
        const int actual_tc = step_and_encode_impl(
            cohort,
            actions_ext,
            step_opts,
            stage,
            &fb,
            hero_seat_mask,
            out_stats
        );
        if (comb_out != nullptr) {
            for (int g = 0; g < batch_; ++g) {
                comb_out[g] = static_cast<i32>(g);
            }
        }
        return StepPackFlatResult{actual_tc, &fb};
    }

    const int actual_tc = step_and_encode_two_phase_flat_part_impl(
        cohort,
        actions_ext,
        seat_is_minor,
        replacement_seat_is_minor,
        per_seat_mask,
        fb,
        step_opts,
        stage,
        comb_out,
        hero_seat_mask,
        out_stats
    );
    return StepPackFlatResult{actual_tc, &fb};
}

StepPackFlatSplitResult MahCuTpuPool::step_encode_and_pack_flat_split(
    int cohort,
    const i32* actions_ext,
    const u8* seat_is_minor,
    bool per_seat_mask,
    int b_maj,
    int b_min,
    const StepEncodeOpts& step_opts,
    const RawKStageSpec& stage,
    i32* comb_out,
    const u8* replacement_seat_is_minor,
    const u8* hero_seat_mask,
    StepStatsOut* out_stats
) {
    const StepPackFlatResult r = step_encode_and_pack_flat_u32(
        cohort,
        actions_ext,
        seat_is_minor,
        per_seat_mask,
        b_maj,
        b_min,
        step_opts,
        stage,
        comb_out,
        replacement_seat_is_minor,
        hero_seat_mask,
        out_stats
    );
    return StepPackFlatSplitResult{r.actual_tc, make_flat_part_split_view(r.fb)};
}

// Single-barrier 2-phase step + in-L1d raw-K staging + deterministic 4-bucket (3-opp) flat
// pack matching _try_pack_flat_part_3opp_host bit-for-bit (eliminates the 2nd WorkPool barrier
// and Python np.flatnonzero/sorted overhead once multi-opponent FCP league activates).
StepPackFlat4Result MahCuTpuPool::step_encode_and_pack_flat_3opp_u32(
    int cohort,
    const StepPack3OppArgs& args
) {
    check_cohort(cohort);
    auto& bf = bufs_[cohort];
    auto& fb = bf.get_flat_part4_buf(args.b_h, args.b_o0, args.b_o1, args.b_o2);
    std::array<i32, 3> b_slots = args.default_palette;
    int n_strag = 0;
    const int actual_tc =
        step_and_encode_two_phase_flat_part4_impl(cohort, fb, args, b_slots, n_strag);
    return StepPackFlat4Result{actual_tc, &fb, b_slots, n_strag};
}

StepPackFlat4SplitResult MahCuTpuPool::step_encode_and_pack_flat_3opp_split(
    int cohort,
    const StepPack3OppArgs& args
) {
    const StepPackFlat4Result r = step_encode_and_pack_flat_3opp_u32(cohort, args);
    return StepPackFlat4SplitResult{
        r.actual_tc,
        make_flat_part4_split_view(r.fb),
        r.b_slots,
        r.n_strag
    };
}

}  // namespace hydra3::tpu_host
