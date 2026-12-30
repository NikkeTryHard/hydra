#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

void MahCuTpuPool::materialize_crn_forks_indexed(
    int dst_cohort,
    const i32* snap_indices,
    int num_roots,
    int k_branches,
    u64 pair_seed_base,
    bool encode_priv,
    bool skip_compact,
    int per_seat_draw_queues,
    bool encode_belief,
    bool resample_unseen_wall
) {
    check_cohort(dst_cohort);
    if (num_roots < 0 || k_branches < 1 ||
        static_cast<std::int64_t>(num_roots) * static_cast<std::int64_t>(k_branches) >
            static_cast<std::int64_t>(batch_)) {
        throw std::invalid_argument(
            "materialize_crn_forks_indexed: invalid num_roots/k_branches or N*k_branches > "
            "batch_per_cohort"
        );
    }
    if (num_roots > 0 && snap_indices == nullptr) {
        throw std::invalid_argument("materialize_crn_forks_indexed: null snap_indices");
    }
    const int snap_count = static_cast<int>(fork_snaps_.size());
    for (int i = 0; i < num_roots; ++i) {
        const int sidx = snap_indices[i];
        if (sidx < 0 || sidx >= snap_count) {
            throw std::out_of_range(
                "materialize_crn_forks_indexed: snap_indices out of [0, snap_count)"
            );
        }
    }
    const bool use_ps =
        (per_seat_draw_queues < 0) ? fork_per_seat_draw_queues_ : (per_seat_draw_queues != 0);

    auto& dst = states_[dst_cohort];
    auto& dsd = seeds_[dst_cohort];
    auto& ddl = deals_[dst_cohort];
    auto& bf = bufs_[dst_cohort];
    std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
    std::memset(bf.fork_frozen.ptr, 0, static_cast<std::size_t>(batch_));
    if (encode_priv && !encode_belief) {
        std::memset(bf.b1_cd1_u8.ptr, 0, static_cast<std::size_t>(batch_) * 4U * 37U);
        std::memset(bf.b2_wait_u64.ptr, 0, static_cast<std::size_t>(batch_) * 3U * sizeof(u64));
        std::memset(bf.b2_danger_u64.ptr, 0, static_cast<std::size_t>(batch_) * 3U * sizeof(u64));
    }
    std::atomic<int> total_tc{0};

    pool_.parallel_for_dynamic(num_roots, 4, [&](int lo, int hi) {
        int chunk_tc = 0;
        for (int i = lo; i < hi; ++i) {
            const int sidx = snap_indices[i];
            const u64 pseed = splitmix64(pair_seed_base + static_cast<u64>(i));
            const State& snap_st = fork_snaps_[static_cast<std::size_t>(sidx)];
            const u32 snap_dl = fork_snap_deals_[static_cast<std::size_t>(sidx)];
            const int lane0 = i * k_branches;
            for (int b = 0; b < k_branches; ++b) {
                const int lane = lane0 + b;
                if (b == 0) {
                    dst[lane0] = snap_st;
                    if (use_ps) {
                        vr2_detail::enable_per_seat_queues_on_state(tables_, rules_, dst[lane0]);
                    }
                    if (resample_unseen_wall) {
                        vr2_detail::resample_unseen_wall_on_state(
                            tables_,
                            rules_,
                            dst[lane0],
                            pseed
                        );
                    }
                } else {
                    dst[lane] = dst[lane0];
                }
                dsd[lane] = pseed;
                ddl[lane] = snap_dl;
                bf.prev_actor_seat.ptr[lane] = static_cast<i32>(snap_st.current_player);
                bf.is_terminated.ptr[lane] = snap_st.terminated ? 1U : 0U;
                bf.dead_cleared.ptr[lane] = snap_st.terminated ? 1U : 0U;
                bf.fork_frozen.ptr[lane] = 0U;
                bf.term_done.ptr[lane] = 0U;
                bf.kyoku_done.ptr[lane] = 0U;
                bf.kyoku_open_mask.ptr[lane] = 0U;
                bf.step_call_opp.ptr[lane] = 0U;
                bf.step_call_chosen.ptr[lane] = 0U;
                bf.step_riichi_opp.ptr[lane] = 0U;
                bf.step_riichi_ch.ptr[lane] = 0U;
                bf.step_win_legal.ptr[lane] = 0U;
                bf.step_win_chosen.ptr[lane] = 0U;
                bf.step_ron.ptr[lane] = 0U;
                bf.step_tsumo.ptr[lane] = 0U;
                for (int p = 0; p < 4; ++p) {
                    bf.kyoku_dama_win_mask.ptr[lane * 4 + p] = 0U;
                    bf.kyoku_open_win_mask.ptr[lane * 4 + p] = 0U;
                    bf.term_rank4.ptr[lane * 4 + p] = 0;
                    bf.rewards4.ptr[lane * 4 + p] = 0.0F;
                    bf.ds4_pts.ptr[lane * 4 + p] = 0.0F;
                }
                if (enable_aivat_vr2_ || aivat_v28_) {
                    reset_aivat_lane(dst_cohort, lane);
                }
                if (emit_draw_cv37_) {
                    zero_draw_cv37_lane(bf, lane);
                }
                if (b == 0) {
                    encode_game_into_scratch(
                        dst_cohort,
                        lane0,
                        encode_priv,
                        nullptr,
                        nullptr,
                        encode_belief
                    );
                } else {
                    copy_encoded_lane(bf, lane0, lane, encode_priv, encode_belief);
                    bf.quad_gen.ptr[lane] =
                        static_cast<i32>(game_gen_[dst_cohort][lane] & 0x7FFFFFFFULL);
                }
                chunk_tc += bf.legal_counts.ptr[lane];
            }
        }
        total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
    });

    const int active_lanes = num_roots * k_branches;
    for (int g = active_lanes; g < batch_; ++g) {
        bf.legal_counts.ptr[g] = 0;
        bf.call_opp_u8.ptr[g] = 0U;
        bf.riichi_opp_u8.ptr[g] = 0U;
        bf.win_opp_u8.ptr[g] = 0U;
        bf.term_done.ptr[g] = 0U;
        bf.kyoku_done.ptr[g] = 0U;
        bf.kyoku_open_mask.ptr[g] = 0U;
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
        std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
        if (bf.cand_feat.ptr != nullptr) {
            std::memset(
                bf.cand_feat.ptr +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                0,
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
        bf.is_terminated.ptr[g] = 1U;
        bf.dead_cleared.ptr[g] = 1U;
        bf.fork_frozen.ptr[g] = 0U;
        dst[g].terminated = true;
        if (enable_aivat_vr2_ || aivat_v28_) {
            zero_aivat_lane_outputs(bf, g);
        }
        if (emit_draw_cv37_) {
            zero_draw_cv37_lane(bf, g);
        }
    }
    if (!skip_compact) {
        compact_descriptors(dst_cohort);
    } else {
        bf.actual_tc = total_tc.load(std::memory_order_relaxed);
        bf.overflow_count = 0;
    }
}

// VR-2 Channel-20 Imaginary Opening-Deal Reshuffle & PrivQ Packet Encoder:
// Reshuffles every newly-started kyoku in `cohort` (kyoku_done != 0 && term_done == 0, or all
// valid opening-deal lanes when only_kyoku_done=false) into `imag_deal_m` i.i.d. Philox-4x32-10
// 136-tile opening deals (or paired 68-swap antithetic deals when imag_deal_anti=true) and
// encodes [N_imag, 39, 128] (tok_pub / pad128 alias), [N_imag, 39, 16] (priv_extra),
// [N_imag, 72] events_u32, and [N_imag] event_lens in parallel.
void MahCuTpuPool::materialize_imag_deals_into(
    int cohort,
    int imag_deal_m,
    u64 seed,
    ImagDealBatch& out,
    bool include_real,
    bool only_kyoku_done,
    bool store_states,
    int antithetic_override
) {
    check_cohort(cohort);
    if (imag_deal_m < 0 || (imag_deal_m == 0 && !include_real)) {
        throw std::invalid_argument(
            "materialize_imag_deals: imag_deal_m must be positive (or >= 0 with include_real)"
        );
    }
    const bool use_anti = (antithetic_override < 0) ? imag_deal_anti_ : (antithetic_override != 0);
    const auto& st = states_[cohort];
    const auto& bf = bufs_[cohort];
    std::vector<i32> gids;
    gids.reserve(static_cast<std::size_t>(batch_));
    for (int g = 0; g < batch_; ++g) {
        if (only_kyoku_done && (bf.kyoku_done.ptr[g] == 0U || bf.term_done.ptr[g] != 0U)) {
            continue;
        }
        if (!vr2_detail::is_valid_opening_deal_state(st[g])) {
            continue;
        }
        gids.push_back(g);
    }
    const int n_kyoku = static_cast<int>(gids.size());
    const std::int64_t stride64 =
        static_cast<std::int64_t>(imag_deal_m) + (include_real ? 1LL : 0LL);
    const std::int64_t n_imag64 = static_cast<std::int64_t>(n_kyoku) * stride64;
    if (n_imag64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("materialize_imag_deals: n_kyoku * stride overflows int");
    }
    const int stride = static_cast<int>(stride64);
    const int n_imag = static_cast<int>(n_imag64);
    out.n_kyoku = n_kyoku;
    out.n_imag = n_imag;
    out.imag_deal_m = imag_deal_m;
    out.include_real = include_real;
    out.ensure(n_imag, wire_version_);
    if (store_states) {
        out.states.resize(static_cast<std::size_t>(n_imag));
    } else {
        out.states.clear();
    }
    if (n_imag == 0) {
        return;
    }
    const u64 step_salt =
        (static_cast<u64>(static_cast<u32>(cohort)) << 32U) ^ static_cast<u64>(n_kyoku);
    pool_.parallel_for_dynamic(n_imag, 8, [&](int lo, int hi) {
        for (int row = lo; row < hi; ++row) {
            const int k = row / stride;
            const int d = row - k * stride;
            const int g = gids[static_cast<std::size_t>(k)];
            const State& real_st = st[g];
            const bool is_real = include_real && (d == 0);
            const u32 draw_m = static_cast<u32>(include_real ? d : (d + 1));

            State local_st;
            const State* enc_st = &real_st;
            if (!is_real) {
                vr2_detail::reshuffle_opening_deal_state(
                    tables_,
                    rules_,
                    real_st,
                    seed,
                    step_salt,
                    k,
                    draw_m,
                    local_st,
                    use_anti
                );
                enc_st = &local_st;
            }
            if (store_states) {
                out.states[static_cast<std::size_t>(row)] = *enc_st;
            }
            encode_imag_row(
                *enc_st,
                out,
                row,
                cohort,
                -1,
                g,
                static_cast<i32>(real_st.round.dealer),
                is_real ? 0 : static_cast<i32>(draw_m)
            );
        }
    });
}

std::unique_ptr<ImagDealBatch> MahCuTpuPool::materialize_imag_deals(
    int cohort,
    int imag_deal_m,
    u64 seed,
    bool include_real,
    bool only_kyoku_done,
    bool store_states,
    int antithetic_override
) {
    auto out = std::make_unique<ImagDealBatch>();
    materialize_imag_deals_into(
        cohort,
        imag_deal_m,
        seed,
        *out,
        include_real,
        only_kyoku_done,
        store_states,
        antithetic_override
    );
    return out;
}

// Rollout-wide lightweight kyoku-start capture for a single end-of-rollout TPU privq_ema pass.
void MahCuTpuPool::clear_imag_deals() noexcept {
    imag_snaps_.clear();
    imag_snap_meta_.clear();
}

int MahCuTpuPool::imag_deal_snap_count() const noexcept {
    return static_cast<int>(imag_snaps_.size());
}

int MahCuTpuPool::capture_imag_deals(int cohort, int tick_meta) {
    check_cohort(cohort);
    const auto& st = states_[cohort];
    const auto& bf = bufs_[cohort];
    int added = 0;
    for (int g = 0; g < batch_; ++g) {
        if (bf.kyoku_done.ptr[g] == 0U || bf.term_done.ptr[g] != 0U) {
            continue;
        }
        const State& s = st[g];
        if (!vr2_detail::is_valid_opening_deal_state(s)) {
            continue;
        }
        imag_snaps_.push_back(s);
        imag_snap_meta_.push_back(static_cast<i32>(cohort));
        imag_snap_meta_.push_back(static_cast<i32>(g));
        imag_snap_meta_.push_back(static_cast<i32>(tick_meta));
        imag_snap_meta_.push_back(static_cast<i32>(s.round.dealer));
        ++added;
    }
    return added;
}

ImagDealBatch& MahCuTpuPool::materialize_captured_imag_deals(
    int imag_deal_m,
    u64 seed,
    bool include_real,
    bool store_states,
    int antithetic_override
) {
    if (imag_deal_m < 0 || (imag_deal_m == 0 && !include_real)) {
        throw std::invalid_argument(
            "materialize_captured_imag_deals: imag_deal_m must be positive (or >= 0 with "
            "include_real)"
        );
    }
    const bool use_anti = (antithetic_override < 0) ? imag_deal_anti_ : (antithetic_override != 0);
    const int n_kyoku = static_cast<int>(imag_snaps_.size());
    const std::int64_t stride64 =
        static_cast<std::int64_t>(imag_deal_m) + (include_real ? 1LL : 0LL);
    const std::int64_t n_imag64 = static_cast<std::int64_t>(n_kyoku) * stride64;
    if (n_imag64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(
            "materialize_captured_imag_deals: n_kyoku * stride overflows int"
        );
    }
    const int stride = static_cast<int>(stride64);
    const int n_imag = static_cast<int>(n_imag64);
    auto& out = captured_imag_buf_;
    out.n_kyoku = n_kyoku;
    out.n_imag = n_imag;
    out.imag_deal_m = imag_deal_m;
    out.include_real = include_real;
    out.ensure(n_imag, wire_version_);
    if (store_states) {
        out.states.resize(static_cast<std::size_t>(n_imag));
    } else {
        out.states.clear();
    }
    if (n_imag == 0) {
        return out;
    }
    const u64 step_salt = 0x1A6DEA1ULL ^ static_cast<u64>(n_kyoku);
    pool_.parallel_for_dynamic(n_imag, 8, [&](int lo, int hi) {
        for (int row = lo; row < hi; ++row) {
            const int k = row / stride;
            const int d = row - k * stride;
            const std::size_t ku = static_cast<std::size_t>(k);
            const State& real_st = imag_snaps_[ku];
            const i32 src_c = imag_snap_meta_[ku * 4U + 0U];
            const i32 src_g = imag_snap_meta_[ku * 4U + 1U];
            const i32 src_t = imag_snap_meta_[ku * 4U + 2U];
            const i32 dealer = imag_snap_meta_[ku * 4U + 3U];
            const bool is_real = include_real && (d == 0);
            const u32 draw_m = static_cast<u32>(include_real ? d : (d + 1));

            State local_st;
            const State* enc_st = &real_st;
            if (!is_real) {
                vr2_detail::reshuffle_opening_deal_state(
                    tables_,
                    rules_,
                    real_st,
                    seed,
                    step_salt,
                    k,
                    draw_m,
                    local_st,
                    use_anti
                );
                enc_st = &local_st;
            }
            if (store_states) {
                out.states[static_cast<std::size_t>(row)] = *enc_st;
            }
            encode_imag_row(
                *enc_st,
                out,
                row,
                src_c,
                src_t,
                src_g,
                dealer,
                is_real ? 0 : static_cast<i32>(draw_m)
            );
        }
    });
    return out;
}

}  // namespace hydra3::tpu_host
