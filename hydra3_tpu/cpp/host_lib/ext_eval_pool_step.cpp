#include "ext_eval_pool_tpu.hpp"

namespace hydra3::tpu_ext {

void ExtEvalPool::step_and_prepare_indexed(
    int cohort_idx,
    ExtOppKind expected_opp,
    const std::int32_t* hero_cand_idx,
    int hero_len,
    const std::int32_t* opp_cand_idx,
    int opp_len,
    const std::vector<int>& b_hero_buckets,
    const std::vector<int>& b_opp_buckets,
    bool allow_pause_neg1
) {
    check_cohort(cohort_idx);
    const std::lock_guard<std::mutex> coh_lock(cohort_mu_[static_cast<std::size_t>(cohort_idx)]);
    const std::lock_guard<std::mutex> exec_lock(exec_mu_);
    const ExtOppKind cur_kind = opp_kind_.load(std::memory_order_acquire);
    if (cur_kind != expected_opp) {
        throw std::logic_error(
            std::string("step_and_prepare_") + ext_opp_kind_name(expected_opp) +
            " called when opp_type == " + ext_opp_kind_name(cur_kind)
        );
    }
    ExtCohort& coh = cohorts_[static_cast<std::size_t>(cohort_idx)];
    if (coh.cohort_done) {
        return;
    }

    apply_hero_cand_actions(coh, hero_cand_idx, hero_len, allow_pause_neg1);

    if (coh.n_opp > 0) {
        if (opp_cand_idx == nullptr || opp_len < coh.n_opp) {
            throw std::invalid_argument(
                "step_and_prepare: opp_cand_idx must be non-null with length >= n_opp"
            );
        }
        if (expected_opp == ExtOppKind::kEpsilon) {
            auto apply_eps_bucket = [&](const EpsilonBatchBuffers& eb, int slot_base, int n_slots) {
                for (int i = 0; i < n_slots; ++i) {
                    const auto iu = static_cast<std::size_t>(i);
                    const int slot = slot_base + i;
                    const int g = coh.opp_nn_lanes[static_cast<std::size_t>(slot)];
                    const int na = eb.n_actions[iu];
                    int act = -1;
                    if (na > 0) {
                        const int idx = std::clamp(static_cast<int>(opp_cand_idx[slot]), 0, na - 1);
                        act = eb.cand_mahcu_actions
                                  [iu * static_cast<std::size_t>(eb.max_act) +
                                   static_cast<std::size_t>(idx)];
                    }
                    coh.lane_action[static_cast<std::size_t>(g)] = act;
                }
            };
            apply_eps_bucket(
                *coh.eps_bufs[static_cast<std::size_t>(coh.eps_active_bucket)],
                0,
                coh.n_opp_main
            );
            if (coh.n_opp_strag > 0 && coh.eps_strag_bucket >= 0) {
                apply_eps_bucket(
                    *coh.eps_bufs[static_cast<std::size_t>(coh.eps_strag_bucket)],
                    coh.n_opp_main,
                    coh.n_opp_strag
                );
            }
        } else if (expected_opp == ExtOppKind::kV71) {
            for (int slot = 0; slot < coh.n_opp; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.opp_nn_lanes[su];
                const int nl = static_cast<int>(coh.v71_n_legal.ptr[su]);
                int act = -1;
                if (nl > 0) {
                    const int idx = std::clamp(static_cast<int>(opp_cand_idx[slot]), 0, nl - 1);
                    act = coh.v71_cand_actions.ptr
                              [su * static_cast<std::size_t>(kV71MaxLegalCands) +
                               static_cast<std::size_t>(idx)];
                }
                coh.lane_action[static_cast<std::size_t>(g)] = act;
            }
        } else {
            for (int slot = 0; slot < coh.n_opp; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.opp_nn_lanes[su];
                const int nl = static_cast<int>(coh.opp_v72_legal_counts.ptr[su]);
                int act = -1;
                if (nl > 0) {
                    const int idx = std::clamp(static_cast<int>(opp_cand_idx[slot]), 0, nl - 1);
                    act = coh.opp_v72_cand_actions
                              [su * static_cast<std::size_t>(kExtV72MaxCands) +
                               static_cast<std::size_t>(idx)];
                }
                coh.lane_action[static_cast<std::size_t>(g)] = act;
            }
        }
    }

    step_commit_refill_locked(coh);
    prepare_cohort_loop_locked(coh, b_hero_buckets, b_opp_buckets);
}

ExtHarvestResult ExtEvalPool::get_finished_quad_aivat_and_combat() const {
    const std::lock_guard<std::mutex> lock(queue_mu_);
    ExtHarvestResult out{};
    out.combat_1v3 = combat_[0];
    out.combat_3v1 = combat_[1];
    out.games_finished = games_finished_;
    out.games_timed_out = std::max(0, total_games_target_ - games_finished_);

    const bool require_coupled_pair = bidirectional_ && !indep_dir_seeds_;
    auto quad_ready = [&](int d, std::size_t q) -> bool {
        if (require_coupled_pair) {
            return (qseats_[0][q].seen_mask == 0xFU) && (qseats_[1][q].seen_mask == 0xFU);
        }
        return qseats_[static_cast<std::size_t>(d)][q].seen_mask == 0xFU;
    };

    auto emit_dir = [&](int d,
                        int& n_out,
                        std::vector<double>& p_out,
                        std::vector<double>& sc_out,
                        std::vector<double>& cv_out) {
        const auto& vec = qseats_[static_cast<std::size_t>(d)];
        n_out = 0;
        for (std::size_t q = 0U; q < vec.size(); ++q) {
            if (quad_ready(d, q)) {
                ++n_out;
            }
        }
        p_out.assign(static_cast<std::size_t>(n_out) * 4U, 0.0);
        sc_out.assign(static_cast<std::size_t>(n_out), 0.0);
        cv_out.assign(
            static_cast<std::size_t>(n_out) * static_cast<std::size_t>(mahcu::kAivatChannels),
            0.0
        );
        int idx = 0;
        for (std::size_t q = 0U; q < vec.size(); ++q) {
            if (!quad_ready(d, q)) {
                continue;
            }
            const auto& qs = vec[q];
            const auto iu = static_cast<std::size_t>(idx);
            double sc = 0.0;
            for (int s = 0; s < 4; ++s) {
                const int rk = std::min(3, static_cast<int>(qs.rank[s]));
                p_out[iu * 4U + static_cast<std::size_t>(rk)] += 0.25;
                sc += static_cast<double>(qs.score[s]);
                if (use_aivat_) {
                    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                        cv_out
                            [iu * static_cast<std::size_t>(mahcu::kAivatChannels) +
                             static_cast<std::size_t>(c)] +=
                            0.25 * static_cast<double>(qs.cv[s][c]);
                    }
                }
            }
            sc_out[iu] = sc * 0.25;
            ++idx;
        }
    };

    emit_dir(0, out.n_quads_1v3, out.quads_1v3_p, out.quads_1v3_score, out.quads_1v3_cv);
    if (bidirectional_) {
        emit_dir(1, out.n_quads_3v1, out.quads_3v1_p, out.quads_3v1_score, out.quads_3v1_cv);
    }
    return out;
}

int ExtEvalPool::validate_pos(const char* name, int val) {
    if (val <= 0) {
        throw std::invalid_argument(std::string("ExtEvalPool: ") + name + " must be positive");
    }
    return val;
}

void ExtEvalPool::check_cohort(int c) const {
    if (c < 0 || c >= num_cohorts_) {
        throw std::out_of_range("ExtEvalPool: invalid cohort index");
    }
}

void ExtEvalPool::decode_queue_idx(int k, int& d_out, int& q_out) const noexcept {
    if (bidirectional_) {
        d_out = k & 1;
        q_out = k >> 1;
    } else {
        d_out = 0;
        q_out = k;
    }
}

bool ExtEvalPool::pull_next_assignment_locked(int g, int& d_out, int& q_out, int& s_out) noexcept {
    if ((batch_ % 4) == 0) {
        const int s = g & 3;
        if (next_idx_for_seat_[static_cast<std::size_t>(s)] >= total_quads_) {
            return false;
        }
        const int nk = next_idx_for_seat_[static_cast<std::size_t>(s)]++;
        decode_queue_idx(nk, d_out, q_out);
        s_out = s;
        return true;
    }
    if (next_flat_game_ >= total_games_target_) {
        return false;
    }
    const int idx = next_flat_game_++;
    const int nk = idx / 4;
    decode_queue_idx(nk, d_out, q_out);
    s_out = idx & 3;
    return true;
}

void ExtEvalPool::apply_hero_cand_actions(
    ExtCohort& coh,
    const std::int32_t* hero_cand_idx,
    int hero_len,
    bool allow_pause_neg1
) {
    if (coh.n_hero <= 0) {
        return;
    }
    if (hero_cand_idx == nullptr || hero_len < coh.n_hero) {
        throw std::invalid_argument(
            "step_and_prepare: hero_cand_idx must be non-null with length >= n_hero"
        );
    }
    for (int slot = 0; slot < coh.n_hero; ++slot) {
        const auto su = static_cast<std::size_t>(slot);
        const int g = coh.hero_nn_lanes[su];
        const auto gu = static_cast<std::size_t>(g);
        if (allow_pause_neg1 && hero_cand_idx[slot] == -1) {
            coh.lane_paused[gu] = 1U;
            coh.lane_action[gu] = -1;
            continue;
        }
        const int nl = static_cast<int>(coh.hero_legal_counts.ptr[su]);
        int act = -1;
        if (nl > 0) {
            const int idx = std::clamp(static_cast<int>(hero_cand_idx[slot]), 0, nl - 1);
            act = coh.hero_cand_actions
                      [su * static_cast<std::size_t>(kExtV72MaxCands) +
                       static_cast<std::size_t>(idx)];
        }
        coh.lane_action[gu] = act;
    }
}

void ExtEvalPool::step_single_lane_locked(
    ExtCohort& coh,
    int g,
    std::array<std::array<std::uint64_t, kExtCombatSlots>, 2>& loc_cb
) noexcept {
    const auto gu = static_cast<std::size_t>(g);
    coh.newly_done[gu] = 0U;
    if (coh.lane_paused[gu] != 0U) {
        return;
    }
    if (coh.lane_alive[gu] == 0U || coh.lane_quad[gu] < 0 || coh.latched_done[gu] != 0U) {
        return;
    }
    mahcu::State& st = coh.states[gu];
    if (st.terminated) {
        coh.latched_done[gu] = 1U;
        return;
    }
    int act = coh.lane_action[gu];
    if (!ext_pool_detail::is_legal_ext_action(st, act)) {
        act = ext_pool_detail::first_legal_fallback(st);
    }

    const ext_pool_detail::PreStepCombatSnap pre = ext_pool_detail::capture_pre_step_combat(st);
    const int actor = static_cast<int>(st.current_player) & 3;
    const auto actor_u = static_cast<std::size_t>(actor);
    const auto actor_bit = static_cast<std::uint8_t>(1U << static_cast<unsigned int>(actor));

    // 1. Pre-step fused Riichi snapshot capture (plus legacy 2-step kActionRiichi fallback)
    //    and non-Riichi last-discard (t_last -> t, valid == 2U) capture / call invalidation.
    if (mahcu::is_fused_riichi_action(act) && st.legal_action_mask[mahcu::kActionRiichi] != 0U) {
        const bool is_tg = (act == mahcu::kActionRiichiTsumogiri);
        const int d_t37 =
            is_tg ? static_cast<int>(st.round.last_draw) : (act - mahcu::kActionRiichiDiscardFirst);
        if (d_t37 >= 0 && d_t37 < mahcu::kTileTypesWithRed) {
            RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
            slot.state = st;
            scrub_riichi_snap_state(slot.state, actor, d_t37, is_tg);
            slot.valid = hydra3::tpu::kSnapRiichi;
            slot.d_tile37 = static_cast<std::uint8_t>(d_t37);
            slot.is_tsumogiri = is_tg ? 1U : 0U;
            slot.pad = 0U;
            coh.riichi_snap_mask[gu] =
                static_cast<std::uint8_t>(coh.riichi_snap_mask[gu] | actor_bit);
            coh.riichi_pending_mask[gu] =
                static_cast<std::uint8_t>(coh.riichi_pending_mask[gu] & ~actor_bit);
            coh.last_disc_snap_mask[gu] =
                static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] & ~actor_bit);
        }
    } else if (act == mahcu::kActionRiichi && st.legal_action_mask[mahcu::kActionRiichi] != 0U) {
        RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
        slot.state = st;
        scrub_riichi_snap_state(slot.state, actor, -1, false);
        slot.valid = hydra3::tpu::kSnapEmpty;
        slot.d_tile37 = 0U;
        slot.is_tsumogiri = 0U;
        slot.pad = 0U;
        coh.riichi_pending_mask[gu] =
            static_cast<std::uint8_t>(coh.riichi_pending_mask[gu] | actor_bit);
        coh.last_disc_snap_mask[gu] =
            static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] & ~actor_bit);
    } else if ((coh.riichi_pending_mask[gu] & actor_bit) != 0U) {
        coh.riichi_pending_mask[gu] =
            static_cast<std::uint8_t>(coh.riichi_pending_mask[gu] & ~actor_bit);
        const bool is_tg = (act == mahcu::kActionTsumogiri);
        const int d_t37 = is_tg ? static_cast<int>(st.round.last_draw)
                                : (mahcu::is_discard_action(act) ? act : -1);
        if (d_t37 >= 0 && d_t37 < mahcu::kTileTypesWithRed) {
            RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
            slot.state.round.last_draw =
                is_tg ? static_cast<mahcu::i8>(d_t37) : static_cast<mahcu::i8>(-1);
            slot.valid = hydra3::tpu::kSnapRiichi;
            slot.d_tile37 = static_cast<std::uint8_t>(d_t37);
            slot.is_tsumogiri = is_tg ? 1U : 0U;
            slot.pad = 0U;
            coh.riichi_snap_mask[gu] =
                static_cast<std::uint8_t>(coh.riichi_snap_mask[gu] | actor_bit);
            coh.last_disc_snap_mask[gu] =
                static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] & ~actor_bit);
        }
    } else if (!st.players.riichi[actor] && !st.players.riichi_declared[actor]) {
        if (mahcu::is_discard_action(act) || act == mahcu::kActionTsumogiri) {
            const bool is_tg = (act == mahcu::kActionTsumogiri);
            const int d_t37 = is_tg ? static_cast<int>(st.round.last_draw) : act;
            const bool after_call = (!is_tg && st.round.last_draw < 0);
            RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
            if (slot.valid != hydra3::tpu::kSnapRiichi && d_t37 >= 0 &&
                d_t37 < mahcu::kTileTypesWithRed) {
                slot.state = st;
                scrub_riichi_snap_state(slot.state, actor, d_t37, is_tg);
                slot.valid = hydra3::tpu::kSnapLastDiscard;
                slot.d_tile37 = static_cast<std::uint8_t>(d_t37);
                slot.is_tsumogiri = is_tg ? 1U : 0U;
                slot.pad = after_call ? hydra3::tpu::kSnapFlagAfterCall : 0U;
                coh.last_disc_snap_mask[gu] =
                    static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] | actor_bit);
            }
        } else if (
            act == mahcu::kActionPon || act == mahcu::kActionPonRed ||
            act == mahcu::kActionOpenKan || mahcu::is_chi_action(act) ||
            mahcu::is_self_kan_action(act)
        ) {
            RiichiSnapSlot& slot = coh.riichi_snaps[gu][actor_u];
            if (slot.valid == hydra3::tpu::kSnapLastDiscard) {
                slot.valid = hydra3::tpu::kSnapEmpty;
                slot.d_tile37 = 0U;
                slot.is_tsumogiri = 0U;
                slot.pad = 0U;
            }
            coh.last_disc_snap_mask[gu] =
                static_cast<std::uint8_t>(coh.last_disc_snap_mask[gu] & ~actor_bit);
        }
    }

    // 2. Pre-step post-Riichi Ankan invalidation.
    if ((coh.riichi_snap_mask[gu] & actor_bit) != 0U && mahcu::is_self_kan_action(act)) {
        coh.riichi_snaps[gu][actor_u].valid = hydra3::tpu::kSnapEmpty;
        coh.riichi_snap_mask[gu] = static_cast<std::uint8_t>(coh.riichi_snap_mask[gu] & ~actor_bit);
    }

    mahcu::AivatLaneState* av4 = coh.aivat_states.data() + gu * 4U;
    if (use_aivat_) {
        hydra3::tpu_host::vr2_detail::aivat_pre_action_ura_4p(st, coh.deals[gu], act, av4);
    }

    mahcu::step_with_seed(tables_, st, act, coh.seeds[gu], coh.deals[gu], ecfg_);

    // 3. Post-step kyoku-boundary / termination invalidation (0 cost when no active snaps).
    if (coh.riichi_snap_mask[gu] != 0U || coh.riichi_pending_mask[gu] != 0U ||
        coh.last_disc_snap_mask[gu] != 0U) {
        if (hydra3::tpu_host::vr2_detail::detect_kyoku_boundary(
                st.terminated,
                pre.round,
                pre.honba,
                pre.live_wall,
                static_cast<int>(st.round.round),
                static_cast<int>(st.round.honba),
                hydra3::tpu_host::vr2_detail::compute_live_wall(st)
            )) {
            coh.clear_riichi_snaps_lane(gu);
        }
    }

    const int d = coh.lane_dir[gu] & 1;
    const int hero_seat = coh.lane_seat[gu] & 3;
    ++coh.lane_step_count[gu];
    ext_pool_detail::accumulate_combat_on_kyoku_end(
        pre,
        st,
        act,
        hero_seat,
        d != 0,
        coh.lane_hanchan_flags[gu],
        loc_cb[static_cast<std::size_t>(d)].data()
    );

    if (st.terminated) {
        coh.latched_done[gu] = 1U;
        coh.newly_done[gu] = 1U;
        for (int p = 0; p < mahcu::kPlayers; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            coh.done_rank4[gu][pu] = static_cast<std::uint8_t>(
                ext_pool_detail::eval_rank_4(st.round.score, st.round.init_wind, p)
            );
            coh.done_score4[gu][pu] = st.round.score[p] * 100;
        }
        coh.done_rank[gu] = coh.done_rank4[gu][static_cast<std::size_t>(hero_seat)];
        coh.done_score[gu] = coh.done_score4[gu][static_cast<std::size_t>(hero_seat)];
        if (use_aivat_) {
            float* dst_cv =
                coh.done_cv.data() + gu * static_cast<std::size_t>(mahcu::kAivatChannels);
            const float* src_cv = av4[hero_seat].accum;
            for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                dst_cv[c] = src_cv[c];
            }
        }
    } else if (use_aivat_) {
        hydra3::tpu_host::vr2_detail::aivat_observe_post_step_4p(tables_, st, coh.deals[gu], av4);
    }
}

void ExtEvalPool::assign_lane_seat_policy_locked(
    ExtCohort& coh,
    std::size_t gu,
    int quad,
    int dir,
    int seat
) const noexcept {
    std::array<std::uint8_t, 4> sp{};
    if (mixed_mode_) {
        const int pat_idx = (quad >= 0) ? (quad % 3) : 0;
        const auto& pat = mixed_rel_patterns_[static_cast<std::size_t>(pat_idx)];
        for (int rel = 0; rel < 4; ++rel) {
            sp[static_cast<std::size_t>((seat + rel) & 3)] = pat[static_cast<std::size_t>(rel)];
        }
    } else {
        const bool sw = (dir != 0);
        for (int p = 0; p < 4; ++p) {
            sp[static_cast<std::size_t>(p)] = ((p == (seat & 3)) != sw) ? 1U : 0U;
        }
    }
    coh.lane_seat_policy[gu] = sp;
}

void ExtEvalPool::commit_done_and_refill_locked(
    ExtCohort& coh,
    const std::array<std::array<std::uint64_t, kExtCombatSlots>, 2>& comb_sum
) {
    const int b = coh.batch;
    coh.refill_lanes.clear();
    {
        const std::lock_guard<std::mutex> qlock(queue_mu_);
        for (std::size_t d = 0U; d < 2U; ++d) {
            for (int k = 0; k < kExtCombatSlots; ++k) {
                combat_[d][static_cast<std::size_t>(k)] += comb_sum[d][static_cast<std::size_t>(k)];
            }
        }
        for (int g = 0; g < b; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            if (coh.newly_done[gu] == 0U) {
                continue;
            }
            coh.newly_done[gu] = 0U;
            const int d = coh.lane_dir[gu];
            const int q = coh.lane_quad[gu];
            const int s = coh.lane_seat[gu] & 3;
            if (!disable_refill_ && q >= 0 && d >= 0 && d < n_dirs_ &&
                static_cast<std::size_t>(q) < qseats_[static_cast<std::size_t>(d)].size()) {
                QuadSeatAccum& qs =
                    qseats_[static_cast<std::size_t>(d)][static_cast<std::size_t>(q)];
                qs.rank[s] = std::min<std::uint8_t>(3U, coh.done_rank[gu]);
                qs.score[s] = coh.done_score[gu];
                if (use_aivat_) {
                    const float* src_cv =
                        coh.done_cv.data() + gu * static_cast<std::size_t>(mahcu::kAivatChannels);
                    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                        qs.cv[s][c] = src_cv[c];
                    }
                }
                qs.seen_mask = static_cast<std::uint8_t>(
                    qs.seen_mask | static_cast<std::uint8_t>(1U << static_cast<unsigned int>(s))
                );
                ++games_finished_;
            }
            if (mixed_mode_) {
                MixedGameRecord rec{};
                rec.quad = q;
                rec.seat_o = static_cast<std::uint8_t>(s);
                rec.seat_policy = coh.lane_seat_policy[gu];
                rec.rank4 = coh.done_rank4[gu];
                rec.score4 = coh.done_score4[gu];
                if (use_aivat_) {
                    const float* src_cv =
                        coh.done_cv.data() + gu * static_cast<std::size_t>(mahcu::kAivatChannels);
                    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                        rec.cv_o[static_cast<std::size_t>(c)] = src_cv[c];
                    }
                }
                mixed_game_records_.push_back(rec);
            }

            coh.clear_riichi_snaps_lane(gu);
            coh.lane_paused[gu] = 0U;
            if (disable_refill_) {
                coh.latched_done[gu] = 1U;
                coh.lane_alive[gu] = 0U;
                continue;
            }

            int nd = 0;
            int nq = 0;
            int ns = 0;
            if (pull_next_assignment_locked(g, nd, nq, ns)) {
                const bool use_force_swap = (mixed_mode_ && force_swap_seed_ && !bidirectional_);
                const bool nsw = use_force_swap ? true : (nd != 0);
                const bool indep_dir = use_force_swap ? true : indep_dir_seeds_;
                coh.lane_dir[gu] = nd;
                coh.lane_quad[gu] = nq;
                coh.lane_seat[gu] = ns;
                assign_lane_seat_policy_locked(coh, gu, nq, nd, ns);
                coh.seeds[gu] = ext_eval_quad_seed(eval_seed_, nq + 1, nsw, indep_dir);
                coh.deals[gu] = 0U;
                coh.latched_done[gu] = 0U;
                coh.lane_hanchan_flags[gu] = 0U;
                coh.lane_step_count[gu] = 0;
                coh.done_rank4[gu] = {0U, 0U, 0U, 0U};
                coh.done_score4[gu] = {25000, 25000, 25000, 25000};
                coh.refill_lanes.push_back(g);
            } else {
                coh.lane_quad[gu] = -1;
                coh.latched_done[gu] = 1U;
            }
        }
    }

    const int n_refill = static_cast<int>(coh.refill_lanes.size());
    if (n_refill > 0) {
        pool_.parallel_for_dynamic(n_refill, 4, [&](int lo, int hi) {
            for (int i = lo; i < hi; ++i) {
                const int g = coh.refill_lanes[static_cast<std::size_t>(i)];
                const auto gu = static_cast<std::size_t>(g);
                mahcu::reset_with_seed(
                    tables_,
                    coh.states[gu],
                    coh.seeds[gu],
                    coh.deals[gu],
                    ecfg_
                );
                if (use_aivat_) {
                    ext_pool_detail::reset_eval_aivat_lane(
                        tables_,
                        coh.states[gu],
                        coh.deals[gu],
                        coh.aivat_states.data() + gu * 4U
                    );
                }
            }
        });
    }
}

void ExtEvalPool::step_commit_refill_locked(ExtCohort& coh) {
    const int b = coh.batch;
    for (auto& wc : worker_cb_) {
        wc.cb[0].fill(0ULL);
        wc.cb[1].fill(0ULL);
    }
    pool_.parallel_for_indexed(b, 8, [&](int wid, int lo, int hi) {
        auto& loc_cb = worker_cb_[static_cast<std::size_t>(wid)].cb;
        for (int g = lo; g < hi; ++g) {
            step_single_lane_locked(coh, g, loc_cb);
        }
    });
    std::array<std::array<std::uint64_t, kExtCombatSlots>, 2> comb_sum{};
    for (const auto& wc : worker_cb_) {
        for (std::size_t d = 0U; d < 2U; ++d) {
            for (int k = 0; k < kExtCombatSlots; ++k) {
                comb_sum[d][static_cast<std::size_t>(k)] += wc.cb[d][static_cast<std::size_t>(k)];
            }
        }
    }
    commit_done_and_refill_locked(coh, comb_sum);
}

}  // namespace hydra3::tpu_ext
