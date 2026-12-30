#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

bool MahCuTpuPool::step_one_lane_terminal(const StepLaneCtx& ctx, int g, int& chunk_tc) {
    const int cohort = ctx.cohort;
    auto& st = states_[cohort];
    auto& bf = bufs_[cohort];
    const bool stop_at_kyoku = ctx.opts.stop_at_kyoku;
    const bool do_draw37 = ctx.do_draw37;

    State& s = st[g];
    // Keep already-terminated games frozen cleanly when auto_reset=false (eval/forks)
    if (s.terminated) {
        if (bf.dead_cleared.ptr[g] != 0U) {
            // Already cleared on an earlier dead tick: zero writes, zero desc_bk memset!
            return true;
        }
        bf.term_done.ptr[g] = 0U;
        bf.kyoku_done.ptr[g] = 0U;
        bf.kyoku_open_mask.ptr[g] = 0U;
        bf.is_terminated.ptr[g] = 1U;
        bf.step_call_opp.ptr[g] = 0U;
        bf.step_call_chosen.ptr[g] = 0U;
        bf.step_riichi_opp.ptr[g] = 0U;
        bf.step_riichi_ch.ptr[g] = 0U;
        bf.step_win_legal.ptr[g] = 0U;
        bf.step_win_chosen.ptr[g] = 0U;
        bf.step_ron.ptr[g] = 0U;
        bf.step_tsumo.ptr[g] = 0U;
        bf.legal_counts.ptr[g] = 0;
        for (int p = 0; p < 4; ++p) {
            bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
            bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
            bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
        }
        if (enable_aivat_vr2_ || aivat_v28_) {
            zero_aivat_lane_outputs(bf, g);
        }
        if (do_draw37) {
            zero_draw_cv37_lane(bf, g);
        }
        bf.dead_cleared.ptr[g] = 1U;
        return true;
    }
    // Wave-9 Bet #1 Layer-2: keep post-kyoku frozen lanes intact without stepping or re-encoding
    if (stop_at_kyoku && bf.fork_frozen.ptr[g] != 0U) {
        chunk_tc += bf.legal_counts.ptr[g];
        if (bf.dead_cleared.ptr[g] != 0U) {
            return true;
        }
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
            bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
        }
        if (enable_aivat_vr2_ || aivat_v28_) {
            zero_aivat_lane_outputs(bf, g);
        }
        if (do_draw37) {
            zero_draw_cv37_lane(bf, g);
        }
        bf.dead_cleared.ptr[g] = 1U;
        return true;
    }
    return false;
}

void MahCuTpuPool::step_one_lane_impl(
    const StepLaneCtx& ctx,
    int g,
    u32 (&loc_stats)[kStepStatsExtCount],
    int& chunk_tc
) {
    const int cohort = ctx.cohort;
    auto& st = states_[cohort];
    auto& sd = seeds_[cohort];
    auto& dl = deals_[cohort];
    auto& gg = game_gen_[cohort];
    auto& bf = bufs_[cohort];
    const bool encode_priv = ctx.opts.encode_priv;
    const bool auto_reset = ctx.opts.auto_reset;
    const bool stop_at_kyoku = ctx.opts.stop_at_kyoku;
    const bool encode_belief = ctx.opts.encode_belief;
    const bool ch_local_input = ctx.opts.ch_local_input;
    const bool do_aivat20 = ctx.do_aivat20;
    const bool do_aivat28 = ctx.do_aivat28;
    const bool do_aivat = ctx.do_aivat;
    const bool do_draw37 = ctx.do_draw37;
    const u8* hero_seat_mask = ctx.hero_seat_mask;

    State& s = st[g];
    if (step_one_lane_terminal(ctx, g, chunk_tc)) {
        return;
    }

    // Pre-step opportunity flags were computed in L1 cache during encode_game_into_scratch!
    const u8 has_call = bf.call_opp_u8.ptr[g];
    const u8 has_riichi = bf.riichi_opp_u8.ptr[g];
    const u8 has_win = bf.win_opp_u8.ptr[g];

    const int pre_actor = static_cast<int>(s.current_player);
    const int pre_round = static_cast<int>(s.round.round);
    const int pre_honba = static_cast<int>(s.round.honba);
    const int pre_live_wall = vr2_detail::compute_live_wall(s);
    const int pre_next_deck_ix = static_cast<int>(s.round.next_deck_ix);
    const int pre_total_kans = static_cast<int>(s.players.n_kan[0]) +
        static_cast<int>(s.players.n_kan[1]) + static_cast<int>(s.players.n_kan[2]) +
        static_cast<int>(s.players.n_kan[3]);
    int pre_scores[4];
    u8 pre_open_mask = 0U;
    u8 pre_conc_mask = 0U;
    u8 pre_rii_mask = 0U;
    u8 pre_pend_mask = 0U;
    for (int p = 0; p < 4; ++p) {
        const u8 bit = static_cast<u8>(1U << static_cast<unsigned int>(p));
        pre_scores[p] = s.round.score[p];
        const bool is_conc = s.players.is_hand_concealed[p];
        if (!is_conc) {
            pre_open_mask = static_cast<u8>(pre_open_mask | bit);
        } else {
            pre_conc_mask = static_cast<u8>(pre_conc_mask | bit);
        }
        if (s.players.riichi[p] || s.players.riichi_declared[p]) {
            pre_rii_mask = static_cast<u8>(pre_rii_mask | bit);
        }
        if (s.pending_winners[p]) {
            pre_pend_mask = static_cast<u8>(pre_pend_mask | bit);
        }
    }

    int act = ctx.actions_ext[g];
    if (ch_local_input) {
        if (act < 0 || act >= 32) {
            throw std::out_of_range("step_and_encode: ch_local action index must be in [0, 32)");
        }
        act = bf.cand_action_id_bk
                  .ptr[static_cast<std::size_t>(g) * 32U + static_cast<std::size_t>(act)];
    }
    const u8 c_ch =
        (is_chi_action(act) || act == kActionPon || act == kActionPonRed || act == kActionOpenKan)
        ? 1U
        : 0U;
    const u8 r_ch = (is_fused_riichi_action(act) || act == kActionRiichi) ? 1U : 0U;
    const u8 w_ch = (act == kActionRon || act == kActionTsumo) ? 1U : 0U;
    const u8 ron_ch = (act == kActionRon) ? 1U : 0U;
    const u8 tsu_ch = (act == kActionTsumo) ? 1U : 0U;

    bf.step_call_opp.ptr[g] = has_call;
    bf.step_call_chosen.ptr[g] = c_ch;
    bf.step_riichi_opp.ptr[g] = has_riichi;
    bf.step_riichi_ch.ptr[g] = r_ch;
    bf.step_win_legal.ptr[g] = has_win;
    bf.step_win_chosen.ptr[g] = w_ch;
    bf.step_ron.ptr[g] = ron_ch;
    bf.step_tsumo.ptr[g] = tsu_ch;

    bool pre_ura_wrote = false;
    float pre_v28[4][kAivat28Channels] = {};
    if (do_aivat) {
        AivatLaneState* av4_pre = aivat_states_[cohort].data() +
            static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
        pre_ura_wrote = vr2_detail::aivat_pre_action_ura_4p(
            s,
            dl[g],
            act,
            av4_pre,
            do_aivat28 ? &aivat_v28_cfg_ : nullptr,
            do_aivat28 ? pre_v28 : nullptr
        );
    }

    step_with_seed(tables_, s, act, sd[g], dl[g], ecfg_);

    const int post_live_wall = vr2_detail::compute_live_wall(s);
    const bool td = s.terminated;
    const bool kd = vr2_detail::detect_kyoku_boundary(
        td,
        pre_round,
        pre_honba,
        pre_live_wall,
        static_cast<int>(s.round.round),
        static_cast<int>(s.round.honba),
        post_live_wall
    );
    const int post_next_deck_ix = static_cast<int>(s.round.next_deck_ix);
    const int post_total_kans = static_cast<int>(s.players.n_kan[0]) +
        static_cast<int>(s.players.n_kan[1]) + static_cast<int>(s.players.n_kan[2]) +
        static_cast<int>(s.players.n_kan[3]);
    const bool drew_live = (!td && !kd) && (post_next_deck_ix < pre_next_deck_ix);
    const bool drew_rinshan = (!td && !kd) && (post_total_kans > pre_total_kans);
    const int post_last_draw = static_cast<int>(s.round.last_draw);
    const bool step_drew_tile = (drew_live || drew_rinshan) && (post_last_draw >= 0) &&
        (post_last_draw < kTileTypesWithRed);

    bf.prev_actor_seat.ptr[g] = pre_actor;
    bf.term_done.ptr[g] = td ? 1U : 0U;
    bf.kyoku_done.ptr[g] = kd ? 1U : 0U;
    bf.kyoku_open_mask.ptr[g] = kd ? pre_open_mask : 0U;

    loc_stats[kStepStatCallOpp] += has_call;
    loc_stats[kStepStatCallCh] += c_ch;
    loc_stats[kStepStatRiichiOpp] += has_riichi;
    loc_stats[kStepStatRiichiCh] += r_ch;
    loc_stats[kStepStatWinLegal] += has_win;
    loc_stats[kStepStatWinCh] += w_ch;
    loc_stats[kStepStatRon] += ron_ch;
    loc_stats[kStepStatTsumo] += tsu_ch;
    loc_stats[kStepStatKyokuDone] += kd ? 1U : 0U;
    loc_stats[kStepStatTermDone] += td ? 1U : 0U;

    const bool pre_is_hero = (hero_seat_mask == nullptr)
        ? true
        : (hero_seat_mask
               [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(pre_actor & 3)] != 0U);
    if (pre_is_hero) {
        loc_stats[kStepStatHeroRiichiDecl] += r_ch;
        loc_stats[kStepStatHeroWins] += w_ch;
        loc_stats[kStepStatHeroRon] += ron_ch;
        loc_stats[kStepStatHeroTsumo] += tsu_ch;
        loc_stats[kStepStatHeroCallCh] += c_ch;
    }

    for (int p = 0; p < 4; ++p) {
        bf.ds4_pts.ptr[g * 4 + p] = static_cast<float>(s.round.score[p] - pre_scores[p]);
        const u8 bit = static_cast<u8>(1U << static_cast<unsigned int>(p));
        const bool is_winner = kd &&
            (((pre_pend_mask & bit) != 0U) ||
             (p == pre_actor && (act == kActionRon || act == kActionTsumo))) &&
            (s.round.score[p] > pre_scores[p]);
        bf.kyoku_dama_win_mask.ptr[g * 4 + p] =
            (is_winner && ((pre_conc_mask & bit) != 0U) && ((pre_rii_mask & bit) == 0U)) ? 1U : 0U;
        bf.kyoku_open_win_mask.ptr[g * 4 + p] =
            (is_winner && ((pre_open_mask & bit) != 0U)) ? 1U : 0U;
    }

    if (kd) {
        int n_hero_g = 0;
        int n_pos = 0;
        int n_neg = 0;
        u32 hero_fuuro_g = 0U;
        u32 hero_dama_g = 0U;
        u32 hero_open_win_g = 0U;
        for (int p = 0; p < 4; ++p) {
            const bool is_h = (hero_seat_mask == nullptr)
                ? true
                : (hero_seat_mask[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] !=
                   0U);
            const u8 bit = static_cast<u8>(1U << static_cast<unsigned int>(p));
            const float dsp = bf.ds4_pts.ptr[g * 4 + p];
            if (dsp > 0.0F) {
                ++n_pos;
            } else if (dsp < 0.0F) {
                ++n_neg;
            }
            if (is_h) {
                ++n_hero_g;
                if ((pre_open_mask & bit) != 0U) {
                    ++hero_fuuro_g;
                }
                if (bf.kyoku_dama_win_mask.ptr[g * 4 + p] != 0U) {
                    ++hero_dama_g;
                }
                if (bf.kyoku_open_win_mask.ptr[g * 4 + p] != 0U) {
                    ++hero_open_win_g;
                }
            }
        }
        loc_stats[kStepStatHeroKyoku] += static_cast<u32>(n_hero_g);
        loc_stats[kStepStatHeroFuuro] += hero_fuuro_g;
        loc_stats[kStepStatHeroDamaWins] += hero_dama_g;
        loc_stats[kStepStatHeroOpenWins] += hero_open_win_g;
        const bool is_ron_settle =
            (n_neg == 1) && ((n_pos == 1) || (n_pos == 2) || (n_pos == 3 && (ron_ch != 0U)));
        if (is_ron_settle) {
            for (int p = 0; p < 4; ++p) {
                const bool is_h = (hero_seat_mask == nullptr)
                    ? true
                    : (hero_seat_mask
                           [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] != 0U);
                if (is_h && bf.ds4_pts.ptr[g * 4 + p] < 0.0F) {
                    loc_stats[kStepStatHeroDealinX4] += 4U;
                }
            }
        } else if (ron_ch != 0U && n_pos == 0 && n_neg == 0) {
            loc_stats[kStepStatHeroDealinX4] += static_cast<u32>(n_hero_g);
        }
    }

    constexpr std::size_t kAivatLaneFloats = 4U * static_cast<std::size_t>(kAivatChannels);
    constexpr std::size_t kAivatLaneBytes = kAivatLaneFloats * sizeof(float);
    constexpr std::size_t kAivat28LaneFloats = 4U * static_cast<std::size_t>(kAivat28Channels);
    constexpr std::size_t kAivat28LaneBytes = kAivat28LaneFloats * sizeof(float);
    float pre_scaled[4][kAivatChannels];
    AivatLaneState* av4 = nullptr;
    float* kacc = nullptr;
    float* dst_step = nullptr;
    float* kacc28 = nullptr;
    float* dst_step28 = nullptr;
    if (do_aivat) {
        av4 = aivat_states_[cohort].data() +
            static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
        if (do_aivat20) {
            const std::size_t g4c = static_cast<std::size_t>(g) * kAivatLaneFloats;
            kacc = aivat_kyoku_accum_[cohort].data() + g4c;
            dst_step = bf.aivat_step_delta.ptr + g4c;
            float* dst_kyoku = bf.aivat_kyoku_ch20.ptr + g4c;
            if (pre_ura_wrote) {
                for (int seat = 0; seat < kPlayers; ++seat) {
                    for (int c = 0; c < kAivatChannels; ++c) {
                        const float sc = av4[seat].accum[c] * kAivatRlChanScale[c];
                        av4[seat].accum[c] = 0.0F;
                        pre_scaled[seat][c] = sc;
                        const std::size_t sc_idx = static_cast<std::size_t>(seat) * kAivatChannels +
                            static_cast<std::size_t>(c);
                        kacc[sc_idx] += sc;
                        if (kd) {
                            dst_kyoku[sc_idx] = kacc[sc_idx];
                            kacc[sc_idx] = 0.0F;
                        } else {
                            dst_kyoku[sc_idx] = 0.0F;
                        }
                    }
                }
            } else if (kd) {
                std::memcpy(dst_kyoku, kacc, kAivatLaneBytes);
                std::memset(kacc, 0, kAivatLaneBytes);
            } else {
                std::memset(dst_kyoku, 0, kAivatLaneBytes);
            }
        } else if (pre_ura_wrote) {
            for (int seat = 0; seat < kPlayers; ++seat) {
                std::memset(av4[seat].accum, 0, sizeof(av4[seat].accum));
            }
        }
        if (do_aivat28) {
            const std::size_t g4c28 = static_cast<std::size_t>(g) * kAivat28LaneFloats;
            kacc28 = bf.aivat_kyoku_accum28.ptr + g4c28;
            dst_step28 = bf.aivat_delta28.ptr + g4c28;
            float* dst_kyoku28 = bf.aivat_kyoku_ch28.ptr + g4c28;
            if (pre_ura_wrote) {
                for (int seat = 0; seat < kPlayers; ++seat) {
                    for (int c = 0; c < kAivat28Channels; ++c) {
                        const std::size_t sc_idx =
                            static_cast<std::size_t>(seat) * kAivat28Channels +
                            static_cast<std::size_t>(c);
                        kacc28[sc_idx] += pre_v28[seat][c];
                        if (kd) {
                            dst_kyoku28[sc_idx] = kacc28[sc_idx];
                            kacc28[sc_idx] = 0.0F;
                        } else {
                            dst_kyoku28[sc_idx] = 0.0F;
                        }
                    }
                }
            } else if (kd) {
                std::memcpy(dst_kyoku28, kacc28, kAivat28LaneBytes);
                std::memset(kacc28, 0, kAivat28LaneBytes);
            } else {
                std::memset(dst_kyoku28, 0, kAivat28LaneBytes);
            }
        }
    } else if (enable_aivat_vr2_ || aivat_v28_) {
        reset_aivat_lane(cohort, g);
    }

    if (!td && !(stop_at_kyoku && kd)) {
        bf.is_terminated.ptr[g] = 0U;
        bf.dead_cleared.ptr[g] = 0U;
        for (int p = 0; p < 4; ++p) {
            bf.term_rank4.ptr[g * 4 + p] = 0;
        }
        // Encode post-step wire FIRST so aivat_observe_post_step_4p reuses post_sh
        // and exact genbutsu_full[0..2]!
        ShantenOutV71 post_sh{};
        u64 post_genb[3] = {};
        encode_game_into_scratch(
            cohort,
            g,
            encode_priv,
            do_aivat ? &post_sh : nullptr,
            do_aivat28 ? post_genb : nullptr,
            encode_belief
        );
        chunk_tc += bf.legal_counts.ptr[g];

        bool u37_filled = false;
        u8* u37_dst = (do_draw37 && step_drew_tile)
            ? (bf.draw_u37_u8.ptr +
               static_cast<std::size_t>(g) * static_cast<std::size_t>(kTileTypesWithRed))
            : nullptr;
        if (do_aivat) {
            float post_v28[4][kAivat28Channels] = {};
            const bool post_wrote = vr2_detail::aivat_observe_post_step_4p(
                tables_,
                s,
                dl[g],
                av4,
                &aivat_util_cache_[cohort][static_cast<std::size_t>(g)],
                &post_sh,
                do_aivat28 ? &aivat_v28_cfg_ : nullptr,
                do_aivat28 ? post_v28 : nullptr,
                do_aivat28 ? post_genb : nullptr,
                u37_dst,
                &u37_filled
            );
            if (post_wrote) {
                if (do_aivat20) {
                    for (int seat = 0; seat < kPlayers; ++seat) {
                        for (int c = 0; c < kAivatChannels; ++c) {
                            const float post_sc = av4[seat].accum[c] * kAivatRlChanScale[c];
                            av4[seat].accum[c] = 0.0F;
                            const std::size_t sc_idx =
                                static_cast<std::size_t>(seat) * kAivatChannels +
                                static_cast<std::size_t>(c);
                            dst_step[sc_idx] =
                                (pre_ura_wrote ? pre_scaled[seat][c] : 0.0F) + post_sc;
                            kacc[sc_idx] += post_sc;
                        }
                    }
                } else {
                    for (int seat = 0; seat < kPlayers; ++seat) {
                        std::memset(av4[seat].accum, 0, sizeof(av4[seat].accum));
                    }
                }
                if (do_aivat28) {
                    for (int seat = 0; seat < kPlayers; ++seat) {
                        for (int c = 0; c < kAivat28Channels; ++c) {
                            const float pv = post_v28[seat][c];
                            const std::size_t sc_idx =
                                static_cast<std::size_t>(seat) * kAivat28Channels +
                                static_cast<std::size_t>(c);
                            dst_step28[sc_idx] = (pre_ura_wrote ? pre_v28[seat][c] : 0.0F) + pv;
                            kacc28[sc_idx] += pv;
                        }
                    }
                }
            } else {
                if (do_aivat20) {
                    if (pre_ura_wrote) {
                        std::memcpy(dst_step, &pre_scaled[0][0], kAivatLaneBytes);
                    } else {
                        std::memset(dst_step, 0, kAivatLaneBytes);
                    }
                }
                if (do_aivat28) {
                    if (pre_ura_wrote) {
                        std::memcpy(dst_step28, &pre_v28[0][0], kAivat28LaneBytes);
                    } else {
                        std::memset(dst_step28, 0, kAivat28LaneBytes);
                    }
                }
            }
        }

        if (do_draw37) {
            if (step_drew_tile) {
                const int obs_t37 =
                    rules_.use_red_fives ? post_last_draw : to_tile_type(post_last_draw);
                if (!u37_filled) {
                    (void)vr2_detail::compute_draw_u37_post_step(s, rules_, obs_t37, u37_dst);
                }
                bf.draw_obs_tile37.ptr[g] = static_cast<i8>(obs_t37);
                bf.draw_is_new.ptr[g] = 1U;
                bf.draw_seat.ptr[g] = static_cast<u8>(s.current_player & 3);
                bf.draw_is_rinshan.ptr[g] = drew_rinshan ? 1U : 0U;
            } else {
                zero_draw_cv37_lane(bf, g);
            }
        }
    } else {
        if (do_aivat20) {
            if (pre_ura_wrote) {
                std::memcpy(dst_step, &pre_scaled[0][0], kAivatLaneBytes);
            } else {
                std::memset(dst_step, 0, kAivatLaneBytes);
            }
        }
        if (do_aivat28) {
            if (pre_ura_wrote) {
                std::memcpy(dst_step28, &pre_v28[0][0], kAivat28LaneBytes);
            } else {
                std::memset(dst_step28, 0, kAivat28LaneBytes);
            }
        }
        if (do_draw37) {
            zero_draw_cv37_lane(bf, g);
        }

        if (td) {
            int order[4];
            rank_order(s.round, order);
            for (int r = 0; r < 4; ++r) {
                bf.term_rank4.ptr[g * 4 + order[r]] = static_cast<i8>(r);
            }
            for (int p = 0; p < 4; ++p) {
                const bool is_h = (hero_seat_mask == nullptr)
                    ? true
                    : (hero_seat_mask
                           [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] != 0U);
                if (is_h) {
                    ++loc_stats[kStepStatHeroTermSeats];
                    const int rk = static_cast<int>(bf.term_rank4.ptr[g * 4 + p]);
                    if (rk >= 0 && rk < 4) {
                        ++loc_stats[kStepStatHeroS1 + rk];
                    }
                }
            }
            if (auto_reset) {
                reset_lane_crn(cohort, g, s, sd[g], dl[g], gg[g]);
                bf.is_terminated.ptr[g] = 0U;
                bf.dead_cleared.ptr[g] = 0U;
                bf.fork_frozen.ptr[g] = 0U;
                if (enable_aivat_vr2_ || aivat_v28_) {
                    // Sync keys to the freshly reset hanchan's opening deal so East-1's
                    // pre-action deal never fires as post-action luck, while keeping
                    // this tick's emitted aivat_step_delta & aivat_kyoku_ch20 intact!
                    AivatLaneState* av4_rst = aivat_states_[cohort].data() +
                        static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
                    vr2_detail::sync_aivat_lane_state(s, dl[g], av4_rst);
                    if (enable_aivat_vr2_) {
                        const std::size_t g4c_rst = static_cast<std::size_t>(g) * kAivatLaneFloats;
                        std::memset(
                            aivat_kyoku_accum_[cohort].data() + g4c_rst,
                            0,
                            kAivatLaneBytes
                        );
                    }
                    if (aivat_v28_ && bf.aivat_kyoku_accum28.ptr != nullptr) {
                        const std::size_t g4c28_rst =
                            static_cast<std::size_t>(g) * kAivat28LaneFloats;
                        std::memset(bf.aivat_kyoku_accum28.ptr + g4c28_rst, 0, kAivat28LaneBytes);
                    }
                }
                encode_game_into_scratch(cohort, g, encode_priv, nullptr, nullptr, encode_belief);
                chunk_tc += bf.legal_counts.ptr[g];
            } else {
                bf.is_terminated.ptr[g] = 1U;
                bf.dead_cleared.ptr[g] = 0U;
                if (stop_at_kyoku) {
                    bf.fork_frozen.ptr[g] = 1U;
                }
                // Zero dense descriptors + action IDs ONCE at termination transition
                bf.legal_counts.ptr[g] = 0;
                bf.call_opp_u8.ptr[g] = 0U;
                bf.riichi_opp_u8.ptr[g] = 0U;
                bf.win_opp_u8.ptr[g] = 0U;
                std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
                if (bf.cand_feat.ptr != nullptr) {
                    std::memset(
                        bf.cand_feat.ptr +
                            static_cast<std::size_t>(g) *
                                static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        0,
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
                for (int p = 0; p < 4; ++p) {
                    bf.scores4.ptr[g * 4 + p] = s.round.score[p];
                }
            }
        } else {
            // B-1b pre-deal freeze contract: step_with_seed already advanced round
            // scores/winds/dealer/honba/kyotaku into kyoku k+1 AND dealt kyoku k+1's
            // random wall and private hands. Scrub all kyoku k+1 dealt private hands,
            // wall, and dora/ura indicators so frozen kyoku-end bootstrap reads ONLY
            // the pre-deal kyoku-end public match state (scores, round, honba,
            // kyotaku, winds, dealer) and NEVER leaks kyoku k+1's random deal.
            bf.is_terminated.ptr[g] = 0U;
            bf.dead_cleared.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.term_rank4.ptr[g * 4 + p] = 0;
            }
            bf.fork_frozen.ptr[g] = 1U;
            scrub_pre_deal_kyoku_state(s);
            encode_pre_deal_kyoku_frozen(cohort, g);
        }
    }
}

}  // namespace hydra3::tpu_host
