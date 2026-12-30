
#include "v73_wire_ext_cpu_ref_builder.hpp"

void V73CpuRefBuilder::compute(
    const mahcu::TableSet& ts,
    const mahcu::State& st,
    const mahcu::RuleConfig& rules,
    const mahcu::V72EncodeMeta& meta,
    int max_events,
    bool enable_s3,
    std::vector<mahcu::u16>& ref_tok72,
    std::vector<mahcu::u16>& ref_ext,
    std::vector<mahcu::u16>& ref_cf_dense,
    std::vector<float>& ref_ropp,
    std::vector<float>& ref_rtile,
    std::vector<mahcu::u32>& ref_ev96,
    int& ref_ev_len,
    std::vector<mahcu::i8>& ref_desc_dense
) {
    tables_ = &ts;
    st_ = &st;
    rules_ = &rules;
    meta_ = &meta;
    max_events_ = max_events;
    enable_s3_ = enable_s3;
    ref_tok72_ = &ref_tok72;
    ref_ext_ = &ref_ext;
    ref_cf_dense_ = &ref_cf_dense;
    ref_ropp_ = &ref_ropp;
    ref_rtile_ = &ref_rtile;
    ref_ev96_ = &ref_ev96;
    ref_ev_len_ = &ref_ev_len;
    ref_desc_dense_ = &ref_desc_dense;
    encode_and_scan();
    compute_opponents();
    compute_active_and_candidates();
}

void V73CpuRefBuilder::encode_and_scan() {
    const mahcu::TableSet& ts = *tables_;
    const mahcu::State& st = *st_;
    const mahcu::RuleConfig& rules = *rules_;
    const mahcu::V72EncodeMeta& meta = *meta_;
    const int max_events = max_events_;
    auto& ref_tok72 = *ref_tok72_;
    auto& ref_ext = *ref_ext_;
    auto& ref_cf_dense = *ref_cf_dense_;
    auto& ref_ropp = *ref_ropp_;
    auto& ref_rtile = *ref_rtile_;
    auto& ref_ev96 = *ref_ev96_;
    int& ref_ev_len = *ref_ev_len_;
    auto& ref_desc_dense = *ref_desc_dense_;
    ref_tok72.assign(mahcu::kTokenFloatsV72, 0U);
    ref_ext.assign(
        static_cast<std::size_t>(mahcu::kTokenCountV72) *
            static_cast<std::size_t>(mahcu::cuda_detail::kV73TokExtCols),
        0U
    );
    ref_cf_dense.assign(
        static_cast<std::size_t>(mahcu::kNumActionsV71) *
            static_cast<std::size_t>(mahcu::cuda_detail::kV73CandFeatCols),
        0U
    );
    ref_ropp.assign(3U * 8U, 0.0F);
    ref_rtile.assign(34U * 3U, 0.0F);
    ref_ev96.assign(static_cast<std::size_t>(max_events), 0U);
    ref_desc_dense.assign(static_cast<std::size_t>(mahcu::kNumActionsV71) * 16U, -1);

    sh = mahcu::ShantenOutV71{};
    mahcu::encode_actor_tokens_v72(ts.view, st, rules, meta, false, ref_tok72.data(), &sh);

    if (max_events == mahcu::kMaxEventsV73) {
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV73]{};
        ref_ev_len = mahcu::encode_public_events_v73(st, ev_tmp);
        std::memcpy(
            ref_ev96.data(),
            ev_tmp,
            static_cast<std::size_t>(mahcu::kMaxEventsV73) * sizeof(mahcu::u32)
        );
    } else {
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV72]{};
        ref_ev_len = mahcu::encode_public_events_v72(st, ev_tmp);
        std::memcpy(
            ref_ev96.data(),
            ev_tmp,
            static_cast<std::size_t>(mahcu::kMaxEventsV72) * sizeof(mahcu::u32)
        );
    }

    mahcu::i8 comp_desc[mahcu::kNumActionsV71 * 16];
    const int lc =
        mahcu::encode_action_descriptors_v71(st, sh.riichi_tenpai_mask, nullptr, comp_desc);
    for (int k = 0; k < lc; ++k) {
        const int act_id = static_cast<int>(static_cast<mahcu::u8>(comp_desc[k * 16]));
        if (act_id >= 0 && act_id < mahcu::kNumActionsV71) {
            std::memcpy(
                ref_desc_dense.data() + static_cast<std::size_t>(act_id) * 16U,
                comp_desc + static_cast<std::size_t>(k) * 16U,
                16U
            );
        }
    }

    actor = mahcu::clamp_int(static_cast<int>(st.current_player), 0, 3);
    dealer = mahcu::clamp_int(static_cast<int>(st.round.dealer), 0, 3);
    round_idx = static_cast<int>(st.round.round);
    round_wind = (round_idx / 4) & 3;
    rlim = static_cast<int>(st.round.round_limit);
    actor_sw = static_cast<int>(st.round.seat_wind[actor]) & 3;
    actor_mc = mahcu::clamp_int(static_cast<int>(st.players.meld_counts[actor]), 0, 4);
    actor_conc = (st.players.is_hand_concealed[actor] != 0);
    actor_rii = (st.players.riichi[actor] != 0);
    active = (st.terminated == 0 && st.truncated == 0);
    target = static_cast<int>(st.round.target);
    wall_rem = mahcu::clamp_int(
        static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1,
        0,
        70
    );
    const int next_draw_seat = (target >= 0 && st.round.last_player >= 0)
        ? ((static_cast<int>(st.round.last_player) + 1) & 3)
        : ((actor + 1) & 3);
    hero_draws_left = (wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
    const int n_dora = mahcu::clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, 5);
    rstep = mahcu::clamp_int(static_cast<int>(st.round.round_step), 0, mahcu::kActionHistoryLength);

    std::memset(seen, 0, sizeof(seen));
    pub_red_mask = 0U;
    dora_mask = 0ULL;
    std::memset(omote_dora, 0, sizeof(omote_dora));
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(st.round.dora_indicators[d]);
        if (di >= 0 && di < mahcu::kTileTypesWithRed) {
            const int dif = mahcu::to_tile_type(di);
            ++seen[dif];
            if (rules.use_red_fives && mahcu::is_red_tile(di) && dif < 27) {
                pub_red_mask |= 1U << static_cast<mahcu::u32>(dif / 9);
            }
            const int df = mahcu::v72_detail::dora_next_face(dif);
            dora_mask |= 1ULL << static_cast<mahcu::u32>(df);
            ++omote_dora[df];
        }
    }

    int r_idx[4] = {
        static_cast<int>(st.players.discard_counts[0]),
        static_cast<int>(st.players.discard_counts[1]),
        static_cast<int>(st.players.discard_counts[2]),
        static_cast<int>(st.players.discard_counts[3])
    };
    mahcu::u32 passed_done = 0U;
    std::memset(passed_mask, 0, sizeof(passed_mask));
    mahcu::u64 seen_discs = 0ULL;
    std::memset(post_rii_disc, 0, sizeof(post_rii_disc));
    mahcu::u8 seen_call[4] = {};
    mahcu::u8 streak_done[4] = {};
    std::memset(pc_tsumo_streak, 0, sizeof(pc_tsumo_streak));
    int first_pr_slot[4] = {999, 999, 999, 999};
    bool found_hist_rii = false;
    const bool claim_disc_win =
        (target >= 0 && !st.round.kan_declared && st.round.last_player >= 0 &&
         st.round.last_player < 4);
    const int claim_last_p = claim_disc_win ? static_cast<int>(st.round.last_player) : -1;
    const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;
    for (int stp = rstep - 1; stp >= 0; --stp) {
        const int a = static_cast<int>(st.round.action_history[0][stp]);
        if (a < 0 || a >= 4) {
            continue;
        }
        const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
        const int tg = static_cast<int>(st.round.action_history[2][stp]);
        const bool is_disc =
            (act >= 0 && act < mahcu::kTileTypesWithRed) || act == mahcu::kActionTsumogiri;
        const bool is_call = (act >= mahcu::kActionPon && act <= mahcu::kActionChiRRed) ||
            mahcu::is_self_kan_action(act);
        if (is_disc) {
            int tile = -1;
            bool is_tsumo = (tg == 1 || act == mahcu::kActionTsumogiri);
            if (r_idx[a] > 0) {
                --r_idx[a];
                if (r_idx[a] < mahcu::kMaxRiverTiles) {
                    const mahcu::u16 rv = st.players.river[a][r_idx[a]];
                    tile = mahcu::river_tile(rv);
                    if (tile >= 0) {
                        is_tsumo = mahcu::river_is_tsumogiri(rv);
                    }
                }
            }
            if (tile < 0 && act >= 0 && act < mahcu::kTileTypesWithRed) {
                tile = act;
            }
            const bool is_live_claim_disc =
                claim_disc_win && (stp == rstep - 1) && (a == claim_last_p);
            if (a != actor) {
                passed_done |= 1U << static_cast<mahcu::u32>((a - actor + 3) & 3);
            }
            if (tile >= 0 && tile < mahcu::kTileTypesWithRed) {
                const mahcu::u64 fbit = 1ULL << static_cast<mahcu::u32>(mahcu::to_tile_type(tile));
                for (int o = 0; o < 3; ++o) {
                    if (((passed_done >> static_cast<mahcu::u32>(o)) & 1U) == 0U) {
                        if (is_live_claim_disc) {
                            const int op = (actor + 1 + o) & 3;
                            const int dop = (op - claim_last_p) & 3;
                            if (dop > 0 && dop < claim_dist_actor) {
                                passed_mask[o] |= fbit;
                            }
                        } else {
                            passed_mask[o] |= fbit;
                        }
                    }
                }
                if (!is_live_claim_disc) {
                    seen_discs |= fbit;
                }
                if (seen_call[a] == 0U) {
                    if (is_tsumo) {
                        if (streak_done[a] == 0U) {
                            ++pc_tsumo_streak[a];
                        }
                    } else {
                        streak_done[a] = 1U;
                    }
                }
            }
        } else if (is_call) {
            if (a != actor) {
                passed_done |= 1U << static_cast<mahcu::u32>((a - actor + 3) & 3);
            }
            seen_call[a] = 1U;
            streak_done[a] = 1U;
        } else if (act == mahcu::kActionRiichi) {
            if (post_rii_disc[a] == 0ULL) {
                post_rii_disc[a] = seen_discs;
            }
            found_hist_rii = true;
            for (int q = 0; q < 4; ++q) {
                first_pr_slot[q] = r_idx[q] + ((q == a) ? 1 : 0);
            }
        }
    }
    if (!found_hist_rii) {
        int best_rt = 999;
        int best_off = 4;
        for (int off = 0; off < 4; ++off) {
            const int p = (dealer + off) & 3;
            const int dc = static_cast<int>(st.players.discard_counts[p]);
            for (int s = 0; s < dc && s < mahcu::kMaxRiverTiles; ++s) {
                if (mahcu::river_is_riichi(st.players.river[p][s])) {
                    if (s < best_rt) {
                        best_rt = s;
                        best_off = off;
                    }
                    break;
                }
            }
        }
        if (best_rt < 999) {
            for (int off = 0; off < 4; ++off) {
                const int p = (dealer + off) & 3;
                first_pr_slot[p] = (off > best_off) ? best_rt : (best_rt + 1);
            }
        }
    }

    std::memset(open_mc, 0, sizeof(open_mc));
    std::memset(own_disc_mask, 0, sizeof(own_disc_mask));
    std::memset(suit_disc_cnt, 0, sizeof(suit_disc_cnt));
    std::fill(riichi_disc_slot, riichi_disc_slot + 4, -1);
    std::memset(seat_pr_push, 0, sizeof(seat_pr_push));
    for (int p = 0; p < 4; ++p) {
        const int mcp = static_cast<int>(st.players.meld_counts[p]);
        for (int m = 0; m < mcp && m < 4; ++m) {
            const mahcu::u16 mw = st.players.melds[p][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            if (!mahcu::meld_is_closed_kan(mw)) {
                ++open_mc[p];
            }
            const int tf = mahcu::meld_target_type(mw);
            if (mahcu::meld_is_chi(mw)) {
                const int lo =
                    mahcu::clamp_int(tf - mahcu::chi_index(mahcu::meld_action(mw)), 0, 31);
                ++seen[lo];
                ++seen[lo + 1];
                ++seen[lo + 2];
            } else if (tf >= 0 && tf < 34) {
                seen[tf] += mahcu::meld_is_kan(mw) ? 4 : 3;
            }
            if (rules.use_red_fives && mahcu::meld_contains_red(mw) && tf >= 0 && tf < 27) {
                pub_red_mask |= 1U << static_cast<mahcu::u32>(tf / 9);
            }
        }
        if (open_mc[p] == 0) {
            pc_tsumo_streak[p] = 0;
        }
        const int dcp = static_cast<int>(st.players.discard_counts[p]);
        for (int s = 0; s < dcp && s < mahcu::kMaxRiverTiles; ++s) {
            const mahcu::u16 rv = st.players.river[p][s];
            const int tile = mahcu::river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = mahcu::to_tile_type(tile);
            if (rv != mahcu::kEmptyRiver && !mahcu::river_is_called_away(rv) && tile < 37) {
                ++seen[f];
                if (rules.use_red_fives && mahcu::is_red_tile(tile) && f < 27) {
                    pub_red_mask |= 1U << static_cast<mahcu::u32>(f / 9);
                }
            }
            own_disc_mask[p] |= 1ULL << static_cast<mahcu::u32>(f);
            ++suit_disc_cnt[p][f < 27 ? (f / 9) : 3];
            if (mahcu::river_is_riichi(rv)) {
                riichi_disc_slot[p] = s;
            }
            if (s >= first_pr_slot[p] && !mahcu::river_is_tsumogiri(rv)) {
                ++seat_pr_push[p];
            }
        }
    }
}
