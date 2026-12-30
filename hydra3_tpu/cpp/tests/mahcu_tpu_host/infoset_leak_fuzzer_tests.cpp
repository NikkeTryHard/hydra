#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_infoset_leak_fuzzer(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
) {
    (void)tables_dir;
    (void)pool;
    (void)B;
    (void)ref_pub;
    (void)ref_priv;
    return [&]() -> int {
        // 31. Gate (a): Randomized Information-Set Leak Fuzzer (test_infoset_leak_fuzzer)
        {
            const auto& tables = pool.tables();
            const RuleConfig rules = pool.rules();
            V72EncodeMeta meta_fa = pool.meta();
            meta_fa.privq_factorization_a = true;

            auto harvest_live_states = [&](int target_n, u64 hseed) -> std::vector<State> {
                constexpr int BH = 128;
                MahCuTpuPool hpool(
                    tables_dir,
                    BH,
                    1,
                    8,
                    hseed,
                    0,
                    16,
                    true,
                    1,
                    true,
                    false,
                    kWireVersionV73
                );
                hpool.reset_cohort(0, false, true);
                const auto& hbf = hpool.buffers(0);
                std::vector<State> out;
                out.reserve(static_cast<std::size_t>(target_n));
                std::vector<i32> acts(BH, 0);
                int n_disc = 0;
                int n_claim = 0;
                int n_rii = 0;
                int n_kan = 0;
                int n_win = 0;
                int n_oorasu = 0;
                for (int step = 0; step < 320 && static_cast<int>(out.size()) < target_n; ++step) {
                    for (int g = 0; g < BH && static_cast<int>(out.size()) < target_n; ++g) {
                        const State& st = hpool.state(0, g);
                        if (!st.terminated && step >= 12) {
                            const int act_p = static_cast<int>(st.current_player) & 3;
                            const bool is_claim = (st.round.target >= 0);
                            const bool has_win = (st.legal_action_mask[kActionTsumo] != 0U) ||
                                (st.legal_action_mask[kActionRon] != 0U);
                            const bool is_rii = (st.players.riichi[act_p] != 0) ||
                                (st.players.riichi[0] != 0) || (st.players.riichi[1] != 0) ||
                                (st.players.riichi[2] != 0) || (st.players.riichi[3] != 0);
                            const bool has_kan = (st.players.n_kan[0] + st.players.n_kan[1] +
                                                  st.players.n_kan[2] + st.players.n_kan[3]) > 0;
                            const bool is_oor = (st.round.round >= 7);
                            const bool interesting = (has_win && n_win < target_n / 4) ||
                                (is_claim && n_claim < target_n / 3) ||
                                (has_kan && n_kan < target_n / 6) ||
                                (is_oor && n_oorasu < target_n / 6) ||
                                (is_rii && n_rii < target_n / 3) ||
                                (((step * 13 + g) % 17) == 0 && n_disc < target_n);
                            if (interesting) {
                                out.push_back(st);
                                if (has_win) {
                                    ++n_win;
                                }
                                if (is_claim) {
                                    ++n_claim;
                                } else {
                                    ++n_disc;
                                }
                                if (is_rii) {
                                    ++n_rii;
                                }
                                if (has_kan) {
                                    ++n_kan;
                                }
                                if (is_oor) {
                                    ++n_oorasu;
                                }
                            }
                        }
                    }
                    for (int g = 0; g < BH; ++g) {
                        const State& st = hpool.state(0, g);
                        const int lc = hbf.legal_counts.ptr[g];
                        const i32* cids =
                            hbf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
                        i32 pick = (lc > 0) ? cids[(step * 7 + g * 3) % lc] : 0;
                        if (st.legal_action_mask[kActionTsumo] != 0U && ((step + g) & 1) == 0) {
                            pick = kActionTsumo;
                        } else if (
                            st.legal_action_mask[kActionRon] != 0U && ((step + g) & 1) == 0
                        ) {
                            pick = kActionRon;
                        } else {
                            for (int i = 0; i < lc && i < 32; ++i) {
                                const i32 a = cids[i];
                                if (is_fused_riichi_action(a) || a == kActionOpenKan ||
                                    is_self_kan_action(a) || a == kActionPon ||
                                    a == kActionPonRed || is_chi_action(a)) {
                                    if (((step + g + i) % 3) == 0) {
                                        pick = a;
                                        break;
                                    }
                                }
                            }
                        }
                        acts[static_cast<std::size_t>(g)] = pick;
                    }
                    hpool.step_and_encode(0, acts.data(), false, true, true, false, false);
                }
                return out;
            };

            auto count_hero_ura_hits = [&](const State& s) -> int {
                const int actor = static_cast<int>(s.current_player) & 3;
                const int actor_mc = static_cast<int>(s.players.meld_counts[actor]);
                int hero_full[kTileTypes];
                for (int f = 0; f < kTileTypes; ++f) {
                    hero_full[f] = static_cast<int>(s.players.hand[actor][f]);
                }
                v72_detail::v72_add_melds_face34(s.players.melds[actor], actor_mc, hero_full);
                const bool can_tsumo = (s.legal_action_mask[kActionTsumo] != 0U);
                const int tgt = static_cast<int>(s.round.target);
                if (!can_tsumo && tgt >= 0 && tgt < kTileTypesWithRed) {
                    ++hero_full[to_tile_type(tgt)];
                }
                i8 ind[kMaxDoraIndicators];
                i8 ura[kMaxDoraIndicators];
                dora_indicators_for_state(s, ind, ura);
                int hits = 0;
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    if (ind[d] >= 0 && ind[d] < kTileTypesWithRed && ura[d] >= 0 &&
                        ura[d] < kTileTypesWithRed) {
                        hits += hero_full[v72_detail::dora_next_face(to_tile_type(ura[d]))];
                    }
                }
                return hits;
            };

            auto collect_unseen_slots = [&](const State& s, std::vector<int>& slots_out) {
                slots_out.clear();
                int tot_kan = 0;
                for (int p = 0; p < kPlayers; ++p) {
                    tot_kan += static_cast<int>(s.players.n_kan[p]);
                }
                tot_kan = std::min(tot_kan, kMaxKansPerRound);
                const int n_kan_doras = static_cast<int>(s.round.n_kan_doras);
                const int next_ix = clamp_int(s.round.next_deck_ix, -1, kPhysicalTiles - 1);
                const bool psq = (s.round.per_seat_queues != 0U);
                const int hi_c = psq ? kFirstDrawIndex : next_ix;
                for (int ix = 0; ix <= hi_c; ++ix) {
                    const bool drn = psq && ix >= kDeadWallTiles &&
                        static_cast<u8>(s.round.deck[ix]) == kDrawnDeckSentinel;
                    if (!drn &&
                        deck_slot_is_unseen(
                            ix,
                            hi_c,
                            n_kan_doras,
                            tot_kan,
                            rules.enable_kan_dora
                        )) {
                        slots_out.push_back(ix);
                    }
                }
            };

            struct EncodedBundle {
                std::vector<u16> tok_pub;
                std::vector<u16> tok_pub_ref;
                std::vector<u16> tok_ext;
                std::vector<u16> tok_ext_nocand;
                std::vector<u16> cand_feat;
                std::vector<u32> events_u32;
                int ev_len = 0;
                std::vector<i8> desc_bk;
                int lc = 0;
                std::vector<u16> priv_extra;
                std::vector<u16> priv_ref;
                std::vector<u8> b1;
                u64 b2_wait[3] = {};
                u64 b2_danger[3] = {};
            };

            auto encode_bundle = [&](const State& s, EncodedBundle& eb) {
                eb.tok_pub.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
                eb.tok_pub_ref.assign(static_cast<std::size_t>(kTokenFloatsV72), 0U);
                eb.tok_ext.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
                eb.tok_ext_nocand.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
                eb.cand_feat.assign(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
                eb.events_u32.assign(static_cast<std::size_t>(kMaxEventsV73), 0U);
                eb.desc_bk.assign(32U * 16U, 0);
                eb.priv_extra.assign(
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    0U
                );
                eb.priv_ref.assign(static_cast<std::size_t>(kPrivTokenFloatsV72), 0U);
                eb.b1.assign(4U * 37U, 0U);

                ShantenOutV71 sh{};
                V72SharedForV73 sh_v73{};
                encode_actor_tokens_v72_fast(
                    tables,
                    s,
                    rules,
                    meta_fa,
                    false,
                    eb.tok_pub.data(),
                    &sh,
                    &sh_v73
                );
                encode_actor_tokens_v72(tables, s, rules, meta_fa, false, eb.tok_pub_ref.data());
                PublicEventV72 ev96[kMaxEventsV73];
                eb.ev_len = encode_public_events_v73(s, ev96);
                std::memcpy(
                    eb.events_u32.data(),
                    ev96,
                    static_cast<std::size_t>(kMaxEventsV73) * sizeof(u32)
                );
                i8 d_tmp[kNumActionsV71 * 16];
                const int raw_lc =
                    encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
                eb.lc = std::min(std::max(raw_lc, 0), 32);
                if (eb.lc > 0) {
                    std::memcpy(eb.desc_bk.data(), d_tmp, static_cast<std::size_t>(eb.lc) * 16U);
                }
                encode_v73_ext_and_cand_feat(
                    tables,
                    s,
                    rules,
                    meta_fa,
                    sh,
                    eb.desc_bk.data(),
                    eb.lc,
                    eb.ev_len,
                    false,
                    eb.tok_ext.data(),
                    eb.cand_feat.data(),
                    &sh_v73
                );
                encode_v73_ext_and_cand_feat(
                    tables,
                    s,
                    rules,
                    meta_fa,
                    sh,
                    nullptr,
                    0,
                    eb.ev_len,
                    false,
                    eb.tok_ext_nocand.data(),
                    nullptr,
                    &sh_v73
                );
                encode_priv_extra_v72(
                    tables,
                    s,
                    eb.priv_extra.data(),
                    eb.b1.data(),
                    eb.b2_wait,
                    eb.b2_danger,
                    &rules,
                    true
                );
                encode_priv_tokens_v72(tables, s, rules, meta_fa, eb.priv_ref.data());
            };

            std::vector<State> snaps = harvest_live_states(320, 20263131ULL);
            // Add an explicit Oorasu Riichi Tsumo snapshot to guarantee ura-subtraction fuzzing.
            {
                State st_oor{};
                reset_state(st_oor);
                st_oor.current_player = 0;
                st_oor.round.dealer = 3;
                st_oor.round.round = 7;
                st_oor.round.round_limit = 7;
                st_oor.round.next_deck_ix = 40;
                st_oor.round.last_deck_ix = 14;
                st_oor.round.score[0] = 150;
                st_oor.round.score[1] = 260;
                st_oor.round.score[2] = 280;
                st_oor.round.score[3] = 310;
                st_oor.round.dora_indicators[0] = 0;
                st_oor.round.ura_dora_indicators[0] = 23;
                st_oor.round.deck[kFirstDoraIndicatorIndex] = 0;
                st_oor.round.deck[kFirstDoraIndicatorIndex - 1] = 23;
                i8 h0[kTileTypesWithRed] = {};
                for (int t : {1, 2, 3, 10, 11, 12, 14, 15, 16, 19, 20, 21, 24, 24}) {
                    ++h0[t];
                }
                set_player_hand(st_oor.players, 0, h0);
                i8 h_op[kTileTypesWithRed] = {};
                for (int t : {0, 0, 4, 5, 6, 7, 8, 9, 13, 17, 18, 22, 26}) {
                    ++h_op[t];
                }
                for (int op = 1; op < 4; ++op) {
                    set_player_hand(st_oor.players, op, h_op);
                }
                for (int ix = 0; ix <= 40; ++ix) {
                    if (ix != kFirstDoraIndicatorIndex && ix != kFirstDoraIndicatorIndex - 1) {
                        st_oor.round.deck[ix] = static_cast<i8>(ix % 34);
                    }
                }
                st_oor.players.riichi[0] = true;
                st_oor.legal_action_mask[kActionTsumogiri] = 1U;
                st_oor.legal_action_mask[kActionTsumo] = 1U;
                st_oor.players.legal_action_mask[0][kActionTsumogiri] = 1U;
                st_oor.players.legal_action_mask[0][kActionTsumo] = 1U;
                st_oor.players.has_yaku[0][kWinCurrentTile] = true;
                st_oor.players.fan[0][kWinCurrentTile] = 5;
                st_oor.players.fu[0][kWinCurrentTile] = 20;
                snaps.push_back(st_oor);
            }

            std::mt19937_64 rng31(0xA1B2C3D4E5F60718ULL);
            int leak_errs = 0;
            int wall_leak_errs = 0;
            std::vector<int> unseen_slots;
            std::vector<i8> tile_pool;
            for (std::size_t si = 0; si < snaps.size(); ++si) {
                const State& st = snaps[si];
                const int actor = static_cast<int>(st.current_player) & 3;
                collect_unseen_slots(st, unseen_slots);

                EncodedBundle b_orig{};
                encode_bundle(st, b_orig);

                // Check 1: Full unseen-tile scramble (opp hands + live wall + dead wall + ura + rinshan).
                State st_scr = st;
                tile_pool.clear();
                int opp_sz[3] = {};
                for (int o = 0; o < 3; ++o) {
                    const int op = (actor + 1 + o) & 3;
                    int cnt = 0;
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        for (int c = 0; c < static_cast<int>(st.players.hand_with_red[op][t]);
                             ++c) {
                            tile_pool.push_back(static_cast<i8>(t));
                            ++cnt;
                        }
                    }
                    opp_sz[o] = cnt;
                }
                for (int ix : unseen_slots) {
                    tile_pool.push_back(st.round.deck[ix]);
                }
                std::shuffle(tile_pool.begin(), tile_pool.end(), rng31);
                std::size_t pos = 0;
                for (int o = 0; o < 3; ++o) {
                    const int op = (actor + 1 + o) & 3;
                    i8 h37_op[kTileTypesWithRed] = {};
                    for (int j = 0; j < opp_sz[o] && pos < tile_pool.size(); ++j, ++pos) {
                        const int t = static_cast<int>(tile_pool[pos]);
                        if (t >= 0 && t < kTileTypesWithRed) {
                            ++h37_op[t];
                        }
                    }
                    set_player_hand(st_scr.players, op, h37_op);
                    hand_can_win_all(
                        tables,
                        st_scr.players.hand_with_red[op],
                        st_scr.players.can_win[op]
                    );
                }
                for (int ix : unseen_slots) {
                    if (pos < tile_pool.size()) {
                        st_scr.round.deck[ix] = tile_pool[pos++];
                    }
                }
                const int n_dora = revealed_omote_dora_count(
                    static_cast<int>(st_scr.round.n_kan_doras),
                    rules.enable_kan_dora
                );
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int uix = kFirstDoraIndicatorIndex - 1 - 2 * d;
                    st_scr.round.ura_dora_indicators[d] =
                        (d < n_dora && rules.enable_ura_dora && uix >= 0) ? st_scr.round.deck[uix]
                                                                          : static_cast<i8>(-1);
                }
                if ((st.legal_action_mask[kActionTsumo] != 0U ||
                     st.legal_action_mask[kActionRon] != 0U) &&
                    st.players.riichi[actor] != 0 && st.players.fu[actor][kWinCurrentTile] > 0) {
                    const int old_u = count_hero_ura_hits(st);
                    const int new_u = count_hero_ura_hits(st_scr);
                    st_scr.players.fan[actor][kWinCurrentTile] =
                        std::max(1, st.players.fan[actor][kWinCurrentTile] + (new_u - old_u));
                }

                EncodedBundle b_scr{};
                encode_bundle(st_scr, b_scr);
                if (b_orig.tok_pub != b_scr.tok_pub || b_orig.tok_pub_ref != b_scr.tok_pub_ref ||
                    b_orig.tok_ext != b_scr.tok_ext ||
                    b_orig.tok_ext_nocand != b_scr.tok_ext_nocand ||
                    b_orig.cand_feat != b_scr.cand_feat || b_orig.ev_len != b_scr.ev_len ||
                    b_orig.events_u32 != b_scr.events_u32 || b_orig.lc != b_scr.lc ||
                    b_orig.desc_bk != b_scr.desc_bk ||
                    std::memcmp(
                        st.legal_action_mask,
                        st_scr.legal_action_mask,
                        sizeof(st.legal_action_mask)
                    ) != 0) {
                    ++leak_errs;
                }

                // Check 2: Factorization-A live-wall vs dead-wall/ura/rinshan partition scramble.
                State st_wall = st;
                tile_pool.clear();
                for (int ix : unseen_slots) {
                    tile_pool.push_back(st.round.deck[ix]);
                }
                std::shuffle(tile_pool.begin(), tile_pool.end(), rng31);
                for (std::size_t j = 0; j < unseen_slots.size(); ++j) {
                    st_wall.round.deck[unseen_slots[j]] = tile_pool[j];
                }
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int uix = kFirstDoraIndicatorIndex - 1 - 2 * d;
                    st_wall.round.ura_dora_indicators[d] =
                        (d < n_dora && rules.enable_ura_dora && uix >= 0) ? st_wall.round.deck[uix]
                                                                          : static_cast<i8>(-1);
                }
                if ((st.legal_action_mask[kActionTsumo] != 0U ||
                     st.legal_action_mask[kActionRon] != 0U) &&
                    st.players.riichi[actor] != 0 && st.players.fu[actor][kWinCurrentTile] > 0) {
                    const int old_u = count_hero_ura_hits(st);
                    const int new_u = count_hero_ura_hits(st_wall);
                    st_wall.players.fan[actor][kWinCurrentTile] =
                        std::max(1, st.players.fan[actor][kWinCurrentTile] + (new_u - old_u));
                }
                EncodedBundle b_wall{};
                encode_bundle(st_wall, b_wall);
                if (b_orig.priv_extra != b_wall.priv_extra || b_orig.b1 != b_wall.b1 ||
                    std::memcmp(b_orig.b2_wait, b_wall.b2_wait, sizeof(b_orig.b2_wait)) != 0 ||
                    std::memcmp(b_orig.b2_danger, b_wall.b2_danger, sizeof(b_orig.b2_danger)) !=
                        0 ||
                    b_orig.priv_ref != b_wall.priv_ref) {
                    if (wall_leak_errs < 3) {
                        std::fprintf(
                            stderr,
                            "  [TEST 31] wall leak snap=%zu: pe=%d b1=%d b2w=%d b2d=%d pref=%d\n",
                            si,
                            int(b_orig.priv_extra != b_wall.priv_extra),
                            int(b_orig.b1 != b_wall.b1),
                            int(std::memcmp(
                                    b_orig.b2_wait,
                                    b_wall.b2_wait,
                                    sizeof(b_orig.b2_wait)
                                ) != 0),
                            int(std::memcmp(
                                    b_orig.b2_danger,
                                    b_wall.b2_danger,
                                    sizeof(b_orig.b2_danger)
                                ) != 0),
                            int(b_orig.priv_ref != b_wall.priv_ref)
                        );
                    }
                    ++wall_leak_errs;
                }
            }

            std::printf(
                "[TEST 31] Gate(a) InfoSet & Fact-A Leak Fuzzer OK: snaps=%zu pub_leaks=%d "
                "fact_a_wall_leaks=%d\n",
                snaps.size(),
                leak_errs,
                wall_leak_errs
            );
            if (snaps.size() < 256U || leak_errs != 0 || wall_leak_errs != 0) {
                std::fprintf(stderr, "FAIL: TEST 31 Gate(a) leak fuzzer failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
