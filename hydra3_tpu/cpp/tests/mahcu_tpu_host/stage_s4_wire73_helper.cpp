#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_stage_s4_open_yaku_and_bucketa(const std::string& tables_dir, MahCuTpuPool& pool) {
    (void)tables_dir;
    (void)pool;
    return [&]() -> int {
        auto set_hand25 = [](State& s, int p, const std::vector<int>& tiles37) {
            std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
            std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
            for (int t : tiles37) {
                ++s.players.hand_with_red[p][t];
                ++s.players.hand[p][to_tile_type(t)];
            }
        };
        auto bf16_f = [](u16 b) -> float {
            return v72_detail::bf16_bits_to_float(b);
        };
        auto encode_v73_state = [&](const State& s,
                                    bool pub_view,
                                    std::vector<u16>& tok128,
                                    std::vector<u16>& tok_ext,
                                    std::vector<u16>& cand_feat,
                                    std::vector<i8>& desc_bk,
                                    int& out_lc) {
            tok128.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            tok_ext.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            cand_feat.assign(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
            desc_bk.assign(32U * 16U, 0);
            ShantenOutV71 sh{};
            encode_actor_tokens_v72_fast(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                pub_view,
                tok128.data(),
                &sh
            );
            PublicEventV72 ev96[kMaxEventsV73];
            const int ev_len = encode_public_events_v73(s, ev96);
            i8 d_tmp[kNumActionsV71 * 16];
            const int raw_lc =
                encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
            out_lc = std::min(std::max(raw_lc, 0), 32);
            if (out_lc > 0) {
                std::memcpy(desc_bk.data(), d_tmp, static_cast<std::size_t>(out_lc) * 16U);
            }
            encode_v73_ext_and_cand_feat(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                sh,
                desc_bk.data(),
                out_lc,
                ev_len,
                pub_view,
                tok_ext.data(),
                cand_feat.data()
            );
        };
        auto find_cand_slot = [](const std::vector<i8>& desc_bk, int lc, int action_id) -> int {
            for (int k = 0; k < lc; ++k) {
                if (static_cast<int>(static_cast<u8>(desc_bk[static_cast<std::size_t>(k) * 16U])) ==
                    action_id) {
                    return k;
                }
            }
            return -1;
        };
        auto ext_at = [&](const std::vector<u16>& ext, int r, int c) -> float {
            return bf16_f(ext[static_cast<std::size_t>(r * kTpuTokExtColsV73 + c)]);
        };
        auto cf_at = [&](const std::vector<u16>& cf, int k, int c) -> float {
            return bf16_f(cf[static_cast<std::size_t>(k * kTpuCandFeatColsV73 + c)]);
        };
        // 25e. max_suji_danger_1meld catches 1-meld callers (open_mc == 1) while v7.2 col 108 stays 0
        {
            State s1m{};
            reset_state(s1m);
            s1m.current_player = 0;
            s1m.round.dealer = 0;
            s1m.round.dora_indicators[0] = 27;
            s1m.round.next_deck_ix = kDeadWallTiles + 40;
            s1m.players.melds[1][0] = meld_make(kActionPon, 31, 1);
            s1m.players.meld_counts[1] = 1;
            s1m.players.is_hand_concealed[1] = false;
            s1m.players.river[1][0] =
                river_pack_discard(3, false, false);  // 4m genbutsu -> 1m suji
            s1m.players.discard_counts[1] = 1;
            set_hand25(s1m, 0, {0, 1, 2, 3, 5, 6, 10, 11, 12, 14, 14, 21, 22, 26});
            s1m.legal_action_mask[3] = 1;
            s1m.legal_action_mask[5] = 1;

            std::vector<u16> tok128, ext, cf;
            std::vector<i8> dbk;
            int lc = 0;
            encode_v73_state(s1m, false, tok128, ext, cf, dbk, lc);
            const float v72_col108_live = bf16_f(tok128[static_cast<std::size_t>(5 * 128 + 108)]);
            const int k_safe = find_cand_slot(dbk, lc, 3);
            const int k_live = find_cand_slot(dbk, lc, 5);
            if (v72_col108_live != 0.0F || ext_at(ext, 3, 3) != 0.0F ||
                ext_at(ext, 0, 3) != 0.25F || ext_at(ext, 5, 3) != 1.0F ||
                ext_at(ext, 5, 4) < 0.30F || ext_at(ext, 35, 0) != 1.0F ||
                ext_at(ext, 38, 3) != 1.0F || k_safe < 0 || k_live < 0 ||
                cf_at(cf, k_safe, 11) != 1.0F || cf_at(cf, k_live, 11) != 0.0F) {
                std::fprintf(stderr, "FAIL: TEST 25e 1-meld suji danger check failed!\n");
                return 1;
            }
        }

        // 25f. encode_public_events_v73 captures 73..96 events without truncating first-row discards
        //      and matches encode_public_events_v72 bit-exact for ev_len <= 72
        {
            State sev{};
            reset_state(sev);
            sev.current_player = 0;
            sev.round.dealer = 0;
            sev.round.dora_indicators[0] = 5;
            for (int stp = 0; stp < 88; ++stp) {
                sev.round.action_history[0][stp] = static_cast<i8>(stp & 3);
                sev.round.action_history[1][stp] = static_cast<i8>(stp % 34);
                sev.round.action_history[2][stp] = static_cast<i8>(stp & 1);
            }
            sev.round.round_step = 88;  // 1 dora + 88 discards = 89 events (> 72, <= 96)

            PublicEventV72 ev72[kMaxEventsV72];
            PublicEventV72 ev96[kMaxEventsV73];
            const int n72 = encode_public_events_v72(sev, ev72);
            const int n96 = encode_public_events_v73(sev, ev96);
            bool zero_tail = true;
            for (int i = n96; i < kMaxEventsV73; ++i) {
                u32 bits = 0U;
                std::memcpy(&bits, &ev96[i], sizeof(u32));
                if (bits != 0U) {
                    zero_tail = false;
                }
            }
            if (n72 != 72 || n96 != 89 || ev96[0].kind != kPubEvDoraReveal ||
                ev96[0].tile37 != 5U || ev96[1].tile37 != 0U ||
                ev96[88].tile37 != static_cast<u32>(87 % 34) || ev72[1].tile37 == 0U ||
                !zero_tail) {
                std::fprintf(stderr, "FAIL: TEST 25f v73 89-event capture check failed!\n");
                return 1;
            }

            // Parity check for ev_len <= 72
            sev.round.round_step = 59;  // 1 dora + 59 discards = 60 events
            const int m72 = encode_public_events_v72(sev, ev72);
            const int m96 = encode_public_events_v73(sev, ev96);
            bool zero_pad96 = true;
            for (int i = m96; i < kMaxEventsV73; ++i) {
                u32 bits = 0U;
                std::memcpy(&bits, &ev96[i], sizeof(u32));
                if (bits != 0U) {
                    zero_pad96 = false;
                }
            }
            if (m72 != 60 || m96 != 60 ||
                std::memcmp(ev72, ev96, static_cast<std::size_t>(m72) * sizeof(PublicEventV72)) !=
                    0 ||
                !zero_pad96) {
                std::fprintf(stderr, "FAIL: TEST 25f v73 <=72 parity check failed!\n");
                return 1;
            }
        }

        // 25g. Zero hidden-hand/wall/ura leakage on public_view == true and zero opp/wall/ura leak on false
        {
            State slk1{};
            reset_state(slk1);
            slk1.current_player = 0;
            slk1.round.round = 4;
            slk1.round.dealer = 1;
            slk1.round.last_player = 1;
            slk1.round.target = 4;
            slk1.round.dora_indicators[0] = 3;
            slk1.round.ura_dora_indicators[0] = 8;
            slk1.round.next_deck_ix = kDeadWallTiles + 30;
            set_hand25(slk1, 0, {4, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 24, 25});
            set_hand25(slk1, 1, {0, 0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 27, 27});
            slk1.players.melds[2][0] = meld_make(kActionPon, 32, 1);
            slk1.players.meld_counts[2] = 1;
            slk1.players.is_hand_concealed[2] = false;
            slk1.players.river[1][0] = river_pack_discard(4, false, false);
            slk1.players.discard_counts[1] = 1;
            slk1.legal_action_mask[kActionPon] = 1;
            slk1.legal_action_mask[kActionPonRed] = 1;
            slk1.legal_action_mask[kActionPass] = 1;

            State slk2 = slk1;
            // Mutate opponents' hands, deck, and face-down ura_dora_indicators
            set_hand25(slk2, 1, {18, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29, 30});
            slk2.round.ura_dora_indicators[0] = 15;
            for (int ix = 0; ix < kPhysicalTiles; ++ix) {
                slk2.round.deck[ix] = static_cast<i8>((ix * 7 + 3) % 34);
            }

            std::vector<u16> t1, e1, c1, t2, e2, c2;
            std::vector<i8> d1, d2;
            int lc1 = 0;
            int lc2 = 0;
            encode_v73_state(slk1, false, t1, e1, c1, d1, lc1);
            encode_v73_state(slk2, false, t2, e2, c2, d2, lc2);
            if (e1 != e2 || c1 != c2) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25g public_view=false leaked opp hand/deck/ura!\n"
                );
                return 1;
            }

            // Now also mutate Hero's concealed hand and verify public_view == true is 100% invariant & cand_feat == 0
            State slk3 = slk2;
            set_hand25(slk3, 0, {0, 1, 2, 7, 8, 9, 17, 18, 26, 27, 28, 29, 30});
            std::vector<u16> tp1, ep1, cp1, tp3, ep3, cp3;
            encode_v73_state(slk1, true, tp1, ep1, cp1, d1, lc1);
            encode_v73_state(slk3, true, tp3, ep3, cp3, d2, lc2);
            bool cp_all_zero = true;
            for (u16 v : cp1) {
                if (v != 0U) {
                    cp_all_zero = false;
                }
            }
            for (u16 v : cp3) {
                if (v != 0U) {
                    cp_all_zero = false;
                }
            }
            if (ep1 != ep3 || !cp_all_zero) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25g public_view=true leaked hidden hand/wall or non-zero "
                    "cand_feat!\n"
                );
                return 1;
            }
        }

        // 25h. Bucket A v7.3 feature fixes (P1-1, P1-3a, P1-3b, P1-4)
        {
            std::vector<u16> tok128;
            std::vector<u16> ext;
            std::vector<u16> cf;
            std::vector<i8> dbk;
            int lc = 0;

            // (a) P1-1: Open Pon(5p) has yakuless 6-live discard (2m, idx 1) before yaku-preserving
            // 3-live Tanyao discard (9s, idx 26). Normal play picks 9s (c4_yaku_ready_all > 0.5);
            // late-wall Keishiki (live_wall <= 12) reverts to higher-ukeire 2m (6 live).
            State sp1{};
            reset_state(sp1);
            sp1.current_player = 0;
            sp1.round.dealer = 1;
            sp1.round.last_player = 1;
            sp1.round.target = 13;  // black 5p
            sp1.round.dora_indicators[0] = 27;
            sp1.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand25(sp1, 0, {1, 10, 11, 12, 13, 13, 19, 20, 21, 23, 24, 25, 26});
            sp1.legal_action_mask[kActionPon] = 1;
            sp1.legal_action_mask[kActionPass] = 1;
            encode_v73_state(sp1, false, tok128, ext, cf, dbk, lc);
            const int k_pon1 = find_cand_slot(dbk, lc, kActionPon);
            if (k_pon1 < 0 || cf_at(cf, k_pon1, 0) != 1.0F || cf_at(cf, k_pon1, 4) <= 0.5F ||
                cf_at(cf, k_pon1, 2) >= 0.12F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(a) P1-1 yaku-preserving post-call discard failed "
                    "(k=%d sh=%.3f uk=%.4f yr=%.3f)\n",
                    k_pon1,
                    k_pon1 >= 0 ? static_cast<double>(cf_at(cf, k_pon1, 0)) : -9.0,
                    k_pon1 >= 0 ? static_cast<double>(cf_at(cf, k_pon1, 2)) : -9.0,
                    k_pon1 >= 0 ? static_cast<double>(cf_at(cf, k_pon1, 4)) : -9.0
                );
                return 1;
            }
            sp1.round.next_deck_ix = kDeadWallTiles + 5;  // live_wall == 6 <= 12
            encode_v73_state(sp1, false, tok128, ext, cf, dbk, lc);
            const int k_pon1_kei = find_cand_slot(dbk, lc, kActionPon);
            if (k_pon1_kei < 0 || cf_at(cf, k_pon1_kei, 2) <= 0.15F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(a) P1-1 Keishiki late-wall ukeire preference failed "
                    "(uk=%.4f)\n",
                    k_pon1_kei >= 0 ? static_cast<double>(cf_at(cf, k_pon1_kei, 2)) : -9.0
                );
                return 1;
            }
            // Non-furiten yaku-ready discard (3 live) beats furiten yaku-ready discard (5 live).
            State sp1f{};
            reset_state(sp1f);
            sp1f.current_player = 0;
            sp1f.round.dealer = 1;
            sp1f.round.last_player = 1;
            sp1f.round.target = 13;  // black 5p
            sp1f.round.dora_indicators[0] = 27;
            sp1f.round.next_deck_ix = kDeadWallTiles + 40;
            sp1f.players.river[0][0] = river_pack_discard(20, false, false);  // 3s -> furiten
            sp1f.players.discard_counts[0] = 1;
            set_hand25(sp1f, 0, {1, 10, 11, 12, 13, 13, 14, 15, 16, 20, 21, 22, 23});
            sp1f.legal_action_mask[kActionPon] = 1;
            sp1f.legal_action_mask[kActionPass] = 1;
            encode_v73_state(sp1f, false, tok128, ext, cf, dbk, lc);
            const int k_pon1f = find_cand_slot(dbk, lc, kActionPon);
            if (k_pon1f < 0 || cf_at(cf, k_pon1f, 4) <= 0.5F || cf_at(cf, k_pon1f, 10) != 0.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(a) P1-1 non-furiten post-call preference failed "
                    "(yr=%.3f fur=%.2f)\n",
                    k_pon1f >= 0 ? static_cast<double>(cf_at(cf, k_pon1f, 4)) : -9.0,
                    k_pon1f >= 0 ? static_cast<double>(cf_at(cf, k_pon1f, 10)) : -9.0
                );
                return 1;
            }

            // (b) P1-3a: locked_yaku_han_v73 on all-terminal/honor hand does NOT double-count
            // chanta/junchan + honroutou.
            i8 h_hon[kTileTypesWithRed] = {};
            h_hon[8] = 3;  // 999m
            h_hon[9] = 2;  // 11p
            h_hon[26] = 2;  // 99s
            h_hon[29] = 2;  // WW (guest)
            h_hon[30] = 1;  // N (guest)
            u16 m_hon[kMaxMelds] = {
                meld_make(kActionPon, 0, 1),
                kEmptyMeld,
                kEmptyMeld,
                kEmptyMeld,
            };
            const YakuDist16V73 yd_hon =
                compute_yaku_dist16_v73(h_hon, m_hon, 1, false, nullptr, 0, 1);
            YakuDist16V73 yd_all_term{};
            yd_all_term.honroutou = 0U;
            yd_all_term.junchan = 0U;
            yd_all_term.chanta = 0U;
            if (yd_hon.honroutou != 0U || yd_hon.chanta != 0U ||
                locked_yaku_han_v73(yd_hon, false) != 2 || locked_yaku_han_v73(yd_hon, true) != 2 ||
                locked_yaku_han_v73(yd_all_term, false) != 2 ||
                locked_yaku_han_v73(yd_all_term, true) != 2) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(b) P1-3a honroutou/junchan/chanta mutex failed "
                    "(hon=%u ch=%u open=%d conc=%d term_open=%d term_conc=%d)\n",
                    static_cast<unsigned>(yd_hon.honroutou),
                    static_cast<unsigned>(yd_hon.chanta),
                    locked_yaku_han_v73(yd_hon, false),
                    locked_yaku_han_v73(yd_hon, true),
                    locked_yaku_han_v73(yd_all_term, false),
                    locked_yaku_han_v73(yd_all_term, true)
                );
                return 1;
            }

            // (c) P1-3b: post_sh == 1 Chinitsu hand reflects > 1 yaku han in c5_han_min across
            // Discard, Pass, and Call (0 dora, 0 aka -> old 1-han floor gave 0.125).
            State sch_d{};
            reset_state(sch_d);
            sch_d.current_player = 0;
            sch_d.round.dealer = 1;
            sch_d.round.dora_indicators[0] = 27;  // South dora -> 0 dora in hand
            sch_d.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand25(sch_d, 0, {0, 0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 8, 9, 30});
            sch_d.legal_action_mask[30] = 1;
            encode_v73_state(sch_d, false, tok128, ext, cf, dbk, lc);
            const int k_ch_d = find_cand_slot(dbk, lc, 30);

            State sch_c{};
            reset_state(sch_c);
            sch_c.current_player = 0;
            sch_c.round.dealer = 1;
            sch_c.round.last_player = 1;
            sch_c.round.target = 0;  // 1m
            sch_c.round.dora_indicators[0] = 27;
            sch_c.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand25(sch_c, 0, {0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 8, 9, 18});
            sch_c.legal_action_mask[kActionPon] = 1;
            sch_c.legal_action_mask[kActionPass] = 1;
            std::vector<u16> tok128_c;
            std::vector<u16> ext_c;
            std::vector<u16> cf_c;
            std::vector<i8> dbk_c;
            int lc_c = 0;
            encode_v73_state(sch_c, false, tok128_c, ext_c, cf_c, dbk_c, lc_c);
            const int k_ch_p = find_cand_slot(dbk_c, lc_c, kActionPass);
            const int k_ch_pon = find_cand_slot(dbk_c, lc_c, kActionPon);
            if (k_ch_d < 0 || k_ch_p < 0 || k_ch_pon < 0 || cf_at(cf, k_ch_d, 0) >= 0.99F ||
                cf_at(cf_c, k_ch_p, 0) >= 0.99F || cf_at(cf_c, k_ch_pon, 0) >= 0.99F ||
                cf_at(cf, k_ch_d, 5) < 0.5F || cf_at(cf_c, k_ch_p, 5) < 0.5F ||
                cf_at(cf_c, k_ch_pon, 5) < 0.5F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(c) P1-3b 1-shanten Chinitsu c5_han_min failed "
                    "(disc[0,5]=%.3f,%.3f pass[0,5]=%.3f,%.3f pon[0,5]=%.3f,%.3f)\n",
                    k_ch_d >= 0 ? static_cast<double>(cf_at(cf, k_ch_d, 0)) : -9.0,
                    k_ch_d >= 0 ? static_cast<double>(cf_at(cf, k_ch_d, 5)) : -9.0,
                    k_ch_p >= 0 ? static_cast<double>(cf_at(cf_c, k_ch_p, 0)) : -9.0,
                    k_ch_p >= 0 ? static_cast<double>(cf_at(cf_c, k_ch_p, 5)) : -9.0,
                    k_ch_pon >= 0 ? static_cast<double>(cf_at(cf_c, k_ch_pon, 0)) : -9.0,
                    k_ch_pon >= 0 ? static_cast<double>(cf_at(cf_c, k_ch_pon, 5)) : -9.0
                );
                return 1;
            }

            // (d) P1-4: live_wall <= 12 Keishiki Call & Discard c13_reversal_tier match Pass's
            // Ryukyoku scale for both tenpai (col 119) and noten (col 122).
            State sk_call{};
            reset_state(sk_call);
            sk_call.current_player = 0;
            sk_call.round.dealer = 1;
            sk_call.round.last_player = 3;
            sk_call.round.target = 13;  // 5p
            sk_call.round.score[0] = 250;
            sk_call.round.score[1] = 255;
            sk_call.round.score[2] = 245;
            sk_call.round.score[3] = 250;
            sk_call.round.dora_indicators[0] = 27;
            sk_call.round.next_deck_ix = kDeadWallTiles + 5;  // live_wall == 6 <= 12
            set_hand25(sk_call, 0, {0, 1, 2, 10, 11, 12, 13, 13, 19, 20, 21, 24, 30});
            sk_call.legal_action_mask[kActionPon] = 1;  // tenpai
            sk_call.legal_action_mask[kActionChiR] = 1;  // noten
            sk_call.legal_action_mask[kActionPass] = 1;  // noten
            encode_v73_state(sk_call, false, tok128, ext, cf, dbk, lc);
            const float ry_tp = bf16_f(tok128[static_cast<std::size_t>(38 * 128 + 119)]);
            const float ry_nt = bf16_f(tok128[static_cast<std::size_t>(38 * 128 + 122)]);
            const int k_kpon = find_cand_slot(dbk, lc, kActionPon);
            const int k_kchi = find_cand_slot(dbk, lc, kActionChiR);
            const int k_kpass = find_cand_slot(dbk, lc, kActionPass);

            State sk_pass_tp = sk_call;
            std::memset(sk_pass_tp.legal_action_mask, 0, sizeof(sk_pass_tp.legal_action_mask));
            set_hand25(sk_pass_tp, 0, {0, 1, 2, 10, 11, 12, 13, 13, 13, 19, 20, 21, 24});
            sk_pass_tp.legal_action_mask[kActionPass] = 1;  // tenpai
            std::vector<u16> tok128_p;
            std::vector<u16> ext_p;
            std::vector<u16> cf_p;
            std::vector<i8> dbk_p;
            int lc_p = 0;
            encode_v73_state(sk_pass_tp, false, tok128_p, ext_p, cf_p, dbk_p, lc_p);
            const int k_kpass_tp = find_cand_slot(dbk_p, lc_p, kActionPass);

            State sk_disc{};
            reset_state(sk_disc);
            sk_disc.current_player = 0;
            sk_disc.round.dealer = 1;
            sk_disc.round.score[0] = 250;
            sk_disc.round.score[1] = 255;
            sk_disc.round.score[2] = 245;
            sk_disc.round.score[3] = 250;
            sk_disc.round.dora_indicators[0] = 27;
            sk_disc.round.next_deck_ix = kDeadWallTiles + 5;  // live_wall == 6 <= 12
            set_hand25(sk_disc, 0, {0, 1, 2, 10, 11, 12, 13, 13, 13, 19, 20, 21, 24, 30});
            sk_disc.legal_action_mask[30] = 1;  // tenpai discard
            sk_disc.legal_action_mask[0] = 1;  // noten discard
            std::vector<u16> tok128_d;
            std::vector<u16> ext_d;
            std::vector<u16> cf_d;
            std::vector<i8> dbk_d;
            int lc_d = 0;
            encode_v73_state(sk_disc, false, tok128_d, ext_d, cf_d, dbk_d, lc_d);
            const int k_kd_tp = find_cand_slot(dbk_d, lc_d, 30);
            const int k_kd_nt = find_cand_slot(dbk_d, lc_d, 0);

            if (ry_tp <= 0.1F || ry_nt >= -0.1F || k_kpon < 0 || k_kchi < 0 || k_kpass < 0 ||
                k_kpass_tp < 0 || k_kd_tp < 0 || k_kd_nt < 0 || cf_at(cf, k_kpon, 13) != ry_tp ||
                cf_at(cf_p, k_kpass_tp, 13) != ry_tp || cf_at(cf_d, k_kd_tp, 13) != ry_tp ||
                cf_at(cf, k_kchi, 13) != ry_nt || cf_at(cf, k_kpass, 13) != ry_nt ||
                cf_at(cf_d, k_kd_nt, 13) != ry_nt) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25h(d) P1-4 Keishiki Ryukyoku c13 parity failed "
                    "(ry=%.4f/%.4f pon=%.4f pass_tp=%.4f disc_tp=%.4f chi=%.4f pass_nt=%.4f "
                    "disc_nt=%.4f)\n",
                    static_cast<double>(ry_tp),
                    static_cast<double>(ry_nt),
                    k_kpon >= 0 ? static_cast<double>(cf_at(cf, k_kpon, 13)) : -9.0,
                    k_kpass_tp >= 0 ? static_cast<double>(cf_at(cf_p, k_kpass_tp, 13)) : -9.0,
                    k_kd_tp >= 0 ? static_cast<double>(cf_at(cf_d, k_kd_tp, 13)) : -9.0,
                    k_kchi >= 0 ? static_cast<double>(cf_at(cf, k_kchi, 13)) : -9.0,
                    k_kpass >= 0 ? static_cast<double>(cf_at(cf, k_kpass, 13)) : -9.0,
                    k_kd_nt >= 0 ? static_cast<double>(cf_at(cf_d, k_kd_nt, 13)) : -9.0
                );
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
