#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_safebayes_riichi_live_capture_and_synthetic(const std::string& tables_dir) {
    // Part 22c: Live natural ExtEvalPool Riichi capture -> K=64 SWAR worlds ->
    // encode_safebayes_riichi_batch (wire v6 & wire v7) + Hand A vs Hand B synthetic test.
    {
        BeliefSearchPool sp_tb(tables_dir, 16, 2);
        hydra3::tpu_ext::ExtEvalPool
            ext_live(tables_dir, 32, 1, 4, "v72", false, false, kWireVersionV72, kWireVersionV72);
        ext_live.reset_ext_eval(0x22C001ULL, 128, false, true, false, "v72");
        const std::vector<int> b32 = {32};
        ext_live.prepare_cohort_initial(0, b32, b32);

        std::vector<State> cap_roots;
        std::vector<u8> cap_snaps;
        constexpr std::size_t kSB = sizeof(RiichiSnapSlot);
        bool saw_live_kyoku_clear = false;
        std::array<u8, 32> prev_mask{};

        for (int step = 0; step < 400 && (cap_roots.size() < 4U || !saw_live_kyoku_clear); ++step) {
            const auto& coh = ext_live.cohort(0);
            for (int g = 0; g < 32; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                if (prev_mask[gu] != 0U && coh.riichi_snap_mask[gu] == 0U) {
                    saw_live_kyoku_clear = true;
                }
                prev_mask[gu] = coh.riichi_snap_mask[gu];
            }
            if (cap_roots.size() < 4U && coh.n_hero > 0) {
                std::vector<i32> h_slots(static_cast<std::size_t>(coh.n_hero));
                for (int i = 0; i < coh.n_hero; ++i) {
                    h_slots[static_cast<std::size_t>(i)] = i;
                }
                std::vector<u8> sb(static_cast<std::size_t>(coh.n_hero) * 4U * kSB, 0U);
                std::vector<u8> sm(static_cast<std::size_t>(coh.n_hero), 0U);
                ext_live.get_hero_riichi_snaps(0, h_slots.data(), coh.n_hero, sb.data(), sm.data());
                for (int i = 0; i < coh.n_hero && cap_roots.size() < 4U; ++i) {
                    const int lane = coh.hero_nn_lanes[static_cast<std::size_t>(i)];
                    const State& st = coh.states[static_cast<std::size_t>(lane)];
                    const int hero = static_cast<int>(st.current_player) & 3;
                    const u8 opp_bits = static_cast<u8>(
                        sm[static_cast<std::size_t>(i)] &
                        ~static_cast<u8>(1U << static_cast<unsigned>(hero))
                    );
                    if (opp_bits != 0U && !st.terminated) {
                        cap_roots.push_back(st);
                        const u8* src = sb.data() + static_cast<std::size_t>(i) * 4U * kSB;
                        cap_snaps.insert(cap_snaps.end(), src, src + 4U * kSB);
                    }
                }
            }
            std::vector<i32> h_acts(static_cast<std::size_t>(std::max(1, coh.n_hero)), 0);
            std::vector<i32> o_acts(static_cast<std::size_t>(std::max(1, coh.n_opp)), 0);
            auto pick_riichi_seeking = [&](const State& st_p, const i32* cands, int nl, int stp) {
                int best = (nl > 0) ? (stp % nl) : 0;
                int pass_c = -1;
                for (int c = 0; c < nl && c < 32; ++c) {
                    if (cands[c] == kActionTsumo || cands[c] == kActionRon ||
                        is_fused_riichi_action(cands[c])) {
                        return c;
                    }
                    if (cands[c] == kActionPass) {
                        pass_c = c;
                    }
                }
                if (pass_c >= 0) {
                    return pass_c;
                }
                const int p = static_cast<int>(st_p.current_player) & 3;
                int best_sh = 99;
                for (int c = 0; c < nl && c < 32; ++c) {
                    const int a = cands[c];
                    const int dt = (a == kActionTsumogiri) ? static_cast<int>(st_p.round.last_draw)
                                                           : (is_discard_action(a) ? a : -1);
                    if (dt < 0 || dt >= kTileTypesWithRed) {
                        continue;
                    }
                    i32 h34[kTileTypes];
                    for (int t = 0; t < kTileTypes; ++t) {
                        h34[t] = static_cast<i32>(st_p.players.hand[p][t]);
                    }
                    const int f = to_tile_type(dt);
                    if (h34[f] <= 0) {
                        continue;
                    }
                    --h34[f];
                    const int sh = shanten_normal(sp_tb.tables(), h34);
                    if (sh < best_sh) {
                        best_sh = sh;
                        best = c;
                    }
                }
                return best;
            };
            for (int hs = 0; hs < coh.n_hero; ++hs) {
                const int lane = coh.hero_nn_lanes[static_cast<std::size_t>(hs)];
                const i32* cands =
                    coh.hero_cand_actions.data() + static_cast<std::size_t>(hs) * 32U;
                const int nl = coh.hero_legal_counts.ptr[hs];
                h_acts[static_cast<std::size_t>(hs)] = pick_riichi_seeking(
                    coh.states[static_cast<std::size_t>(lane)],
                    cands,
                    nl,
                    step
                );
            }
            for (int os = 0; os < coh.n_opp; ++os) {
                const int lane = coh.opp_nn_lanes[static_cast<std::size_t>(os)];
                const i32* cands =
                    coh.opp_v72_cand_actions.data() + static_cast<std::size_t>(os) * 32U;
                const int nl = coh.opp_v72_legal_counts.ptr[os];
                o_acts[static_cast<std::size_t>(os)] = pick_riichi_seeking(
                    coh.states[static_cast<std::size_t>(lane)],
                    cands,
                    nl,
                    step
                );
            }
            ext_live.step_and_prepare_indexed(
                0,
                hydra3::tpu_ext::ExtOppKind::kV72,
                h_acts.data(),
                coh.n_hero,
                o_acts.data(),
                coh.n_opp,
                b32,
                b32
            );
        }

        if (cap_roots.empty() || !saw_live_kyoku_clear) {
            std::fprintf(
                stderr,
                "FAIL[22c]: live capture incomplete (roots=%zu clear=%d)\n",
                cap_roots.size(),
                saw_live_kyoku_clear ? 1 : 0
            );
            return false;
        }

        BeliefSearchPool sp_v6(tables_dir, 64, 4, RuleConfig::tenhou_houou(), kWireVersionV72);
        BeliefSearchPool sp_v7(tables_dir, 64, 4, RuleConfig::tenhou_houou(), kWireVersionV73);
        const int G = static_cast<int>(cap_roots.size());
        constexpr int K = 64;
        SampleWorldsBatchOpts wopts{};
        wopts.seed = 0x22C064ULL;
        const auto swb = sample_conserved_worlds_b1_b2_batch(
            sp_v6,
            cap_roots.data(),
            G,
            nullptr,
            nullptr,
            K,
            wopts
        );

        auto verify_batch = [&](BeliefSearchPool& sp_cur, const char* tag) -> bool {
            const auto sb_res = encode_safebayes_riichi_batch(
                sp_cur,
                cap_roots.data(),
                G,
                cap_snaps.data(),
                swb.worlds_4x37.ptr,
                swb.world_valid.ptr,
                K,
                0x22C999ULL
            );
            if (sb_res.n_items <= 0) {
                std::fprintf(stderr, "FAIL[22c-%s]: n_items==0 on live Riichi roots\n", tag);
                return false;
            }
            const auto evu = static_cast<std::size_t>(sb_res.max_events);
            // Track first item index per (g, active_opp_ord) to verify bit-identical events_u32
            // across all K valid worlds of the same (g, opp).
            std::vector<int> pair_first_item;
            int prev_g = -1;
            int prev_k = -1;
            int cur_pair = -1;
            for (int idx = 0; idx < sb_res.n_items; ++idx) {
                const auto iu = static_cast<std::size_t>(idx);
                const int g = sb_res.item_g.ptr[iu];
                const int k = sb_res.item_k.ptr[iu];
                if (g != prev_g || k <= prev_k) {
                    ++cur_pair;
                    pair_first_item.push_back(idx);
                }
                prev_g = g;
                prev_k = k;

                const int ci = sb_res.target_c_idx.ptr[iu];
                const int lc = sb_res.legal_counts.ptr[iu];
                if (ci < 0 || ci >= lc) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-%s]: item=%d (g=%d k=%d) invalid target_c_idx=%d lc=%d\n",
                        tag,
                        idx,
                        g,
                        k,
                        ci,
                        lc
                    );
                    return false;
                }
                const int aid = static_cast<int>(static_cast<u8>(
                    sb_res.desc_bk.ptr[iu * 32U * 16U + static_cast<std::size_t>(ci) * 16U]
                ));
                if (!is_fused_riichi_action(aid)) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-%s]: item=%d target aid=%d not fused Riichi\n",
                        tag,
                        idx,
                        aid
                    );
                    return false;
                }
                const int ref_idx = pair_first_item[static_cast<std::size_t>(cur_pair)];
                const auto ru = static_cast<std::size_t>(ref_idx);
                if (sb_res.event_lens.ptr[iu] != sb_res.event_lens.ptr[ru] ||
                    std::memcmp(
                        sb_res.events_u32.ptr + iu * evu,
                        sb_res.events_u32.ptr + ru * evu,
                        evu * sizeof(u32)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-%s]: events_u32 mismatch within pair=%d item=%d vs %d\n",
                        tag,
                        cur_pair,
                        idx,
                        ref_idx
                    );
                    return false;
                }
            }
            if (sp_cur.wire_version() >= kWireVersionV73) {
                if (sb_res.tok_ext_u16.count !=
                        static_cast<std::size_t>(sb_res.n_items) *
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) ||
                    sb_res.cand_feat_u16.count !=
                        static_cast<std::size_t>(sb_res.n_items) *
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73)) {
                    std::fprintf(stderr, "FAIL[22c-%s]: v73 ext/cand_feat size mismatch\n", tag);
                    return false;
                }
            }
            return true;
        };

        if (!verify_batch(sp_v6, "v72") || !verify_batch(sp_v7, "v73")) {
            return false;
        }

        // Synthetic Hand A vs Hand B + live_wall == 4 + pre-t_R vs post-t_R furiten penalty +
        // red-5 duplicate rejection.
        {
            State pre_tR{};
            reset_state(pre_tR);
            pre_tR.current_player = 1;
            pre_tR.round.dealer = 0;
            pre_tR.round.round = 1;
            pre_tR.round.dora_indicators[0] = 27;  // East -> South dora
            // Exact live_wall == 4 (last legal Riichi turn!): next_deck_ix - last_deck_ix + 1 == 4.
            pre_tR.round.last_deck_ix = kDeadWallTiles;
            pre_tR.round.next_deck_ix = kDeadWallTiles + 3;
            // Pre-t_R river for Opp 1 contains 1m (0).
            pre_tR.players.river[1][0] = river_pack_discard(0, false, false);
            pre_tR.players.discard_counts[1] = 1;
            pre_tR.round.action_history[0][0] = 1;
            pre_tR.round.action_history[1][0] = 0;
            pre_tR.round.action_history[2][0] = 0;
            pre_tR.round.round_step = 1;

            // Current root (Hero = seat 0): Opp 1 declared tedashi Riichi discarding 5m (4),
            // and afterwards Hero discarded 5s (22).
            State cur = pre_tR;
            cur.current_player = 0;
            cur.round.next_deck_ix = kDeadWallTiles + 1;
            cur.players.riichi[1] = true;
            cur.players.river[1][1] = river_pack_discard(4, false, true);
            cur.players.discard_counts[1] = 2;
            cur.players.river[0][0] = river_pack_discard(22, false, false);
            cur.players.discard_counts[0] = 1;
            cur.round.action_history[0][1] = 1;
            cur.round.action_history[1][1] = kActionRiichi;
            cur.round.action_history[2][1] = -1;
            cur.round.action_history[0][2] = 1;
            cur.round.action_history[1][2] = 4;
            cur.round.action_history[2][2] = 0;
            cur.round.action_history[0][3] = 0;
            cur.round.action_history[1][3] = 22;
            cur.round.action_history[2][3] = 0;
            cur.round.round_step = 4;

            std::array<RiichiSnapSlot, 4> snaps4{};
            snaps4[1].state = pre_tR;
            scrub_riichi_snap_state(snaps4[1].state, 1, 4, false);
            snaps4[1].valid = 1U;
            snaps4[1].d_tile37 = 4U;  // tedashi 5m
            snaps4[1].is_tsumogiri = 0U;

            // K = 4 worlds for Opp 1 (zone 0):
            //   k=0 Hand A (natural Riichi: 123m 456p 78p 28z*3 99s -> waits 6p/9p, clean!)
            //   k=1 Hand B (complete Tsumo hand when +5m, waits ONLY on 5m == to_tile_type(d_tile37):
            //               123m 456p 789s 28z*3 5m -> post_tR_furiten_pen == 0.0F, zero self-furiten double-count!)
            //   k=2 Pre-t_R furiten ONLY (waits on 1m=0, in own_disc_mask_at_tR, NOT post_tR_genb): 23m 456p 789s 28z*3 99p (waits 1m/4m) -> post_tR_furiten_pen == 0.0F!
            //   k=3 Post-t_R furiten (waits on 5s=22, discarded AFTER t_R): 123m 456p 28z*3 99p 20,21s (34s waits 2s/5s) -> post_tR_furiten_pen == -2.5F!
            constexpr int KS = 4;
            std::vector<u8> w_syn(KS * 148U, 0U);
            const int ha[13] = {0, 1, 2, 12, 13, 14, 15, 16, 28, 28, 28, 26, 26};
            const int hb[13] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 28, 28, 28, 4};
            const int h2[13] = {1, 2, 12, 13, 14, 24, 25, 26, 28, 28, 28, 17, 17};
            const int h3[13] = {0, 1, 2, 12, 13, 14, 28, 28, 28, 17, 17, 20, 21};
            for (int i = 0; i < 13; ++i) {
                ++w_syn[0U * 148U + static_cast<std::size_t>(ha[i])];
                ++w_syn[1U * 148U + static_cast<std::size_t>(hb[i])];
                ++w_syn[2U * 148U + static_cast<std::size_t>(h2[i])];
                ++w_syn[3U * 148U + static_cast<std::size_t>(h3[i])];
            }
            const u8 wv_syn[KS] = {1U, 1U, 1U, 1U};
            const auto syn_res = encode_safebayes_riichi_batch(
                sp_v6,
                &cur,
                1,
                reinterpret_cast<const u8*>(snaps4.data()),
                w_syn.data(),
                wv_syn,
                KS,
                0x22C555ULL
            );
            if (syn_res.n_items != KS || syn_res.has_riichi_mask.ptr[0] != 1U) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: n_items=%d has_riichi_mask=%u\n",
                    syn_res.n_items,
                    static_cast<unsigned>(syn_res.has_riichi_mask.ptr[0])
                );
                return false;
            }
            auto has_action = [&](int item, int want_act) -> bool {
                const int lc = syn_res.legal_counts.ptr[item];
                const i8* db = syn_res.desc_bk.ptr + static_cast<std::size_t>(item) * 32U * 16U;
                for (int c = 0; c < lc; ++c) {
                    if (static_cast<int>(static_cast<u8>(db[c * 16])) == want_act) {
                        return true;
                    }
                }
                return false;
            };
            const int want_act = kActionRiichiDiscardFirst + 4;
            for (int k = 0; k < KS; ++k) {
                const int ci = syn_res.target_c_idx.ptr[k];
                const int lc = syn_res.legal_counts.ptr[k];
                if (ci < 0 || ci >= lc) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-syn]: k=%d (live_wall==4) target_c_idx=%d lc=%d\n",
                        k,
                        ci,
                        lc
                    );
                    return false;
                }
                const int got_a =
                    static_cast<int>(static_cast<u8>(syn_res.desc_bk.ptr
                                                         [static_cast<std::size_t>(k) * 32U * 16U +
                                                          static_cast<std::size_t>(ci) * 16U]));
                if (got_a != want_act) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-syn]: k=%d got_act=%d want=%d\n",
                        k,
                        got_a,
                        want_act
                    );
                    return false;
                }
            }
            // Hand A must NOT have kActionTsumo; Hand B MUST have kActionTsumo!
            if (has_action(0, kActionTsumo) || !has_action(1, kActionTsumo)) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: Hand A/B kActionTsumo mismatch (A=%d B=%d)\n",
                    has_action(0, kActionTsumo) ? 1 : 0,
                    has_action(1, kActionTsumo) ? 1 : 0
                );
                return false;
            }
            // Row 34 col 56 (can_win_action) == 0 for Hand A, 1.0 (0x3F80) for Hand B.
            const u16 win_a = syn_res.tok_pad128_u16.ptr[0U * 39U * 128U + 34U * 128U + 56U];
            const u16 win_b = syn_res.tok_pad128_u16.ptr[1U * 39U * 128U + 34U * 128U + 56U];
            if (win_a != 0x0000U || win_b != 0x3F80U) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: Hand A/B token win flag mismatch (A=0x%04x B=0x%04x)\n",
                    static_cast<unsigned>(win_a),
                    static_cast<unsigned>(win_b)
                );
                return false;
            }
            if (std::memcmp(
                    syn_res.events_u32.ptr,
                    syn_res.events_u32.ptr + static_cast<std::size_t>(syn_res.max_events),
                    static_cast<std::size_t>(syn_res.max_events) * sizeof(u32)
                ) != 0) {
                std::fprintf(stderr, "FAIL[22c-syn]: Hand A vs Hand B events_u32 differ\n");
                return false;
            }
            // Verify exact pre-t_R, declaration-tile, vs strictly post-t_R furiten penalty:
            //   k=0 Hand A (waits 6p/9p): clean -> 0.0F
            //   k=1 Hand B (waits ONLY on 5m == to_tile_type(d_tile37)): 0.0F (zero double-count!)
            //   k=2 Pre-t_R furiten ONLY (waits 1m in own_disc_mask_at_tR): 0.0F (zero double-count!)
            //   k=3 Post-t_R furiten (waits 5s discarded strictly after t_R): -2.5F
            if (!approx(syn_res.post_tR_furiten_pen.ptr[0], 0.0F) ||
                !approx(syn_res.post_tR_furiten_pen.ptr[1], 0.0F) ||
                !approx(syn_res.post_tR_furiten_pen.ptr[2], 0.0F) ||
                !approx(syn_res.post_tR_furiten_pen.ptr[3], belief_detail::kFuritenRiichiPenalty)) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: post_tR_furiten_pen mismatch [%.2f, %.2f, %.2f, %.2f]\n",
                    syn_res.post_tR_furiten_pen.ptr[0],
                    syn_res.post_tR_furiten_pen.ptr[1],
                    syn_res.post_tR_furiten_pen.ptr[2],
                    syn_res.post_tR_furiten_pen.ptr[3]
                );
                return false;
            }

            // Red-5 declaration tile (d_tile37 == 34, aka-5m) waiting ONLY on black 5m (face 4):
            // decl_bit == 1ULL << to_tile_type(34) excludes face 4 -> post_tR_furiten_pen == 0.0F.
            {
                auto snaps_r5 = snaps4;
                snaps_r5[1].d_tile37 = 34U;
                const u8 wv1[1] = {1U};
                const auto r5_res = encode_safebayes_riichi_batch(
                    sp_v6,
                    &cur,
                    1,
                    reinterpret_cast<const u8*>(snaps_r5.data()),
                    w_syn.data() + 1U * 148U,
                    wv1,
                    1,
                    0x22C655ULL
                );
                if (r5_res.n_items != 1 || r5_res.target_c_idx.ptr[0] < 0 ||
                    !approx(r5_res.post_tR_furiten_pen.ptr[0], 0.0F)) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-syn]: red-5 decl_bit exclusion failed (ci=%d pen=%.2f)\n",
                        r5_res.n_items > 0 ? r5_res.target_c_idx.ptr[0] : -99,
                        r5_res.post_tR_furiten_pen.ptr[0]
                    );
                    return false;
                }
            }

            // Tsumogiri pre-t_R furiten check: tok[row 34, col 53] (furiten_by_discard) == 1.0F
            // while post_tR_furiten_pen == 0.0F.
            {
                auto snaps_tg = snaps4;
                snaps_tg[1].state = pre_tR;
                scrub_riichi_snap_state(snaps_tg[1].state, 1, 4, true);
                snaps_tg[1].valid = 1U;
                snaps_tg[1].d_tile37 = 4U;
                snaps_tg[1].is_tsumogiri = 1U;
                const u8 wv1[1] = {1U};
                const auto tg_res = encode_safebayes_riichi_batch(
                    sp_v6,
                    &cur,
                    1,
                    reinterpret_cast<const u8*>(snaps_tg.data()),
                    w_syn.data() + 2U * 148U,
                    wv1,
                    1,
                    0x22C666ULL
                );
                const u16 fur_bit = tg_res.tok_pad128_u16.ptr[34U * 128U + 53U];
                if (tg_res.n_items != 1 || tg_res.target_c_idx.ptr[0] < 0 || fur_bit != 0x3F80U ||
                    !approx(tg_res.post_tR_furiten_pen.ptr[0], 0.0F)) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-syn]: tsumogiri pre-t_R furiten check failed (ci=%d fur=0x%04x "
                        "pen=%.2f)\n",
                        tg_res.n_items > 0 ? tg_res.target_c_idx.ptr[0] : -99,
                        static_cast<unsigned>(fur_bit),
                        tg_res.post_tR_furiten_pen.ptr[0]
                    );
                    return false;
                }
            }

            // Red-5 duplicate rejection: d_t37 == 34 while h13[34] == 1 -> target_c_idx == -1.
            snaps4[1].d_tile37 = 34U;
            std::vector<u8> w_dup(148U, 0U);
            const int h_dup[13] = {1, 2, 3, 12, 13, 14, 24, 25, 26, 28, 28, 28, 34};
            for (int t : h_dup) {
                ++w_dup[static_cast<std::size_t>(t)];
            }
            const u8 wv1[1] = {1U};
            const auto dup_res = encode_safebayes_riichi_batch(
                sp_v6,
                &cur,
                1,
                reinterpret_cast<const u8*>(snaps4.data()),
                w_dup.data(),
                wv1,
                1,
                0x22C777ULL
            );
            if (dup_res.n_items != 1 || dup_res.target_c_idx.ptr[0] != -1) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: red-5 duplicate not rejected (n=%d ci=%d)\n",
                    dup_res.n_items,
                    dup_res.n_items > 0 ? dup_res.target_c_idx.ptr[0] : -99
                );
                return false;
            }
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
