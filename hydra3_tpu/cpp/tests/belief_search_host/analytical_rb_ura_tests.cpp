#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_analytical_rb_ura(const std::string& tables_dir, const H3Grp2Mlp& vgrp) {
    // Part B: Exact Analytical RB-Ura vs exhaustive brute-force enumeration over EVERY unseen tile
    // in s.round.deck on Riichi Tsumo, Riichi Ron (direct & pending-Ron Pass), tobi-crossing,
    // kiriage mangan, and multi-kan (n_ind == 2) fallback.
    auto verify_rb_ura_case = [&](BeliefSearchPool& sp_case,
                                  const State& root,
                                  const u8 world_4x37[148],
                                  int act,
                                  const char* tag) -> bool {
        const Tables& tb = sp_case.tables();
        const RuleConfig rules = sp_case.rules();
        const int hero = root.current_player & 3;
        const int winner = hero;
        const bool is_tsumo = (act == kActionTsumo);
        EngineConfig ecfg_ref{};
        ecfg_ref.rules = rules;
        ecfg_ref.fused_riichi = ecfg_ref.crn_round_wall_key = ecfg_ref.per_seat_draw_queues = true;
        ecfg_ref.auto_round_end = true;

        // Build brute-force expectation over EVERY unseen deck slot using canonical MahCu steps.
        const u64 ref_wave_seed = 0x21B00001ULL;
        const u64 ref_salt = 0ULL;
        const u64 ref_wseed = splitmix64(ref_wave_seed ^ splitmix64(ref_salt ^ 0x574F524C44ULL));
        const u64 ref_cseed = splitmix64(ref_wave_seed ^ splitmix64(ref_salt ^ 0xC0271E5EEDULL));
        State s_inj = root;
        if (!inject_world_into_state_cpu(tb, rules, s_inj, hero, world_4x37, ref_wseed, true)) {
            std::fprintf(stderr, "FAIL[21b-%s]: inject_world_into_state_cpu failed\n", tag);
            return false;
        }
        int tot_kan = 0;
        for (int p = 0; p < kPlayers; ++p) {
            tot_kan += static_cast<int>(s_inj.players.n_kan[p]);
        }
        double bf_u_sum = 0.0;
        double bf_r4_sum[4] = {};
        double raw_min_u = 1.0e30;
        double raw_max_u = -1.0e30;
        int n_unseen = 0;
        const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(root.round.round_limit),
            kTargetScore * 100
        );
        for (int ix = 0; ix <= kFirstDrawIndex; ++ix) {
            const bool drn =
                ix >= kDeadWallTiles && static_cast<u8>(s_inj.round.deck[ix]) == kDrawnDeckSentinel;
            if (drn ||
                !deck_slot_is_unseen(
                    ix,
                    kFirstDrawIndex,
                    static_cast<int>(s_inj.round.n_kan_doras),
                    tot_kan,
                    rules.enable_kan_dora
                )) {
                continue;
            }
            const i8 u_tile = s_inj.round.deck[ix];
            State s_bf = s_inj;
            s_bf.round.ura_dora_indicators[0] = u_tile;
            s_bf.round.deck[kFirstDoraIndicatorIndex - 1] = u_tile;
            i8 ind[kMaxDoraIndicators];
            i8 ura[kMaxDoraIndicators];
            i8 drows[2][kTileTypes] = {};
            dora_indicators_for_state(s_bf, ind, ura);
            dora_rows(rules, ind, ura, drows);
            i8 dora[kTileTypes];
            select_dora(drows, s_bf.players.riichi[winner], dora);
            i8 h37[kTileTypesWithRed];
            std::memcpy(h37, s_bf.players.hand_with_red[winner], kTileTypesWithRed);
            const int win_t = is_tsumo ? static_cast<int>(s_bf.round.last_draw)
                                       : static_cast<int>(s_bf.round.target);
            if (is_tsumo && win_t >= 0 && win_t < kTileTypesWithRed && h37[win_t] > 0) {
                --h37[win_t];
            }
            const YakuValue yv =
                belief_detail::eval_seat_yaku(tb, rules, s_bf, winner, h37, win_t, !is_tsumo, dora);
            s_bf.players.has_yaku[winner][kWinCurrentTile] = yv.has_yaku;
            s_bf.players.fan[winner][kWinCurrentTile] = yv.fan;
            s_bf.players.fu[winner][kWinCurrentTile] = yv.fu;
            u32 deal = 1U;
            step_with_seed(tb, s_bf, act, ref_cseed, deal, ecfg_ref);
            const GrpEvalResult ev = vgrp.eval_state(s_bf, kDefaultPayoffPl120, lane_cr);
            bf_u_sum += static_cast<double>(ev.util[hero]);
            for (int r = 0; r < 4; ++r) {
                bf_r4_sum[r] += static_cast<double>(ev.probs[hero][r]);
            }
            raw_min_u = std::min(raw_min_u, static_cast<double>(ev.util[hero]));
            raw_max_u = std::max(raw_max_u, static_cast<double>(ev.util[hero]));
            ++n_unseen;
        }
        if (n_unseen <= 0 || (raw_max_u - raw_min_u) < 1.0e-3) {
            std::fprintf(
                stderr,
                "FAIL[21b-%s]: degenerate test case n_unseen=%d raw_spread=%.6f\n",
                tag,
                n_unseen,
                raw_max_u - raw_min_u
            );
            return false;
        }
        const float bf_u = static_cast<float>(bf_u_sum / static_cast<double>(n_unseen));
        float bf_r4[4];
        for (int r = 0; r < 4; ++r) {
            bf_r4[r] = static_cast<float>(bf_r4_sum[r] / static_cast<double>(n_unseen));
        }

        // Verify BeliefSearchPool matches brute-force to <= 1e-5 across 16 distinct wave seeds
        // (covering different sampled ura-dora hits including tobi & non-tobi draws!).
        const u8 v1[1] = {1U};
        const i32 cand_a[1] = {act};
        float min_rb_u = 1.0e30F;
        float max_rb_u = -1.0e30F;
        for (int sidx = 0; sidx < 16; ++sidx) {
            Stage2WaveInput in{};
            in.root_states = &root;
            in.G = 1;
            in.m = 1;
            in.K = 1;
            in.worlds_g_k_4x37 = world_4x37;
            in.cand_actions_g_m = cand_a;
            in.world_valid_g_k = v1;
            in.wave_seed = 0x21B10000ULL + static_cast<u64>(sidx) * 0x9E3779B9ULL;
            const int n_act = sp_case.load_stage2_wave(0, in, 1);
            const auto& bk = sp_case.slot_bank(0);
            if (n_act != 0 || bk.latched.ptr[0] != 1U) {
                std::fprintf(stderr, "FAIL[21b-%s]: did not latch on seed %d\n", tag, sidx);
                return false;
            }
            const float got_u = bk.leaf_util.ptr[0];
            min_rb_u = std::min(min_rb_u, got_u);
            max_rb_u = std::max(max_rb_u, got_u);
            if (std::fabs(got_u - bf_u) > 1.0e-5F) {
                std::fprintf(
                    stderr,
                    "FAIL[21b-%s]: seed=%d util mismatch got=%.7f bf=%.7f diff=%.3e\n",
                    tag,
                    sidx,
                    got_u,
                    bf_u,
                    std::fabs(got_u - bf_u)
                );
                return false;
            }
            for (int r = 0; r < 4; ++r) {
                const float got_r = bk.leaf_rank4.ptr[r];
                if (std::fabs(got_r - bf_r4[r]) > 1.0e-5F) {
                    std::fprintf(
                        stderr,
                        "FAIL[21b-%s]: seed=%d rank4[%d] mismatch got=%.7f bf=%.7f\n",
                        tag,
                        sidx,
                        r,
                        got_r,
                        bf_r4[r]
                    );
                    return false;
                }
            }
        }
        if ((max_rb_u - min_rb_u) > 1.0e-6F) {
            std::fprintf(
                stderr,
                "FAIL[21b-%s]: RB-Ura varied across sampled ura seeds (spread=%.3e)\n",
                tag,
                max_rb_u - min_rb_u
            );
            return false;
        }
        return true;
    };

    BeliefSearchPool sp(tables_dir, 32, 4);

    sp.set_vgrp(vgrp);

    const Tables& tables = sp.tables();

    const RuleConfig rules = sp.rules();

    // Helper: build a conserved Riichi Tsumo state whose hand has tile counts 1, 2, 3, and 4
    // (2m3m4m 7p7p7p 4s5s6s 5s5s5s_red 8p8p -> ura indicator hits cover d in {0, 1, 2, 3, 4}!).
    auto make_riichi_tsumo_root = [&](int round_num,
                                      int dealer,
                                      const i32 sc100[4],
                                      int honba,
                                      int kyotaku,
                                      bool ippatsu,
                                      bool dbl_riichi,
                                      u64 seed) -> State {
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = rules;
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(tables, rules, seed, 1U, wslot);
        State st{};
        reset_with_dealer(tables, st, 0, wslot.round, ecfg_lin);
        st.current_player = 0;
        st.round.dealer = static_cast<i8>(dealer);
        for (int p = 0; p < kPlayers; ++p) {
            st.round.seat_wind[p] = static_cast<i8>((p - dealer + kPlayers) % kPlayers);
            st.round.score[p] = sc100[p];
        }
        st.round.round = static_cast<i8>(round_num);
        st.round.round_limit = 7;
        st.round.honba = honba;
        st.round.kyotaku = static_cast<i8>(kyotaku);
        const int disc4[4] = {0, 8, 9, 17};
        for (int p = 0; p < kPlayers; ++p) {
            st.players.river[p][0] = river_pack_discard(disc4[p], false, false);
            st.players.discard_counts[p] = 1;
        }
        st.round.next_deck_ix = kFirstDrawIndex - 5;
        st.round.dora_indicators[0] = 27;  // East
        st.round.deck[kFirstDoraIndicatorIndex] = 27;
        i8 h37[kTileTypesWithRed] = {};
        const int tiles14[14] = {1, 2, 3, 15, 15, 15, 21, 22, 22, 22, 36, 23, 16, 16};
        for (int t : tiles14) {
            ++h37[t];
        }
        set_player_hand(st.players, 0, h37);
        st.round.last_draw = 16;
        st.players.riichi[0] = true;
        st.players.ippatsu[0] = ippatsu;
        st.players.double_riichi[0] = dbl_riichi;
        st.players.is_hand_concealed[0] = true;
        clear_mask(st.legal_action_mask);
        clear_mask(st.players.legal_action_mask[0]);
        st.legal_action_mask[kActionTsumo] = 1U;
        st.players.legal_action_mask[0][kActionTsumo] = 1U;
        return st;
    };

    // Helper: build a conserved Riichi Ron state (Hero = seat 1, Seat 0 discards 8p = face 16).
    auto make_riichi_ron_root = [&](int round_num,
                                    int dealer,
                                    const i32 sc100[4],
                                    int honba,
                                    int kyotaku,
                                    bool ippatsu,
                                    u64 seed) -> State {
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = rules;
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(tables, rules, seed, 1U, wslot);
        State st{};
        reset_with_dealer(tables, st, 0, wslot.round, ecfg_lin);
        st.current_player = 1;
        st.round.dealer = static_cast<i8>(dealer);
        for (int p = 0; p < kPlayers; ++p) {
            st.round.seat_wind[p] = static_cast<i8>((p - dealer + kPlayers) % kPlayers);
            st.round.score[p] = sc100[p];
        }
        st.round.round = static_cast<i8>(round_num);
        st.round.round_limit = 7;
        st.round.honba = honba;
        st.round.kyotaku = static_cast<i8>(kyotaku);
        // 5 discards total (Seat 0 has 2nd discard = 8p target), 5 live draws (next_deck_ix=78).
        st.players.river[0][0] = river_pack_discard(0, false, false);
        st.players.river[0][1] = river_pack_discard(16, false, false);
        st.players.discard_counts[0] = 2;
        st.players.river[1][0] = river_pack_discard(8, false, false);
        st.players.discard_counts[1] = 1;
        st.players.river[2][0] = river_pack_discard(9, false, false);
        st.players.discard_counts[2] = 1;
        st.players.river[3][0] = river_pack_discard(17, false, false);
        st.players.discard_counts[3] = 1;
        st.round.next_deck_ix = kFirstDrawIndex - 5;
        st.round.last_player = 0;
        st.round.target = 16;
        st.round.dora_indicators[0] = 27;
        st.round.deck[kFirstDoraIndicatorIndex] = 27;
        // 13-tile concealed hand waiting on 8p (16): 234m 777p 456s 555s_red + 8p (d in 0..4!).
        i8 h37[kTileTypesWithRed] = {};
        const int tiles13[13] = {1, 2, 3, 15, 15, 15, 21, 22, 22, 22, 36, 23, 16};
        for (int t : tiles13) {
            ++h37[t];
        }
        set_player_hand(st.players, 1, h37);
        st.players.riichi[1] = true;
        st.players.ippatsu[1] = ippatsu;
        st.players.is_hand_concealed[1] = true;
        clear_mask(st.legal_action_mask);
        clear_mask(st.players.legal_action_mask[1]);
        st.legal_action_mask[kActionRon] = 1U;
        st.legal_action_mask[kActionPass] = 1U;
        st.players.legal_action_mask[1][kActionRon] = 1U;
        st.players.legal_action_mask[1][kActionPass] = 1U;
        return st;
    };

    // Case 1: Riichi Tsumo (non-dealer, East-2, red 5s, honba=2, kyotaku=1, non-tobi).
    {
        const i32 sc[4] = {240, 260, 250, 240};
        const State root = make_riichi_tsumo_root(1, 1, sc, 2, 1, false, false, 0x21B01ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            1,
            0x21B02ULL,
            1.35F,
            0,
            rules
        );
        if (!verify_rb_ura_case(sp, root, sw.worlds_4x37.data(), kActionTsumo, "tsumo-nontobi")) {
            return false;
        }
    }

    // Case 2: Riichi Tsumo (dealer renchan, South-2, ippatsu + double-riichi, tobi-crossing!).
    // Base is Riichi+DoubleRiichi+Ippatsu+Tsumo+Tanyao+Red5 = 6 han (Haneman 6000-all); d>=2 hits
    // Baiman (8000-all) which busts seat 3 at 6500 pts (< 0 tobi) while d=0,1 stays >= 0!
    {
        const i32 sc[4] = {320, 315, 300, 65};
        const State root = make_riichi_tsumo_root(5, 0, sc, 0, 0, true, true, 0x21B03ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            1,
            0x21B04ULL,
            1.35F,
            0,
            rules
        );
        if (!verify_rb_ura_case(sp, root, sw.worlds_4x37.data(), kActionTsumo, "tsumo-tobi")) {
            return false;
        }
    }

    // Case 3: Riichi Ron (non-dealer, East-3, honba=1, kyotaku=2, tobi-crossing loser at 9,000!).
    // Base is Riichi+Tanyao+Red5 = 3 han 40 fu (7,700 + 300 = 8,000 -> no tobi), d=1,2 = Mangan
    // (8,300 -> no tobi), d=3,4 = Haneman (12,300 -> tobi!).
    {
        const i32 sc[4] = {90, 260, 320, 310};
        const State root = make_riichi_ron_root(2, 0, sc, 1, 2, false, 0x21B05ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            1,
            0x21B06ULL,
            1.35F,
            0,
            rules
        );
        if (!verify_rb_ura_case(sp, root, sw.worlds_4x37.data(), kActionRon, "ron-tobi")) {
            return false;
        }
    }

    // Case 4: Riichi Ron with Kiriage Mangan enabled (dealer renchan, South-3 round==6, 30 fu).
    // Concealed Pinfu Tanyao Riichi Ron on 7p (15): 234m 567m 56p 567s 88p -> 3 han 30 fu at d=0
    // (5,800 dealer), 4 han 30 fu Kiriage Mangan (12,000 dealer vs 11,600 without kiriage) at d=1!
    {
        RuleConfig r_kir = RuleConfig::tenhou_houou();
        r_kir.enable_kiriage_mangan = true;
        BeliefSearchPool sp_kir(tables_dir, 16, 4, r_kir);
        sp_kir.set_vgrp(vgrp);
        const i32 sc[4] = {240, 240, 260, 260};
        State root = make_riichi_ron_root(6, 1, sc, 0, 0, false, 0x21B07ULL);
        root.players.river[0][1] = river_pack_discard(15, false, false);
        root.round.target = 15;
        i8 h37_kir[kTileTypesWithRed] = {};
        const int kir13[13] = {1, 2, 3, 4, 5, 6, 13, 14, 22, 23, 24, 16, 16};
        for (int t : kir13) {
            ++h37_kir[t];
        }
        set_player_hand(root.players, 1, h37_kir);
        const auto sw = sample_conserved_worlds_b1_b2(
            sp_kir.tables(),
            root,
            nullptr,
            nullptr,
            1,
            0x21B08ULL,
            1.35F,
            0,
            r_kir
        );
        if (!verify_rb_ura_case(sp_kir, root, sw.worlds_4x37.data(), kActionRon, "ron-kiriage")) {
            return false;
        }
    }

    // Case 5: 2-ply Pending-Ron settled by kActionPass (Hero Riichi calls Ron on ply 0, Opp2 also
    // has legal Ron so ply 0 stays active, then Opp2 calls kActionPass on ply 1 -> settle_ron
    // latches single Riichi winner Hero and matches brute-force enumeration to <= 1e-5!).
    {
        const i32 sc[4] = {240, 250, 260, 250};
        const State root = make_riichi_ron_root(1, 0, sc, 1, 1, true, 0x21B09ULL);
        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(root, rules, nullptr, nullptr, meta);
        u8 w_dbl[4][37] = {};
        int rem[37];
        std::memcpy(rem, meta.unseen_37, sizeof(rem));
        // Seat 2 (rel=1 from Hero=1): 567m 234p 789s Haku x3 + 8p (waits on 8p with Yakuhai Haku).
        const int opp2_13[13] = {4, 5, 6, 10, 11, 12, 24, 25, 26, 31, 31, 31, 16};
        for (int t : opp2_13) {
            ++w_dbl[0][t];
            --rem[t];
        }
        int need[3] = {meta.zone_sz[1], meta.zone_sz[2], meta.zone_sz[3]};
        for (int z = 1; z <= 3; ++z) {
            for (int t = 0; t < kTileTypesWithRed && need[z - 1] > 0; ++t) {
                while (rem[t] > 0 && need[z - 1] > 0) {
                    ++w_dbl[z][t];
                    --rem[t];
                    --need[z - 1];
                }
            }
        }
        u8 w_flat[148];
        std::memcpy(w_flat, w_dbl, 148U);

        // Brute-force 2-ply (kActionRon -> kActionPass) over every unseen deck tile.
        const u64 wseed_ref = splitmix64(0x21B50001ULL ^ splitmix64(0x574F524C44ULL));
        const u64 cseed_ref = splitmix64(0x21B50001ULL ^ splitmix64(0xC0271E5EEDULL));
        State s_inj = root;
        if (!inject_world_into_state_cpu(tables, rules, s_inj, 1, w_flat, wseed_ref, true)) {
            std::fprintf(stderr, "FAIL[21b-pend]: inject_world_into_state_cpu failed\n");
            return false;
        }
        EngineConfig ecfg_ref{};
        ecfg_ref.rules = rules;
        ecfg_ref.fused_riichi = ecfg_ref.crn_round_wall_key = ecfg_ref.per_seat_draw_queues = true;
        ecfg_ref.auto_round_end = true;
        const AgariCertRuleParams lane_cr =
            agari_cert_rules_from_rule_config(rules, 7, kTargetScore * 100);
        double bf_u_sum = 0.0;
        double bf_r4_sum[4] = {};
        int n_unseen = 0;
        for (int ix = 0; ix <= kFirstDrawIndex; ++ix) {
            const bool drn =
                ix >= kDeadWallTiles && static_cast<u8>(s_inj.round.deck[ix]) == kDrawnDeckSentinel;
            if (drn || !deck_slot_is_unseen(ix, kFirstDrawIndex, 0, 0, rules.enable_kan_dora)) {
                continue;
            }
            const i8 u_tile = s_inj.round.deck[ix];
            State s_bf = s_inj;
            s_bf.round.ura_dora_indicators[0] = u_tile;
            s_bf.round.deck[kFirstDoraIndicatorIndex - 1] = u_tile;
            i8 ind[kMaxDoraIndicators];
            i8 ura[kMaxDoraIndicators];
            i8 drows[2][kTileTypes] = {};
            dora_indicators_for_state(s_bf, ind, ura);
            dora_rows(rules, ind, ura, drows);
            i8 dora[kTileTypes];
            select_dora(drows, true, dora);
            const YakuValue yv = belief_detail::eval_seat_yaku(
                tables,
                rules,
                s_bf,
                1,
                s_bf.players.hand_with_red[1],
                16,
                true,
                dora
            );
            s_bf.players.has_yaku[1][kWinCurrentTile] = yv.has_yaku;
            s_bf.players.fan[1][kWinCurrentTile] = yv.fan;
            s_bf.players.fu[1][kWinCurrentTile] = yv.fu;
            u32 deal = 1U;
            step_with_seed(tables, s_bf, kActionRon, cseed_ref, deal, ecfg_ref);
            step_with_seed(tables, s_bf, kActionPass, cseed_ref, deal, ecfg_ref);
            const GrpEvalResult ev = vgrp.eval_state(s_bf, kDefaultPayoffPl120, lane_cr);
            bf_u_sum += static_cast<double>(ev.util[1]);
            for (int r = 0; r < 4; ++r) {
                bf_r4_sum[r] += static_cast<double>(ev.probs[1][r]);
            }
            ++n_unseen;
        }
        const float bf_u = static_cast<float>(bf_u_sum / static_cast<double>(n_unseen));

        const u8 v1[1] = {1U};
        const i32 cand_ron[1] = {kActionRon};
        const i32 pass_act[1] = {kActionPass};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = 1;
        in.worlds_g_k_4x37 = w_flat;
        in.cand_actions_g_m = cand_ron;
        in.world_valid_g_k = v1;
        in.wave_seed = 0x21B50001ULL;
        const int n0 = sp.load_stage2_wave(0, in, 1);
        const auto& bk = sp.slot_bank(0);
        if (n0 != 1 || bk.states[0].current_player != 2 || !bk.states[0].pending_winners[1]) {
            std::fprintf(stderr, "FAIL[21b-pend]: ply-0 Ron did not open double-ron pass window\n");
            return false;
        }
        const int n1 = sp.step_wave(0, pass_act, false);
        if (n1 != 0 || bk.latched.ptr[0] != 1U || std::fabs(bk.leaf_util.ptr[0] - bf_u) > 1.0e-5F) {
            std::fprintf(
                stderr,
                "FAIL[21b-pend]: pending-Ron Pass RB-Ura mismatch got=%.7f bf=%.7f\n",
                bk.leaf_util.ptr[0],
                bf_u
            );
            return false;
        }
        for (int r = 0; r < 4; ++r) {
            const float bf_r = static_cast<float>(bf_r4_sum[r] / static_cast<double>(n_unseen));
            if (std::fabs(bk.leaf_rank4.ptr[r] - bf_r) > 1.0e-5F) {
                std::fprintf(stderr, "FAIL[21b-pend]: pending-Ron Pass rank4[%d] mismatch\n", r);
                return false;
            }
        }
    }

    // Case 6: Multi-kan fallback (n_kan_doras == 1 => 2 ura indicators) cleanly falls back to
    // exact sampled vgrp.eval_state without crashing or mis-scoring.
    {
        const i32 sc[4] = {250, 250, 250, 250};
        State root = make_riichi_tsumo_root(1, 0, sc, 0, 0, false, false, 0x21B0AULL);
        root.round.n_kan_doras = 1;
        root.round.dora_indicators[1] = 28;  // South
        root.round.deck[kFirstDoraIndicatorIndex - 2] = 28;
        root.players.n_kan[3] = 1;
        root.players.melds[3][0] = meld_make(29 + kTileTypesWithRed, 29, 0);
        root.players.meld_counts[3] = 1;
        root.round.last_deck_ix = kDeadWallTiles + 1;
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            1,
            0x21B0BULL,
            1.35F,
            0,
            rules
        );
        const u8 v1[1] = {1U};
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = 1;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_tsumo;
        in.world_valid_g_k = v1;
        in.wave_seed = 0x21B60001ULL;
        const int n_act = sp.load_stage2_wave(0, in, 1);
        const auto& bk = sp.slot_bank(0);
        const AgariCertRuleParams lane_cr =
            agari_cert_rules_from_rule_config(rules, 7, kTargetScore * 100);
        const GrpEvalResult ref = vgrp.eval_state(bk.states[0], kDefaultPayoffPl120, lane_cr);
        if (n_act != 0 || bk.latched.ptr[0] != 1U ||
            std::fabs(bk.leaf_util.ptr[0] - ref.util[0]) > 1.0e-6F) {
            std::fprintf(stderr, "FAIL[21b-multikan]: multi-kan fallback mismatch\n");
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
