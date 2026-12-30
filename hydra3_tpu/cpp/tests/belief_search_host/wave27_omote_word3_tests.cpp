#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_wave27_omote_word3_and_true_ron_settlement(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);
    const RuleConfig& rules = sp.rules();
    const Tables& tb = sp.tables();

    // Part 29a: Exact omote word[3] packing across Tier 1 (240bp), Tier 2 (1280bp),
    // Tier 3 Mangan (2000bp), Yakuman (8000bp, has_yakuman=1), multi-wait max!=mean tier,
    // word[0..2] bit invariance, and ZERO ura-dora dependence.
    State st_base{};
    reset_state(st_base);
    std::fill_n(st_base.round.deck, kPhysicalTiles, static_cast<i8>(-1));
    st_base.current_player = 0;
    st_base.round.round = 0;
    st_base.round.dealer = 0;
    st_base.round.honba = 0;
    for (int p = 0; p < 4; ++p) {
        st_base.round.seat_wind[p] = static_cast<i8>(p);
    }
    st_base.round.dora_indicators[0] = 15;  // 7p -> dora = 8p (face 16)

    // Opp 0 (seat 1, South): closed, Riichi -> 3-han 40-fu = 1280bp (tier 2) on wait 2s (19).
    // Hand: 123m (0,1,2) + 789m (6,7,8) + 13s (18,20) + 555s (22,22,22) + 88p (16,16).
    st_base.players.riichi[1] = true;
    st_base.players.is_hand_concealed[1] = true;
    // Opp 1 (seat 2, West): open Pon 6s (23), non-Riichi -> 1-han 30-fu = 240bp (tier 1) on 4p (12).
    // Hand: 23p (10,11) + 456m (3,4,5) + 345s (20,21,22) + 77p (15,15).
    st_base.players.melds[2][0] = meld_make(kActionPon, 23, 1);
    st_base.players.meld_counts[2] = 1;
    st_base.players.is_hand_concealed[2] = false;
    // Opp 2 (seat 3, North): closed, non-Riichi -> Mangan 2000bp (tier 3) on 3m (2).
    // Report #2 sec.4 exact 24m 888p hand: 24m (1,3) + 888p (16x3) + 234s (19,20,21) + 567s (22,23,24) + 44p (12,12).
    st_base.players.riichi[3] = false;
    st_base.players.is_hand_concealed[3] = true;

    std::vector<u8> w_tier(2U * 148U, 0U);
    auto add_tiles = [&](int k, int z, std::initializer_list<int> ts) {
        u8* dst =
            w_tier.data() + static_cast<std::size_t>(k) * 148U + static_cast<std::size_t>(z) * 37U;
        for (int t : ts) {
            ++dst[t];
        }
    };
    // World 0: Opp0=1280bp (T2), Opp1=240bp (T1), Opp2=2000bp (T3 Mangan).
    add_tiles(0, 0, {0, 1, 2, 6, 7, 8, 18, 20, 22, 22, 22, 16, 16});
    add_tiles(0, 1, {10, 11, 3, 4, 5, 20, 21, 22, 15, 15});
    add_tiles(0, 2, {1, 3, 16, 16, 16, 19, 20, 21, 22, 23, 24, 12, 12});
    add_tiles(0, 3, {19, 12, 2});

    // World 1: Opp0=Yakuman Daisangen 8000bp (tanki 5s=22), Opp1=non-tenpai,
    // Opp2=Report #2 sec.4 low hand 24m 222p (1-han 40-fu = 320bp, T1).
    add_tiles(1, 0, {31, 31, 31, 32, 32, 32, 33, 33, 33, 1, 2, 3, 22});
    add_tiles(1, 1, {0, 3, 6, 9, 12, 15, 18, 21, 24, 27});
    add_tiles(1, 2, {1, 3, 10, 10, 10, 19, 20, 21, 22, 23, 24, 12, 12});
    add_tiles(1, 3, {22, 2});

    const WorldPhysicsBatchResult res_29a =
        compute_world_physics_batch(sp, &st_base, 1, w_tier.data(), 2, nullptr, rules);
    const UnpackedWorldPhys q00 = unpack_world_phys(res_29a.phys_u32.ptr + 0U);
    const UnpackedWorldPhys q01 = unpack_world_phys(res_29a.phys_u32.ptr + 4U);
    const UnpackedWorldPhys q02 = unpack_world_phys(res_29a.phys_u32.ptr + 8U);
    const UnpackedWorldPhys q10 = unpack_world_phys(res_29a.phys_u32.ptr + 12U);
    const UnpackedWorldPhys q11 = unpack_world_phys(res_29a.phys_u32.ptr + 16U);
    const UnpackedWorldPhys q12 = unpack_world_phys(res_29a.phys_u32.ptr + 20U);

    if (q00.can_win_34 != (1ULL << 19U) || q00.legal_ron_34 != (1ULL << 19U) ||
        unpack_world_phys_w3_max_tier(q00.w3) != 2U ||
        unpack_world_phys_w3_mean_tier(q00.w3) != 2U ||
        unpack_world_phys_w3_max_bp10(q00.w3) != 128U ||
        unpack_world_phys_w3_mean_bp10(q00.w3) != 128U ||
        unpack_world_phys_w3_n_lr_waits(q00.w3) != 1U || unpack_world_phys_w3_has_yakuman(q00.w3) ||
        (q00.w3 >> 29U) != 0U) {
        std::fprintf(stderr, "FAIL[29a]: Tier-2 1280bp word[3] mismatch (w3=0x%08x)\n", q00.w3);
        return false;
    }
    if (q01.legal_ron_34 != (1ULL << 12U) || unpack_world_phys_w3_max_tier(q01.w3) != 1U ||
        unpack_world_phys_w3_mean_tier(q01.w3) != 1U ||
        unpack_world_phys_w3_max_bp10(q01.w3) != 24U ||
        unpack_world_phys_w3_mean_bp10(q01.w3) != 24U ||
        unpack_world_phys_w3_n_lr_waits(q01.w3) != 1U || unpack_world_phys_w3_has_yakuman(q01.w3)) {
        std::fprintf(stderr, "FAIL[29a]: Tier-1 240bp word[3] mismatch (w3=0x%08x)\n", q01.w3);
        return false;
    }
    if (q02.legal_ron_34 != (1ULL << 2U) || unpack_world_phys_w3_max_tier(q02.w3) != 3U ||
        unpack_world_phys_w3_mean_tier(q02.w3) != 3U ||
        unpack_world_phys_w3_max_bp10(q02.w3) != 200U ||
        unpack_world_phys_w3_mean_bp10(q02.w3) != 200U ||
        unpack_world_phys_w3_n_lr_waits(q02.w3) != 1U || unpack_world_phys_w3_has_yakuman(q02.w3)) {
        std::fprintf(stderr, "FAIL[29a]: Tier-3 2000bp word[3] mismatch (w3=0x%08x)\n", q02.w3);
        return false;
    }
    if (q10.legal_ron_34 != (1ULL << 22U) || unpack_world_phys_w3_max_tier(q10.w3) != 3U ||
        unpack_world_phys_w3_mean_tier(q10.w3) != 3U ||
        unpack_world_phys_w3_max_bp10(q10.w3) != 800U ||
        unpack_world_phys_w3_mean_bp10(q10.w3) != 800U ||
        unpack_world_phys_w3_n_lr_waits(q10.w3) != 1U ||
        !unpack_world_phys_w3_has_yakuman(q10.w3)) {
        std::fprintf(stderr, "FAIL[29a]: Yakuman 8000bp word[3] mismatch (w3=0x%08x)\n", q10.w3);
        return false;
    }
    if (q11.w3 != 0U) {
        std::fprintf(stderr, "FAIL[29a]: non-tenpai word[3] must be 0 (got 0x%08x)\n", q11.w3);
        return false;
    }
    if (q12.legal_ron_34 != (1ULL << 2U) || unpack_world_phys_w3_max_tier(q12.w3) != 1U ||
        unpack_world_phys_w3_max_bp10(q12.w3) != 32U || unpack_world_phys_w3_has_yakuman(q12.w3)) {
        std::fprintf(stderr, "FAIL[29a]: 24m 222p 320bp word[3] mismatch (w3=0x%08x)\n", q12.w3);
        return false;
    }

    // Multi-wait split tier test: 23m (1,2) + 456p + 234s + 567s + 22p with dora=4m (3):
    // 1m(0) -> Pinfu 1-han 30-fu = 240bp (T1); 4m(3) -> Pinfu+Tanyao+dora 3-han 30-fu = 960bp (T2).
    // max_bp=960 (T2, bp10=96), mean_bp=600 (T1, bp10=60), n_lr=2.
    State st_multi = st_base;
    st_multi.round.dora_indicators[0] = 2;  // 3m -> dora = 4m (face 3)
    st_multi.players.riichi[1] = false;
    std::vector<u8> w_multi(148U, 0U);
    for (int t : {1, 2, 12, 13, 14, 19, 20, 21, 22, 23, 24, 10, 10}) {
        ++w_multi[static_cast<std::size_t>(t)];
    }
    const WorldPhysicsBatchResult res_multi =
        compute_world_physics_batch(sp, &st_multi, 1, w_multi.data(), 1, nullptr, rules);
    const UnpackedWorldPhys qm = unpack_world_phys(res_multi.phys_u32.ptr + 0U);
    if (qm.legal_ron_34 != ((1ULL << 0U) | (1ULL << 3U)) ||
        unpack_world_phys_w3_max_tier(qm.w3) != 2U || unpack_world_phys_w3_mean_tier(qm.w3) != 1U ||
        unpack_world_phys_w3_max_bp10(qm.w3) != 96U ||
        unpack_world_phys_w3_mean_bp10(qm.w3) != 60U ||
        unpack_world_phys_w3_n_lr_waits(qm.w3) != 2U || unpack_world_phys_w3_has_yakuman(qm.w3)) {
        std::fprintf(stderr, "FAIL[29a]: multi-wait split tier mismatch (w3=0x%08x)\n", qm.w3);
        return false;
    }

    // Zero ura-dora dependence: fill every dead-wall ura-dora slot with 4s (21 -> ura 5s,
    // which appears 3x in Riichi Opp 0's hand) vs 8s (25 -> ura 9s, 0x in hand).
    State st_ura_a = st_base;
    State st_ura_b = st_base;
    for (int d = 0; d < kDeadWallTiles; ++d) {
        st_ura_a.round.deck[d] = 25;
        st_ura_b.round.deck[d] = 21;
    }
    const State roots_ura[2] = {st_ura_a, st_ura_b};
    std::vector<u8> w_ura(2U * 148U, 0U);
    std::memcpy(w_ura.data(), w_tier.data(), 148U);
    std::memcpy(w_ura.data() + 148U, w_tier.data(), 148U);
    w_ura[148U + 111U + 21U] = 4U;  // also perturb wall bag with 4s
    const WorldPhysicsBatchResult res_ura =
        compute_world_physics_batch(sp, roots_ura, 2, w_ura.data(), 1, nullptr, rules);
    if (std::memcmp(res_ura.phys_u32.ptr, res_ura.phys_u32.ptr + 12U, 12U * sizeof(u32)) != 0) {
        std::fprintf(
            stderr,
            "FAIL[29a]: word[3] leaked ura-dora (a=0x%08x vs b=0x%08x)\n",
            res_ura.phys_u32.ptr[3],
            res_ura.phys_u32.ptr[15]
        );
        return false;
    }

    // Part 29b: compute_true_ron_settlement_batch exactness (empty, Report #2 sec.4
    // 24m 888p=8000/T3 vs 24m 222p=1300/T1, dealer+honba, furiten, terminated, parallel pool).
    const TrueRonSettlementBatchResult empty_s =
        compute_true_ron_settlement_batch(sp, nullptr, 0, rules);
    if (empty_s.G != 0 || empty_s.ron_tier_u8.count != 0U || empty_s.ron_pts_f32.count != 0U) {
        std::fprintf(stderr, "FAIL[29b]: G==0 settlement mismatch\n");
        return false;
    }

    auto make_hand_state = [&](std::initializer_list<int> opp0_tiles,
                               bool opp0_is_dlr,
                               int honba,
                               bool river_fur,
                               bool pass_fur,
                               bool term) {
        State s{};
        reset_state(s);
        s.current_player = 0;
        s.round.round = 0;
        s.round.dealer = opp0_is_dlr ? 1 : 0;
        s.round.honba = static_cast<i8>(honba);
        for (int p = 0; p < 4; ++p) {
            s.round.seat_wind[p] = static_cast<i8>((p - s.round.dealer + 4) & 3);
        }
        s.round.dora_indicators[0] = 15;  // 7p -> dora = 8p (face 16)
        i8 h37[kTileTypesWithRed] = {};
        for (int t : opp0_tiles) {
            ++h37[t];
        }
        set_player_hand(s.players, 1, h37);
        s.players.is_hand_concealed[1] = true;
        if (river_fur) {
            s.players.river[1][0] = 2U;  // 3m in river -> discard furiten!
            s.players.discard_counts[1] = 1;
        }
        if (pass_fur) {
            s.players.furiten_by_pass[1] = true;
        }
        s.terminated = term;
        return s;
    };

    const std::initializer_list<int> h_high = {1, 3, 16, 16, 16, 19, 20, 21, 22, 23, 24, 12, 12};
    const std::initializer_list<int> h_low = {1, 3, 10, 10, 10, 19, 20, 21, 22, 23, 24, 12, 12};
    const std::vector<State> syn_roots = {
        make_hand_state(h_high, false, 0, false, false, false),  // g=0: 24m 888p -> T3 / 8000
        make_hand_state(h_low, false, 0, false, false, false),  // g=1: 24m 222p -> T1 / 1300
        make_hand_state(h_high, true, 2, false, false, false),  // g=2: dealer + 2h -> T3 / 12600
        make_hand_state(h_high, false, 0, true, false, false),  // g=3: river furiten -> T0 / 0
        make_hand_state(h_high, false, 0, false, true, false),  // g=4: pass furiten -> T0 / 0
        make_hand_state(h_high, false, 0, false, false, true),  // g=5: terminated -> valid=0
    };
    const TrueRonSettlementBatchResult sres =
        compute_true_ron_settlement_batch(sp, syn_roots, rules);
    auto check_cell = [&](int g, int o, int f, u8 exp_t, float exp_pts) -> bool {
        const std::size_t idx = static_cast<std::size_t>(g) * 102U +
            static_cast<std::size_t>(o) * 34U + static_cast<std::size_t>(f);
        if (sres.ron_tier_u8.ptr[idx] != exp_t ||
            std::fabs(sres.ron_pts_f32.ptr[idx] - exp_pts) > 1.0e-4F) {
            std::fprintf(
                stderr,
                "FAIL[29b]: cell(g=%d,o=%d,f=%d) got (tier=%u, pts=%.1f) exp (%u, %.1f)\n",
                g,
                o,
                f,
                static_cast<unsigned>(sres.ron_tier_u8.ptr[idx]),
                static_cast<double>(sres.ron_pts_f32.ptr[idx]),
                static_cast<unsigned>(exp_t),
                static_cast<double>(exp_pts)
            );
            return false;
        }
        return true;
    };

    if (sres.G != 6 || sres.valid_u8.ptr[0] != 1U || sres.valid_u8.ptr[1] != 1U ||
        sres.valid_u8.ptr[2] != 1U || sres.valid_u8.ptr[3] != 1U || sres.valid_u8.ptr[4] != 1U ||
        sres.valid_u8.ptr[5] != 0U || sres.opp_is_dealer_u8.ptr[0 * 3 + 0] != 0U ||
        sres.opp_is_dealer_u8.ptr[2 * 3 + 0] != 1U) {
        std::fprintf(stderr, "FAIL[29b]: valid/dealer metadata mismatch\n");
        return false;
    }
    if (!check_cell(0, 0, 2, 3U, 8000.0F) || !check_cell(1, 0, 2, 1U, 1300.0F) ||
        !check_cell(2, 0, 2, 3U, 12600.0F) || !check_cell(3, 0, 2, 0U, 0.0F) ||
        !check_cell(4, 0, 2, 0U, 0.0F) || !check_cell(5, 0, 2, 0U, 0.0F)) {
        return false;
    }
    for (int f = 0; f < 34; ++f) {
        if (f != 2 && (!check_cell(0, 0, f, 0U, 0.0F) || !check_cell(1, 0, f, 0U, 0.0F))) {
            return false;
        }
        if (!check_cell(3, 0, f, 0U, 0.0F) || !check_cell(4, 0, f, 0U, 0.0F) ||
            !check_cell(5, 0, f, 0U, 0.0F)) {
            return false;
        }
    }

    // Parallel batch (G=12 >= 8) over real live MahCuTpuPool games: exact parity vs yaku_evaluate.
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 20261226ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> acts(32, 0);
    for (int step = 0; step < 36; ++step) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            i32 pick = (lc > 0) ? aids[(step * 3 + g) % lc] : 0;
            for (int i = 0; i < lc && i < 32; ++i) {
                if (is_fused_riichi_action(aids[i])) {
                    pick = aids[i];
                    break;
                }
            }
            acts[static_cast<std::size_t>(g)] = pick;
        }
        pool.step_and_encode(0, acts.data(), false, true, true);
    }
    constexpr int G_par = 16;
    std::vector<State> live_roots(G_par);
    for (int g = 0; g < G_par; ++g) {
        live_roots[static_cast<std::size_t>(g)] = pool.state(0, g);
    }
    const TrueRonSettlementBatchResult pres =
        compute_true_ron_settlement_batch(sp, live_roots, rules);
    int live_valid = 0;
    int live_pos = 0;
    for (int g = 0; g < G_par; ++g) {
        const State& s = live_roots[static_cast<std::size_t>(g)];
        if (s.terminated) {
            if (pres.valid_u8.ptr[g] != 0U) {
                std::fprintf(stderr, "FAIL[29b]: live terminated g=%d marked valid\n", g);
                return false;
            }
            continue;
        }
        ++live_valid;
        if (pres.valid_u8.ptr[g] != 1U) {
            std::fprintf(stderr, "FAIL[29b]: live non-terminated g=%d marked invalid\n", g);
            return false;
        }
        const int hero = static_cast<int>(s.current_player) & 3;
        const int dlr = static_cast<int>(s.round.dealer) & 3;
        const int hb_pts = std::max<int>(0, static_cast<int>(s.round.honba)) * 300;
        const bool is_houtei = s.round.is_haitei || live_wall_is_empty(s);
        i8 om_dora[kTileTypes] = {};
        const int n_dora = revealed_omote_dora_count(s.round.n_kan_doras, rules.enable_kan_dora);
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(s.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                ++om_dora[dora_of_indicator(to_tile_type(di))];
            }
        }
        for (int o = 0; o < 3; ++o) {
            const int op = (hero + 1 + o) & 3;
            const bool op_dlr = (op == dlr);
            const bool rii = s.players.riichi[op] || s.players.riichi_declared[op];
            if (pres.opp_is_dealer_u8.ptr[g * 3 + o] != (op_dlr ? 1U : 0U) ||
                pres.opp_is_riichi_u8.ptr[g * 3 + o] != (rii ? 1U : 0U)) {
                std::fprintf(stderr, "FAIL[29b]: live (g=%d,o=%d) meta mismatch\n", g, o);
                return false;
            }
            bool cw[kTileTypes] = {};
            hand_can_win_all(tb, s.players.hand_with_red[op], cw);
            for (int f = 0; f < 34; ++f) {
                const std::size_t idx = static_cast<std::size_t>(g) * 102U +
                    static_cast<std::size_t>(o) * 34U + static_cast<std::size_t>(f);
                const u8 got_t = pres.ron_tier_u8.ptr[idx];
                const float got_pts = pres.ron_pts_f32.ptr[idx];
                if (!cw[f]) {
                    if (got_t != 0U || got_pts != 0.0F) {
                        std::fprintf(
                            stderr,
                            "FAIL[29b]: live non-wait (%d,%d,%d) non-zero\n",
                            g,
                            o,
                            f
                        );
                        return false;
                    }
                } else if (got_t > 0U) {
                    ++live_pos;
                    const YakuValue yv = yaku_evaluate(
                        tb,
                        s.players.hand_with_red[op],
                        s.players.melds[op],
                        s.players.meld_counts[op],
                        f,
                        rii,
                        true,
                        s.round.round / kPlayers,
                        s.round.seat_wind[op],
                        om_dora,
                        rules.use_red_fives,
                        nullptr,
                        rules.enable_single_double_yakuman
                    );
                    const bool yak = (yv.has_yaku && yv.fu == 0);
                    const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
                    const i32 bonus = ((s.players.ippatsu[op] && rii) ? 1 : 0) +
                        ((s.players.double_riichi[op] && rii) ? 1 : 0) + (is_houtei ? 1 : 0);
                    const i32 bp =
                        yaku_score(yv.fan + (yak ? 0 : bonus), fu, rules.enable_kiriage_mangan);
                    const float exp_pts = static_cast<float>(win_score(bp, op_dlr) * 100 + hb_pts);
                    if (got_t != ron_bp_to_tier(bp) || std::fabs(got_pts - exp_pts) > 1.0e-4F) {
                        std::fprintf(
                            stderr,
                            "FAIL[29b]: live (%d,%d,%d) yaku_evaluate parity mismatch\n",
                            g,
                            o,
                            f
                        );
                        return false;
                    }
                }
            }
        }
    }

    std::printf(
        "[TEST 29] Wave-27 omote word[3] packing (240/1280/2000/8000bp + multi-wait T2/T1 + "
        "0-ura invariance) & compute_true_ron_settlement_batch (24m 888p=8000/T3 vs 24m "
        "222p=1300/T1 + dealer+honba + furiten + %d live roots / %d pos waits) OK\n",
        live_valid,
        live_pos
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
