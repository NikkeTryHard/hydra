#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_search_slot_leaf_util4_invariants(const std::string& tables_dir) {
    constexpr int kCap = 128;
    constexpr int kG = 4;
    constexpr int kM = 2;
    constexpr int kK = 4;
    constexpr int kTotal = kG * kM * kK;
    constexpr int kEffBucket = 64;

    std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
    for (std::size_t i = 0U; i < flat.size(); ++i) {
        const u64 h = splitmix64(0x136C4C454146ULL + static_cast<u64>(i));
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
        flat[i] = u * 0.18F;
    }
    H3Grp2Mlp vgrp;
    vgrp.set_flat_weights(flat.data(), flat.size());

    BeliefSearchPool sp(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kWireVersionV72, 2);
    sp.set_vgrp(vgrp);
    const Tables& tables = sp.tables();
    const RuleConfig rules = sp.rules();

    const auto& bk_init = sp.slot_bank(0);
    if (bk_init.leaf_util4.count != static_cast<std::size_t>(kCap) * 4U) {
        std::fprintf(
            stderr,
            "FAIL[TEST 40]: leaf_util4.count=%zu expected=%zu\n",
            bk_init.leaf_util4.count,
            static_cast<std::size_t>(kCap) * 4U
        );
        return false;
    }
    for (std::size_t i = 0U; i < bk_init.leaf_util4.count; ++i) {
        if (bk_init.leaf_util4.ptr[i] != 0.0F) {
            std::fprintf(stderr, "FAIL[TEST 40]: non-zero initial leaf_util4[%zu]\n", i);
            return false;
        }
    }

    // Collect 4 distinct real root states with distinct hero seats {0, 1, 2, 3} and asymmetric scores
    // so every hero-relative seat rotation (hero + rel) & 3 produces distinct utilities.
    MahCuTpuPool seed_pool(tables_dir, 32, 1, 2, 0x136C0001ULL, 0, 16);
    seed_pool.reset_cohort(0, true);
    std::array<State, kG> roots{};
    std::array<bool, kG> have_seat{false, false, false, false};
    std::vector<i32> step_acts(32, 0);
    for (int tick = 0; tick < 64 && !(have_seat[0] && have_seat[1] && have_seat[2] && have_seat[3]);
         ++tick) {
        const CohortBuffers& cb = seed_pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const State& st = seed_pool.state(0, g);
            const int seat = st.current_player & 3;
            const int lc = cb.legal_counts.ptr[g];
            if (!have_seat[static_cast<std::size_t>(seat)] && !st.terminated && !st.truncated &&
                lc >= kM) {
                State copy = st;
                copy.round.score[0] = 350;
                copy.round.score[1] = 270;
                copy.round.score[2] = 220;
                copy.round.score[3] = 160;
                roots[static_cast<std::size_t>(seat)] = copy;
                have_seat[static_cast<std::size_t>(seat)] = true;
            }
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? cb.cand_action_id_bk.ptr[g * 32 + (tick % lc)] : 0;
        }
        (void)seed_pool.step_and_encode(0, step_acts.data(), true, true, true);
    }
    if (!(have_seat[0] && have_seat[1] && have_seat[2] && have_seat[3])) {
        std::fprintf(stderr, "FAIL[TEST 40]: failed to gather all 4 hero-seat roots\n");
        return false;
    }

    std::vector<u8> worlds(static_cast<std::size_t>(kG * kK) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(kG * kK), 1U);
    std::vector<i32> cand_acts(static_cast<std::size_t>(kG * kM), -1);
    for (int g = 0; g < kG; ++g) {
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            kK,
            0x136C1000ULL + static_cast<u64>(g),
            1.35F,
            0,
            rules
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(g * kK) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(kK) * 148U
        );
        int found = 0;
        for (int a = 0; a < kMaxActions && found < kM; ++a) {
            if (roots[static_cast<std::size_t>(g)].legal_action_mask[a] != 0U) {
                cand_acts[static_cast<std::size_t>(g * kM + found)] = a;
                ++found;
            }
        }
        if (found < kM) {
            std::fprintf(stderr, "FAIL[TEST 40]: root %d had < %d legal actions\n", g, kM);
            return false;
        }
    }
    // Mark one (g, k) world invalid to verify invalid-lane zeroing alongside active/padded/tail.
    wvalid[1U * static_cast<std::size_t>(kK) + 2U] = 0U;

    const float arena_centered[4] = {0.9F, 0.5F, -0.1F, -1.3F};
    const float arena_raw[4] = {1.0F, 0.6F, 0.0F, -1.2F};
    const std::array<const float*, 3> payoffs = {
        kDefaultPayoffPl120,
        arena_centered,
        arena_raw,
    };

    auto check_slot_leaf_util4 =
        [&](const SearchSlotBank& bk, int n_lanes, const float pf[4], const char* tag) -> bool {
        const float pf_sum = pf[0] + pf[1] + pf[2] + pf[3];
        for (int lane = 0; lane < bk.capacity; ++lane) {
            const auto lu = static_cast<std::size_t>(lane);
            const float u0 = bk.leaf_util.ptr[lu];
            const float* u4 = bk.leaf_util4.ptr + lu * 4U;
            if (std::memcmp(&u4[0], &u0, sizeof(float)) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 40 %s]: lane=%d leaf_util4[0]=%.8f != leaf_util=%.8f\n",
                    tag,
                    lane,
                    static_cast<double>(u4[0]),
                    static_cast<double>(u0)
                );
                return false;
            }
            if (lane >= n_lanes || (bk.active.ptr[lu] == 0U && bk.latched.ptr[lu] == 0U)) {
                for (int rel = 0; rel < 4; ++rel) {
                    if (u4[rel] != 0.0F) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 40 %s]: inactive lane=%d rel=%d stale leaf_util4=%.8f\n",
                            tag,
                            lane,
                            rel,
                            static_cast<double>(u4[rel])
                        );
                        return false;
                    }
                }
                continue;
            }
            float sum4 = 0.0F;
            for (int rel = 0; rel < 4; ++rel) {
                if (!std::isfinite(u4[rel])) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 40 %s]: lane=%d rel=%d non-finite leaf_util4\n",
                        tag,
                        lane,
                        rel
                    );
                    return false;
                }
                sum4 += u4[rel];
            }
            if (std::fabs(sum4 - pf_sum) > 1.0e-5F) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 40 %s]: lane=%d sum4=%.7f != pf_sum=%.7f\n",
                    tag,
                    lane,
                    static_cast<double>(sum4),
                    static_cast<double>(pf_sum)
                );
                return false;
            }
            if (bk.active.ptr[lu] != 0U) {
                const int hero = bk.root_seat.ptr[lu] & 3;
                const State& s = bk.states[lu];
                const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                    rules,
                    static_cast<int>(s.round.round_limit),
                    kTargetScore * 100
                );
                const GrpEvalResult ref = vgrp.eval_state(s, pf, lane_cr);
                for (int rel = 0; rel < 4; ++rel) {
                    const float exp_u = ref.util[(hero + rel) & 3];
                    if (std::memcmp(&u4[rel], &exp_u, sizeof(float)) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 40 %s]: open lane=%d hero=%d rel=%d got=%.7f exp=%.7f\n",
                            tag,
                            lane,
                            hero,
                            rel,
                            static_cast<double>(u4[rel]),
                            static_cast<double>(exp_u)
                        );
                        return false;
                    }
                }
            }
        }
        return true;
    };

    // Part A: load_stage2_wave + eval_open_leaves_vgrp + step_wave kyoku-end latch across all 3
    // payoff vectors (Pl120 zero-sum, Arena centered zero-sum, Arena raw constant-sum=0.4).
    int latched_total = 0;
    int open_total = 0;
    for (std::size_t pi = 0U; pi < payoffs.size(); ++pi) {
        const float* pf = payoffs[pi];
        Stage2WaveInput in{};
        in.root_states = roots.data();
        in.G = kG;
        in.m = kM;
        in.K = kK;
        in.worlds_g_k_4x37 = worlds.data();
        in.cand_actions_g_m = cand_acts.data();
        in.world_valid_g_k = wvalid.data();
        in.wave_seed = 0x136C2000ULL + static_cast<u64>(pi);
        in.payoff = pf;

        int n_act = sp.load_stage2_wave(0, in, kEffBucket);
        const auto& bk = sp.slot_bank(0);
        const int n_eval0 = sp.eval_open_leaves_vgrp(0, pf);
        if (n_eval0 != n_act || n_act <= 0) {
            std::fprintf(stderr, "FAIL[TEST 40]: unexpected n_eval0=%d n_act=%d\n", n_eval0, n_act);
            return false;
        }
        if (!check_slot_leaf_util4(bk, kTotal, pf, "open_wave")) {
            return false;
        }
        std::vector<i32> roll_acts(static_cast<std::size_t>(kTotal), 0);
        int latched_here = 0;
        for (int ply = 0; ply < 96 && n_act > 0; ++ply) {
            for (int lane = 0; lane < kTotal; ++lane) {
                const int lc = bk.legal_counts.ptr[lane];
                roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
            }
            n_act = sp.step_wave(0, roll_acts.data(), true, pf);
            latched_here = 0;
            for (int lane = 0; lane < kTotal; ++lane) {
                latched_here += (bk.latched.ptr[lane] != 0U) ? 1 : 0;
            }
            if (latched_here > 0 && n_act > 0) {
                break;
            }
        }
        (void)sp.eval_open_leaves_vgrp(0, pf);
        if (latched_here <= 0 || !check_slot_leaf_util4(bk, kTotal, pf, "latched_wave")) {
            std::fprintf(
                stderr,
                "FAIL[TEST 40]: latched wave check failed (lat=%d)\n",
                latched_here
            );
            return false;
        }
        latched_total += latched_here;
        open_total += n_act;
    }

    // Part B: Exact South-4 terminal verification (hero=3, distinct scores => exact rank payoffs
    // for all 4 hero-relative seats) AND load_stage2_wave_ragged + compact_mode step_wave_and_pack.
    {
        State s4_root = roots[3];
        s4_root.round.round = 7;
        s4_root.round.round_limit = 7;
        s4_root.round.score[0] = 380;
        s4_root.round.score[1] = 270;
        s4_root.round.score[2] = 210;
        s4_root.round.score[3] = 140;
        const auto sw4 = sample_conserved_worlds_b1_b2(
            tables,
            s4_root,
            nullptr,
            nullptr,
            kK,
            0x136C3000ULL,
            1.35F,
            0,
            rules
        );
        int s4_act = -1;
        for (int a = 0; a < kMaxActions; ++a) {
            if (s4_root.legal_action_mask[a] != 0U) {
                s4_act = a;
                break;
            }
        }
        const i32 pair_root[2] = {0, 0};
        const i32 pair_act[2] = {s4_act, s4_act};
        const u8 v_all[kK] = {1U, 1U, 1U, 1U};
        Stage2WaveRaggedInput rin{};
        rin.root_states = &s4_root;
        rin.G = 1;
        rin.K = kK;
        rin.n_pairs = 2;
        rin.worlds_g_k_4x37 = sw4.worlds_4x37.data();
        rin.pair_root_idx = pair_root;
        rin.pair_cand_actions = pair_act;
        rin.world_valid_g_k = v_all;
        rin.wave_seed = 0x136C3001ULL;
        rin.payoff = arena_centered;

        // Reload slot 0 (which held 32 populated lanes above) with only 8 lanes & bucket 16:
        // proves load_stage2_wave_ragged zeroes stale tail lanes [8..128) cleanly!
        int n_act = sp.load_stage2_wave_ragged(0, rin, 16);
        const auto& bk = sp.slot_bank(0);
        const int buckets[3] = {4, 8, 16};
        std::vector<i32> c_acts(16, 0);
        for (int ply = 0; ply < 256 && n_act > 0; ++ply) {
            const int nc = bk.n_compacted;
            for (int i = 0; i < nc; ++i) {
                c_acts[static_cast<std::size_t>(i)] = 0;
            }
            const StepAndPackResult sr = sp.step_wave_and_pack_pub(
                0,
                c_acts.data(),
                nc,
                true,
                buckets,
                3,
                arena_centered,
                true
            );
            n_act = sr.n_active;
        }
        if (n_act > 0) {
            (void)sp.eval_open_leaves_vgrp(0, arena_centered);
        }
        int term_cnt = 0;
        for (int lane = 0; lane < 8; ++lane) {
            const auto lu = static_cast<std::size_t>(lane);
            if (bk.latched_term.ptr[lu] != 0U) {
                ++term_cnt;
                const State& st = bk.states[lu];
                const int hero = bk.root_seat.ptr[lu] & 3;
                u8 iw[4];
                for (int p = 0; p < 4; ++p) {
                    iw[p] = static_cast<u8>(st.round.init_wind[p] & 3);
                }
                const u32 iwp = agari_pack_init_wind(iw);
                const i32 sc[4] = {
                    st.round.score[0] * 100,
                    st.round.score[1] * 100,
                    st.round.score[2] * 100,
                    st.round.score[3] * 100,
                };
                for (int rel = 0; rel < 4; ++rel) {
                    const int rk =
                        agari_compute_rank(sc[0], sc[1], sc[2], sc[3], iwp, (hero + rel) & 3);
                    const float exp_u = arena_centered[rk];
                    const float got_u = bk.leaf_util4.ptr[lu * 4U + static_cast<std::size_t>(rel)];
                    if (std::memcmp(&got_u, &exp_u, sizeof(float)) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 40 term]: lane=%d rel=%d got=%.7f exp=%.7f\n",
                            lane,
                            rel,
                            static_cast<double>(got_u),
                            static_cast<double>(exp_u)
                        );
                        return false;
                    }
                }
            }
        }
        if (term_cnt <= 0 || !check_slot_leaf_util4(bk, 8, arena_centered, "s4_ragged_term")) {
            std::fprintf(
                stderr,
                "FAIL[TEST 40]: South-4 terminal/ragged check failed (term=%d)\n",
                term_cnt
            );
            return false;
        }
    }

    // Part C: Analytical Riichi ura-dora Rao-Blackwellization path (`try_eval_riichi_ura_rb`)
    // with non-zero Hero seat (hero = 2): verify all 4 hero-relative seats match brute-force
    // unseen-deck expectation to <= 1e-5, bit-exact leaf_util4[0] == leaf_util, and sum == 0.0.
    {
        constexpr int kRbHero = 2;
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = rules;
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(tables, rules, 0x136C4000ULL, 1U, wslot);
        State rb_root{};
        reset_with_dealer(tables, rb_root, kRbHero, wslot.round, ecfg_lin);
        rb_root.current_player = kRbHero;
        rb_root.round.dealer = 1;
        const i32 rb_sc[4] = {310, 260, 240, 190};
        for (int p = 0; p < kPlayers; ++p) {
            rb_root.round.seat_wind[p] = static_cast<i8>((p - 1 + kPlayers) % kPlayers);
            rb_root.round.score[p] = rb_sc[p];
        }
        rb_root.round.round = 2;
        rb_root.round.round_limit = 7;
        rb_root.round.honba = 1;
        rb_root.round.kyotaku = 1;
        const int disc4[4] = {0, 8, 9, 17};
        for (int p = 0; p < kPlayers; ++p) {
            rb_root.players.river[p][0] = river_pack_discard(disc4[p], false, false);
            rb_root.players.discard_counts[p] = 1;
        }
        rb_root.round.next_deck_ix = kFirstDrawIndex - 5;
        rb_root.round.dora_indicators[0] = 27;
        rb_root.round.deck[kFirstDoraIndicatorIndex] = 27;
        i8 h37[kTileTypesWithRed] = {};
        const int tiles14[14] = {1, 2, 3, 15, 15, 15, 21, 22, 22, 22, 36, 23, 16, 16};
        for (int t : tiles14) {
            ++h37[t];
        }
        set_player_hand(rb_root.players, kRbHero, h37);
        rb_root.round.last_draw = 16;
        rb_root.players.riichi[kRbHero] = true;
        rb_root.players.is_hand_concealed[kRbHero] = true;
        clear_mask(rb_root.legal_action_mask);
        clear_mask(rb_root.players.legal_action_mask[kRbHero]);
        rb_root.legal_action_mask[kActionTsumo] = 1U;
        rb_root.players.legal_action_mask[kRbHero][kActionTsumo] = 1U;

        const auto sw_rb = sample_conserved_worlds_b1_b2(
            tables,
            rb_root,
            nullptr,
            nullptr,
            1,
            0x136C4001ULL,
            1.35F,
            0,
            rules
        );
        constexpr u64 kRbWaveSeed = 0x136C4002ULL;
        const u64 wseed = splitmix64(kRbWaveSeed ^ splitmix64(0x574F524C44ULL));
        const u64 cseed = splitmix64(kRbWaveSeed ^ splitmix64(0xC0271E5EEDULL));
        State s_inj = rb_root;
        if (!inject_world_into_state_cpu(
                tables,
                rules,
                s_inj,
                kRbHero,
                sw_rb.worlds_4x37.data(),
                wseed,
                true
            )) {
            std::fprintf(stderr, "FAIL[TEST 40 rb]: inject_world_into_state_cpu failed\n");
            return false;
        }
        EngineConfig ecfg_ref{};
        ecfg_ref.rules = rules;
        ecfg_ref.fused_riichi = ecfg_ref.crn_round_wall_key = ecfg_ref.per_seat_draw_queues = true;
        ecfg_ref.auto_round_end = true;
        const AgariCertRuleParams lane_cr =
            agari_cert_rules_from_rule_config(rules, 7, kTargetScore * 100);
        double bf_u4[4] = {};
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
            i8 h_pre[kTileTypesWithRed];
            std::memcpy(h_pre, s_bf.players.hand_with_red[kRbHero], kTileTypesWithRed);
            --h_pre[16];
            const YakuValue yv =
                belief_detail::eval_seat_yaku(tables, rules, s_bf, kRbHero, h_pre, 16, false, dora);
            s_bf.players.has_yaku[kRbHero][kWinCurrentTile] = yv.has_yaku;
            s_bf.players.fan[kRbHero][kWinCurrentTile] = yv.fan;
            s_bf.players.fu[kRbHero][kWinCurrentTile] = yv.fu;
            u32 deal = 1U;
            step_with_seed(tables, s_bf, kActionTsumo, cseed, deal, ecfg_ref);
            const GrpEvalResult ev = vgrp.eval_state(s_bf, kDefaultPayoffPl120, lane_cr);
            for (int rel = 0; rel < 4; ++rel) {
                bf_u4[rel] += static_cast<double>(ev.util[(kRbHero + rel) & 3]);
            }
            ++n_unseen;
        }
        const u8 v1[1] = {1U};
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput rbin{};
        rbin.root_states = &rb_root;
        rbin.G = 1;
        rbin.m = 1;
        rbin.K = 1;
        rbin.worlds_g_k_4x37 = sw_rb.worlds_4x37.data();
        rbin.cand_actions_g_m = cand_tsumo;
        rbin.world_valid_g_k = v1;
        rbin.wave_seed = kRbWaveSeed;
        rbin.payoff = kDefaultPayoffPl120;
        const int n_rb = sp.load_stage2_wave(1, rbin, 1);
        const auto& bk1 = sp.slot_bank(1);
        if (n_rb != 0 || bk1.latched.ptr[0] != 1U ||
            !check_slot_leaf_util4(bk1, 1, kDefaultPayoffPl120, "rb_ura_hero2")) {
            std::fprintf(stderr, "FAIL[TEST 40 rb]: Riichi ura-RB latch/util4 check failed\n");
            return false;
        }
        for (int rel = 0; rel < 4; ++rel) {
            const float exp_u = static_cast<float>(bf_u4[rel] / static_cast<double>(n_unseen));
            const float got_u = bk1.leaf_util4.ptr[rel];
            if (std::fabs(got_u - exp_u) > 1.0e-5F) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 40 rb]: hero=2 rel=%d got=%.7f bf=%.7f\n",
                    rel,
                    static_cast<double>(got_u),
                    static_cast<double>(exp_u)
                );
                return false;
            }
        }
    }

    std::printf(
        "[TEST 40] SearchSlotBank leaf_util4 hero-relative bit-exact & constant-sum invariants OK "
        "(latched=%d open=%d, open+latch+s4-term+compact+rb-ura-hero2)\n",
        latched_total,
        open_total
    );
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
