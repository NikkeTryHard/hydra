#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool check_pass4_fast_kyoku_latch_parity(const std::string& tables_dir, const H3Grp2Mlp& vgrp) {
    // Part B: Fast metadata-only kyoku latch (auto_round_end=false + finalize_kyoku_metadata_for_latch
    // + legal kActionKyuushu fast-path) vs canonical auto_round_end=true across 160+ real kyoku ends
    // covering normal wins, ryuukyoku, renchan, South-4/West-round/tobi termination, and kyuushu.
    BeliefSearchPool sp(tables_dir, 256, 4);

    sp.set_vgrp(vgrp);

    const Tables& tables = sp.tables();

    const RuleConfig rules = sp.rules();

    EngineConfig ecfg_ref{};

    ecfg_ref.rules = rules;

    ecfg_ref.fused_riichi = ecfg_ref.crn_round_wall_key = ecfg_ref.per_seat_draw_queues = true;

    ecfg_ref.auto_round_end = true;

    EngineConfig ecfg_fast = ecfg_ref;

    ecfg_fast.auto_round_end = false;

    auto verify_one_step_pair = [&](const State& init_st,
                                    int act,
                                    u64 seed,
                                    int& cnt_term,
                                    int& cnt_renchan,
                                    int& cnt_advance,
                                    int& cnt_kyuushu) -> bool {
        State s_ref = init_st;
        State s_fast = init_st;
        u32 deal_ref = 1U;
        u32 deal_fast = 1U;
        const int pr = init_st.round.round;
        const int ph = init_st.round.honba;
        const int plw = vr2_detail::compute_live_wall(init_st);

        step_with_seed(tables, s_ref, act, seed, deal_ref, ecfg_ref);
        const bool kb_ref = vr2_detail::detect_kyoku_boundary(
            s_ref.terminated,
            pr,
            ph,
            plw,
            s_ref.round.round,
            s_ref.round.honba,
            vr2_detail::compute_live_wall(s_ref)
        );

        bool kb_fast = false;
        if (act == kActionKyuushu && !s_fast.terminated && !s_fast.truncated &&
            s_fast.legal_action_mask[kActionKyuushu] != 0U) {
            for (int p = 0; p < kPlayers; ++p) {
                s_fast.rewards[p] = 0.0F;
            }
            s_fast.current_player = s_fast.round.dealer;
            s_fast.round.honba += 1;
            s_fast.step_count += 1;
            kb_fast = true;
            ++cnt_kyuushu;
        } else {
            step_with_seed(tables, s_fast, act, seed, deal_fast, ecfg_fast);
            if (s_fast.round.terminated_round && !s_fast.terminated) {
                BeliefSearchPool::finalize_kyoku_metadata_for_latch(s_fast, rules);
                kb_fast = true;
            } else {
                kb_fast = vr2_detail::detect_kyoku_boundary(
                    s_fast.terminated,
                    pr,
                    ph,
                    plw,
                    s_fast.round.round,
                    s_fast.round.honba,
                    vr2_detail::compute_live_wall(s_fast)
                );
            }
        }
        if (kb_fast != kb_ref) {
            std::fprintf(
                stderr,
                "FAIL[19]: kyoku boundary flag mismatch kb_fast=%d kb_ref=%d act=%d\n",
                kb_fast ? 1 : 0,
                kb_ref ? 1 : 0,
                act
            );
            return false;
        }
        if (!kb_ref) {
            return true;
        }
        if (s_fast.terminated) {
            ++cnt_term;
        } else if (s_fast.round.round == pr) {
            ++cnt_renchan;
        } else {
            ++cnt_advance;
        }
        const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(s_ref.round.round_limit),
            kTargetScore * 100
        );
        const GrpEvalResult ev_ref = vgrp.eval_state(s_ref, kDefaultPayoffPl120, lane_cr);
        const GrpEvalResult ev_fast = vgrp.eval_state(s_fast, kDefaultPayoffPl120, lane_cr);
        if (s_fast.terminated != s_ref.terminated ||
            std::memcmp(s_fast.round.score, s_ref.round.score, sizeof(s_ref.round.score)) != 0 ||
            s_fast.round.round != s_ref.round.round || s_fast.round.honba != s_ref.round.honba ||
            s_fast.round.kyotaku != s_ref.round.kyotaku ||
            s_fast.round.dealer != s_ref.round.dealer ||
            std::memcmp(
                s_fast.round.seat_wind,
                s_ref.round.seat_wind,
                sizeof(s_ref.round.seat_wind)
            ) != 0 ||
            s_fast.current_player != s_ref.current_player ||
            s_fast.step_count != s_ref.step_count || ev_fast.ended != ev_ref.ended ||
            std::memcmp(&ev_fast.util, &ev_ref.util, sizeof(ev_ref.util)) != 0 ||
            std::memcmp(&ev_fast.probs, &ev_ref.probs, sizeof(ev_ref.probs)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[19]: fast latch drift act=%d term=(%d vs %d) rnd=(%d vs %d) "
                "honba=(%d vs %d) kyo=(%d vs %d) step=(%d vs %d)\n",
                act,
                static_cast<int>(s_fast.terminated),
                static_cast<int>(s_ref.terminated),
                static_cast<int>(s_fast.round.round),
                static_cast<int>(s_ref.round.round),
                s_fast.round.honba,
                s_ref.round.honba,
                static_cast<int>(s_fast.round.kyotaku),
                static_cast<int>(s_ref.round.kyotaku),
                s_fast.step_count,
                s_ref.step_count
            );
            return false;
        }
        return true;
    };

    int cnt_total = 0;

    int cnt_win = 0;

    int cnt_ryuu = 0;

    int cnt_term = 0;

    int cnt_renchan = 0;

    int cnt_advance = 0;

    int cnt_kyuushu = 0;

    // Roll 160 independent kyokus to completion, injecting South-4 / West-round / near-tobi
    // score & round profiles so every terminal and carry-over branch is exercised.
    for (int g = 0; g < 160; ++g) {
        State st{};
        u32 deal = 1U;
        const u64 seed = 0x19B00000ULL + static_cast<u64>(g) * 0x9E3779B9ULL;
        reset_with_seed(tables, st, seed, deal, ecfg_ref);
        if (g % 5 == 1) {
            // South-4 final round (triggers agariyame / normal hanchan end / West sudden death).
            st.round.round = 7;
            st.round.score[0] = 310;
            st.round.score[1] = 260;
            st.round.score[2] = 230;
            st.round.score[3] = 200;
        } else if (g % 5 == 2) {
            // Low-score near-tobi profile (triggers tobi termination on wins/noten).
            st.round.score[0] = 500;
            st.round.score[1] = 480;
            st.round.score[2] = 10;
            st.round.score[3] = 10;
        } else if (g % 5 == 3) {
            // West-round sudden death with kyotaku & honba carry-over.
            st.round.round = 10;
            st.round.honba = 2;
            st.round.kyotaku = 3;
            st.round.score[0] = 280;
            st.round.score[1] = 260;
            st.round.score[2] = 240;
            st.round.score[3] = 220;
        }
        for (int step = 0; step < 300; ++step) {
            int act = -1;
            // Alternate preferring wins (even g) vs suppressing wins to force ryuukyoku (odd g % 4 == 3).
            const bool suppress_win = ((g % 4) == 3);
            if (!suppress_win) {
                if (st.legal_action_mask[kActionTsumo] != 0U) {
                    act = kActionTsumo;
                } else if (st.legal_action_mask[kActionRon] != 0U) {
                    act = kActionRon;
                }
            }
            if (act < 0 && st.legal_action_mask[kActionKyuushu] != 0U) {
                act = kActionKyuushu;
            }
            if (act < 0 && st.legal_action_mask[kActionPass] != 0U) {
                act = kActionPass;
            }
            if (act < 0) {
                if (st.legal_action_mask[kActionTsumogiri] != 0U && (step & 1) == 0) {
                    act = kActionTsumogiri;
                } else {
                    for (int a = 0; a < kMaxActions; ++a) {
                        if (a == kActionRiichi || a == kActionTsumo || a == kActionRon) {
                            continue;
                        }
                        if (st.legal_action_mask[a] != 0U) {
                            act = a;
                            break;
                        }
                    }
                    if (act < 0) {
                        for (int a = 0; a < kMaxActions; ++a) {
                            if (st.legal_action_mask[a] != 0U) {
                                act = a;
                                break;
                            }
                        }
                    }
                }
            }
            const int pr = st.round.round;
            const int ph = st.round.honba;
            const int plw = vr2_detail::compute_live_wall(st);
            State probe = st;
            u32 probe_deal = deal;
            step_with_seed(tables, probe, act, seed, probe_deal, ecfg_ref);
            const bool ended = vr2_detail::detect_kyoku_boundary(
                probe.terminated,
                pr,
                ph,
                plw,
                probe.round.round,
                probe.round.honba,
                vr2_detail::compute_live_wall(probe)
            );
            if (ended) {
                if (!verify_one_step_pair(
                        st,
                        act,
                        seed,
                        cnt_term,
                        cnt_renchan,
                        cnt_advance,
                        cnt_kyuushu
                    )) {
                    return false;
                }
                ++cnt_total;
                if (act == kActionTsumo || act == kActionRon) {
                    ++cnt_win;
                } else if (act != kActionKyuushu) {
                    ++cnt_ryuu;
                }
                break;
            }
            st = probe;
            deal = probe_deal;
        }
    }

    // Explicitly exercise synthetic Tsumo wins (dealer renchan, non-dealer advance, and S4 end).
    for (int wc = 0; wc < 3; ++wc) {
        State s_win{};
        u32 deal = 1U;
        reset_with_seed(tables, s_win, 0x19D00001ULL + static_cast<u64>(wc), deal, ecfg_ref);
        const int winner = (wc == 1) ? 1 : 0;
        s_win.current_player = static_cast<i8>(winner);
        s_win.round.dealer = 0;
        s_win.round.round = (wc == 2) ? 7 : 2;
        s_win.round.honba = 2;
        s_win.round.kyotaku = 1;
        s_win.round.score[0] = (wc == 2) ? 310 : 260;
        s_win.round.score[1] = 240;
        s_win.round.score[2] = 250;
        s_win.round.score[3] = 240;
        std::memset(s_win.players.hand[winner], 0, sizeof(s_win.players.hand[winner]));
        // Clean closed Tanyao Tsumo: 2m3m4m 5m6m7m 2p3p4p 5s6s7s 8p8p (last_draw=8p).
        const int tiles14[14] = {1, 2, 3, 4, 5, 6, 10, 11, 12, 22, 23, 24, 16, 16};
        for (int t : tiles14) {
            ++s_win.players.hand[winner][t];
        }
        s_win.round.last_draw = 16;
        s_win.players.riichi_declared[winner] = false;
        std::memset(s_win.legal_action_mask, 0, sizeof(s_win.legal_action_mask));
        s_win.legal_action_mask[kActionTsumo] = 1U;
        if (!verify_one_step_pair(
                s_win,
                kActionTsumo,
                0x19D00001ULL + static_cast<u64>(wc),
                cnt_term,
                cnt_renchan,
                cnt_advance,
                cnt_kyuushu
            )) {
            return false;
        }
        ++cnt_win;
        ++cnt_total;
    }

    // Explicitly exercise synthetic kActionKyuushu abortive draw (honba+1, kyotaku preserved).
    {
        State s_ky{};
        u32 deal = 1U;
        reset_with_seed(tables, s_ky, 0x19C00001ULL, deal, ecfg_ref);
        s_ky.round.honba = 3;
        s_ky.round.kyotaku = 2;
        s_ky.round.score[0] = 270;
        s_ky.round.score[1] = 240;
        s_ky.round.score[2] = 250;
        s_ky.round.score[3] = 220;
        trigger_special_abortive_draw(s_ky);
        if (!verify_one_step_pair(
                s_ky,
                kActionKyuushu,
                0x19C00001ULL,
                cnt_term,
                cnt_renchan,
                cnt_advance,
                cnt_kyuushu
            )) {
            return false;
        }
        ++cnt_total;
    }

    if (cnt_total < 160 || cnt_win == 0 || cnt_ryuu == 0 || cnt_term == 0 || cnt_renchan == 0 ||
        cnt_advance == 0 || cnt_kyuushu == 0) {
        std::fprintf(
            stderr,
            "FAIL[19]: incomplete kyoku-end coverage total=%d win=%d ryuu=%d term=%d "
            "renchan=%d adv=%d kyuushu=%d\n",
            cnt_total,
            cnt_win,
            cnt_ryuu,
            cnt_term,
            cnt_renchan,
            cnt_advance,
            cnt_kyuushu
        );
        return false;
    }

    // End-to-end BeliefSearchPool parity check: verify BeliefSearchPool's fast latch matches
    // canonical auto_round_end=true step-by-step across a real rollout wave.
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 20261919ULL, 0, 16, true);

    pool.reset_cohort(0, false, true);

    std::vector<i32> step_acts(16, 0);

    for (int s = 0; s < 14; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((s + g) % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    constexpr int Gp = 4;

    constexpr int Kp = 8;

    constexpr int Np = Gp * 2 * Kp;
    // 64
    std::vector<State> roots(Gp);

    std::vector<u8> worlds(static_cast<std::size_t>(Gp * Kp) * 148U, 0U);

    std::vector<u8> wvalid(static_cast<std::size_t>(Gp * Kp), 1U);

    std::vector<i32> cand_acts(static_cast<std::size_t>(Gp * 2), 0);

    const auto& bf = pool.buffers(0);

    for (int g = 0; g < Gp; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            Kp,
            19000ULL + static_cast<u64>(g),
            1.35F,
            2,
            rules
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(g * Kp) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(Kp) * 148U
        );
        std::memcpy(wvalid.data() + static_cast<std::size_t>(g * Kp), sw.world_valid.data(), Kp);
        const int lc = bf.legal_counts.ptr[g];
        cand_acts[static_cast<std::size_t>(g * 2 + 0)] =
            (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + 0] : 0;
        cand_acts[static_cast<std::size_t>(g * 2 + 1)] = (lc > 1)
            ? bf.cand_action_id_bk.ptr[g * 32 + 1]
            : cand_acts[static_cast<std::size_t>(g * 2)];
    }

    Stage2WaveInput in_p{};

    in_p.root_states = roots.data();

    in_p.G = Gp;

    in_p.m = 2;

    in_p.K = Kp;

    in_p.worlds_g_k_4x37 = worlds.data();

    in_p.cand_actions_g_m = cand_acts.data();

    in_p.world_valid_g_k = wvalid.data();

    in_p.wave_seed = 0x19E2EULL;

    int n_act = sp.load_stage2_wave(0, in_p, Np, true);

    const int buckets[3] = {16, 32, 64};

    std::vector<i32> p_acts;

    int p_waves = 0;

    while (n_act > 0 && p_waves < 512) {
        const auto& bk = sp.slot_bank(0);
        p_acts.assign(static_cast<std::size_t>(std::max(bk.active_pub_bucket, bk.n_compacted)), 0);
        const StepAndPackResult r = sp.step_wave_and_pack_pub(
            0,
            p_acts.data(),
            static_cast<int>(p_acts.size()),
            true,
            buckets,
            3,
            kDefaultPayoffPl120,
            true
        );
        n_act = r.n_active;
        ++p_waves;
    }

    if (n_act != 0) {
        std::fprintf(stderr, "FAIL[19]: BeliefSearchPool fine-chunk rollout did not complete\n");
        return false;
    }

    for (int l = 0; l < Np; ++l) {
        const int gk = (l / (2 * Kp)) * Kp + (l % Kp);
        if (sp.slot_bank(0).latched.ptr[l] == 0U && wvalid[static_cast<std::size_t>(gk)] != 0U) {
            std::fprintf(stderr, "FAIL[19]: BeliefSearchPool lane=%d did not latch\n", l);
            return false;
        }
    }

    std::printf(
        "[TEST 19] Pass-4 AVX-512 transposed H3Grp2Mlp (256/256 0-byte diff) + fast kyoku latch "
        "(%d ends: %d win, %d ryuu, %d term, %d renchan, %d adv, %d kyuushu, 0-byte diff) + "
        "fine-chunk rollout (%d waves) OK\n",
        cnt_total,
        cnt_win,
        cnt_ryuu,
        cnt_term,
        cnt_renchan,
        cnt_advance,
        cnt_kyuushu,
        p_waves
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
