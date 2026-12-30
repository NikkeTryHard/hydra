#include "tests/ext_mortal_host/host_tests.hpp"

namespace hydra3_tpu_tests::ext_mortal_host {

bool test_decode_agari_guard_and_pass2(const Tables& tables) {
    // 5A. South-4, non-dealer, 4th place, 1-han 30-fu Ron (1000 pts) leaves hero in 4th -> reject!
    State st_ag =
        make_crafted_discard_state(tables, {1, 2, 3, 4, 5, 6, 10, 11, 12, 19, 20, 22, 22}, -1, 20);
    st_ag.current_player = 1;
    st_ag.round.dealer = 0;
    st_ag.round.round = 7;  // South-4 (All-Last)
    st_ag.round.seat_wind[1] = 1;
    st_ag.round.score[0] = 400;  // 40000 (stays >= 30000 even after paying 8000 Mangan)
    st_ag.round.score[1] = 100;  // 10000 (4th)
    st_ag.round.score[2] = 260;  // 26000
    st_ag.round.score[3] = 240;  // 24000
    st_ag.round.target = 21;  // 4s -> Tanyao + Pinfu + Sanshoku + Dora = 5-han Mangan (8000 pts)
    st_ag.round.last_player = 0;
    i8 h_p1[kTileTypesWithRed] = {};
    for (int t : {1, 2, 3, 4, 5, 6, 10, 11, 12, 19, 20, 22, 22}) {
        ++h_p1[t];
    }
    set_player_hand(st_ag.players, 1, h_p1);
    st_ag.players.has_yaku[1][kWinCurrentTile] = true;
    st_ag.players.fan[1][kWinCurrentTile] = 5;  // Matches exact 5-han Mangan (8000 -> still 4th)
    st_ag.players.fu[1][kWinCurrentTile] = 30;
    std::memset(st_ag.legal_action_mask, 0, sizeof(st_ag.legal_action_mask));
    std::memset(st_ag.players.legal_action_mask[1], 0, sizeof(st_ag.players.legal_action_mask[1]));
    st_ag.legal_action_mask[kActionRon] = 1U;
    st_ag.legal_action_mask[kActionPass] = 1U;
    st_ag.players.legal_action_mask[1][kActionRon] = 1U;
    st_ag.players.legal_action_mask[1][kActionPass] = 1U;

    float q46[kMortalActSpace];
    u8 mask46[kMortalActSpace] = {};
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    mask46[43] = 1U;
    mask46[45] = 1U;
    q46[43] = 5.0F;
    q46[45] = 1.0F;

    const MortalDecodeResult ag_tbl = mortal_decode_pass1(st_ag, q46, mask46, true, &tables);
    const MortalDecodeResult ag_notbl = mortal_decode_pass1(st_ag, q46, mask46, true, nullptr);
    const MortalDecodeResult ag_off = mortal_decode_pass1(st_ag, q46, mask46, false, &tables);
    if (ag_tbl.mahcu_action != kActionPass || ag_notbl.mahcu_action != kActionPass ||
        ag_off.mahcu_action != kActionRon) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5A]: agari_guard tbl=%d notbl=%d off=%d\n",
            ag_tbl.mahcu_action,
            ag_notbl.mahcu_action,
            ag_off.mahcu_action
        );
        return false;
    }

    // 5A2. When winning escapes 4th place (25000 + 3900 = 28900 > 27000), agari_guard ALLOWS Ron!
    st_ag.round.score[1] = 250;
    const MortalDecodeResult ag_ok_tbl = mortal_decode_pass1(st_ag, q46, mask46, true, &tables);
    const MortalDecodeResult ag_ok_notbl = mortal_decode_pass1(st_ag, q46, mask46, true, nullptr);
    if (ag_ok_tbl.mahcu_action != kActionRon || ag_ok_notbl.mahcu_action != kActionRon) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5A2]: agari_guard escape-4th tbl=%d notbl=%d\n",
            ag_ok_tbl.mahcu_action,
            ag_ok_notbl.mahcu_action
        );
        return false;
    }

    // 5B0. Single-discard Riichi hand (123m 456m 789p 23s 55s + 1z): directly emits fused 124!
    State st_r1 = make_crafted_discard_state(
        tables,
        {0, 1, 2, 3, 4, 5, 15, 16, 17, 19, 20, 22, 22, 27},
        27,
        40
    );
    st_r1.legal_action_mask[kActionRiichi] = 1U;
    st_r1.players.legal_action_mask[0][kActionRiichi] = 1U;
    std::memset(mask46, 0, sizeof(mask46));
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    mask46[37] = 1U;
    mask46[27] = 1U;
    q46[37] = 10.0F;
    q46[27] = 1.0F;
    const MortalDecodeResult r1_tbl = mortal_decode_pass1(st_r1, q46, mask46, true, &tables);
    const MortalDecodeResult r1_notbl = mortal_decode_pass1(st_r1, q46, mask46, true, nullptr);
    if (r1_tbl.needs_step2_riichi || r1_notbl.needs_step2_riichi ||
        r1_tbl.mahcu_action != kActionRiichiTsumogiri ||
        r1_notbl.mahcu_action != kActionRiichiTsumogiri) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5B0]: single-discard Riichi tbl=%d notbl=%d\n",
            r1_tbl.mahcu_action,
            r1_notbl.mahcu_action
        );
        return false;
    }

    // 5B. Multi-discard Riichi hand: 123m 456m 789p 234s 55s -> discarding 2s(19) OR 5s(22) tenpai!
    State st_r2 = make_crafted_discard_state(
        tables,
        {0, 1, 2, 3, 4, 5, 15, 16, 17, 19, 20, 21, 22, 22},
        22,
        40
    );
    st_r2.legal_action_mask[kActionRiichi] = 1U;
    st_r2.players.legal_action_mask[0][kActionRiichi] = 1U;
    std::memset(mask46, 0, sizeof(mask46));
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    mask46[37] = 1U;
    mask46[19] = 1U;
    mask46[22] = 1U;
    q46[37] = 10.0F;
    q46[19] = 1.0F;
    q46[22] = 2.0F;

    const MortalDecodeResult r2_tbl = mortal_decode_pass1(st_r2, q46, mask46, true, &tables);
    const MortalDecodeResult r2_notbl = mortal_decode_pass1(st_r2, q46, mask46, true, nullptr);
    if (!r2_tbl.needs_step2_riichi || !r2_notbl.needs_step2_riichi) {
        std::fprintf(stderr, "FAIL[TEST 5B]: expected needs_step2_riichi=true\n");
        return false;
    }

    // Encode Step-2 Riichi via MortalBatchEncoder::prepare_pass2_batch and decode fused action.
    MortalBatchEncoder enc(2);
    const int p2_lanes[1] = {0};
    const u8 p2_is_kan[1] = {0U};
    std::vector<float> obs_p2(static_cast<std::size_t>(kMortalObsFloats));
    u8 mask_p2[kMortalActSpace] = {};
    enc.prepare_pass2_batch(&st_r2, tables, p2_lanes, p2_is_kan, 1, false, obs_p2.data(), mask_p2);
    if (obs_at_nchw(obs_p2, 878, 0) != 1.0F || obs_at_nchw(obs_p2, 879, 0) != 0.0F ||
        mask_p2[19] != 1U || mask_p2[22] != 1U || mask_p2[37] != 0U) {
        std::fprintf(stderr, "FAIL[TEST 5B]: Step-2 Riichi obs/mask mutation mismatch\n");
        return false;
    }
    q46[19] = 3.0F;
    q46[22] = 8.0F;  // last_draw == 22 -> kActionRiichiTsumogiri (124)
    const int r_act_tsumo = mortal_decode_step2_riichi(st_r2, q46, mask_p2);
    q46[19] = 9.0F;  // tedashi 2s(19) -> 87 + 19 = 106
    const int r_act_ted = mortal_decode_step2_riichi(st_r2, q46, mask_p2);
    if (r_act_tsumo != kActionRiichiTsumogiri || r_act_ted != (kActionRiichiDiscardFirst + 19)) {
        std::fprintf(
            stderr,
            "FAIL[TEST 5B]: Step-2 Riichi decode tsumo=%d ted=%d\n",
            r_act_tsumo,
            r_act_ted
        );
        return false;
    }

    // 5C. Multi-candidate self-kan -> Pass-2 kan_select.
    State st_k2 = make_crafted_discard_state(
        tables,
        {0, 0, 0, 0, 9, 9, 9, 9, 18, 19, 20, 27, 27, 28},
        28,
        40
    );
    st_k2.legal_action_mask[37 + 0] = 1U;
    st_k2.legal_action_mask[37 + 9] = 1U;
    st_k2.players.legal_action_mask[0][37 + 0] = 1U;
    st_k2.players.legal_action_mask[0][37 + 9] = 1U;
    std::memset(mask46, 0, sizeof(mask46));
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    mask46[42] = 1U;
    q46[42] = 7.0F;
    const MortalDecodeResult k2_res = mortal_decode_pass1(st_k2, q46, mask46, true, &tables);
    if (!k2_res.needs_pass2_kan) {
        std::fprintf(stderr, "FAIL[TEST 5C]: expected needs_pass2_kan=true\n");
        return false;
    }
    const u8 p2_kan_flag[1] = {1U};
    enc.prepare_pass2_batch(
        &st_k2,
        tables,
        p2_lanes,
        p2_kan_flag,
        1,
        false,
        obs_p2.data(),
        mask_p2
    );
    if (obs_at_nchw(obs_p2, 870, 0) != 1.0F || mask_p2[0] != 1U || mask_p2[9] != 1U ||
        mask_p2[42] != 0U) {
        std::fprintf(stderr, "FAIL[TEST 5C]: Pass-2 kan obs/mask mismatch\n");
        return false;
    }
    for (int k = 0; k < kMortalActSpace; ++k) {
        q46[k] = -1.0e30F;
    }
    q46[0] = 2.0F;
    q46[9] = 6.0F;
    if (mortal_decode_pass2_kan(st_k2, q46, mask_p2) != (37 + 9)) {
        std::fprintf(stderr, "FAIL[TEST 5C]: Pass-2 kan decode mismatch\n");
        return false;
    }

    std::printf("[TEST 5] Pass-1 agari_guard + Step-2 Riichi + Pass-2 kan_select: OK\n");
    return true;
}

bool test_multithreaded_batch_parity(const Tables& tables) {
    constexpr int kN = 48;
    EngineConfig ecfg{};
    ecfg.rules = RuleConfig::tenhou_houou();
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;

    std::vector<State> states(kN);
    std::vector<int> active_lanes(kN);
    for (int g = 0; g < kN; ++g) {
        u32 deal = 0U;
        reset_with_seed(tables, states[g], 777000ULL + static_cast<u64>(g) * 131ULL, deal, ecfg);
        const int n_steps = (g % 17);
        for (int s = 0; s < n_steps && !states[g].terminated; ++s) {
            int act = 0;
            for (int a = 0; a < kMaxActions; ++a) {
                if (states[g].legal_action_mask[a] != 0U) {
                    act = a;
                    break;
                }
            }
            step_with_seed(tables, states[g], act, 777000ULL + static_cast<u64>(g), deal, ecfg);
        }
        if (g % 8 == 3) {
            // Force a quick-eval tsumogiri lane inside the mixed batch.
            std::memset(states[g].legal_action_mask, 0, sizeof(states[g].legal_action_mask));
            states[g].legal_action_mask[kActionTsumogiri] = 1U;
            states[g].round.target = -1;
            if (states[g].round.last_draw < 0) {
                states[g].round.last_draw = 0;
            }
        }
        active_lanes[g] = g;
    }

    MortalBatchEncoder enc(4);
    MortalThreadCache ref_cache;
    for (const bool nlc : {true, false}) {
        std::vector<int> nn_lanes(kN, -1);
        std::vector<int> quick_actions(kN, -2);
        std::vector<float> batch_obs(
            static_cast<std::size_t>(kN) * static_cast<std::size_t>(kMortalObsFloats)
        );
        std::vector<u8> batch_mask(
            static_cast<std::size_t>(kN) * static_cast<std::size_t>(kMortalActSpace)
        );

        const int n_nn = enc.prepare_pass1_batch(
            states.data(),
            tables,
            active_lanes.data(),
            kN,
            true,
            nlc,
            nn_lanes.data(),
            batch_obs.data(),
            batch_mask.data(),
            quick_actions.data()
        );

        int expected_nn = 0;
        std::vector<float> ref_obs(static_cast<std::size_t>(kMortalObsFloats));
        u8 ref_mask[kMortalActSpace] = {};
        for (int i = 0; i < kN; ++i) {
            const int qa = mortal_try_quick_eval(states[i], true);
            if (qa >= 0) {
                if (quick_actions[i] != qa) {
                    std::fprintf(stderr, "FAIL[TEST 6]: quick_actions[%d] mismatch\n", i);
                    return false;
                }
            } else {
                if (quick_actions[i] != -1 || nn_lanes[expected_nn] != i) {
                    std::fprintf(stderr, "FAIL[TEST 6]: nn_lanes compaction mismatch at %d\n", i);
                    return false;
                }
                encode_mortal_single(
                    states[i],
                    tables,
                    ref_cache,
                    ref_obs.data(),
                    ref_mask,
                    false,
                    nlc
                );
                const float* got_obs = batch_obs.data() +
                    static_cast<std::size_t>(expected_nn) *
                        static_cast<std::size_t>(kMortalObsFloats);
                const u8* got_mask = batch_mask.data() +
                    static_cast<std::size_t>(expected_nn) *
                        static_cast<std::size_t>(kMortalActSpace);
                if (std::memcmp(got_obs, ref_obs.data(), ref_obs.size() * sizeof(float)) != 0 ||
                    std::memcmp(got_mask, ref_mask, kMortalActSpace) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 6]: MT vs ST obs/mask mismatch at g=%d nlc=%d\n",
                        i,
                        nlc ? 1 : 0
                    );
                    return false;
                }
                ++expected_nn;
            }
        }
        if (n_nn != expected_nn || expected_nn == kN) {
            std::fprintf(
                stderr,
                "FAIL[TEST 6]: n_nn=%d expected_nn=%d kN=%d\n",
                n_nn,
                expected_nn,
                kN
            );
            return false;
        }
    }

    std::printf(
        "[TEST 6] Multi-threaded MortalBatchEncoder vs single-thread bit-exact parity: OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::ext_mortal_host
