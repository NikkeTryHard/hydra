#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_wave14_nagashi_pao_and_snap(
    const std::string& tables_dir,
    BeliefSearchPool& sp,
    const Tables& tb,
    const RuleConfig& rules,
    const H3Grp2Mlp& vgrp
) {
    // Part 26d: 13B P1-3 Nagashi Mangan + Pao analytical Ron, 13D P2-3 CRN salt invariance,
    // 13D P2-5 river overflow b1_cd1_u8, and 13A P1-4 get_hero_riichi_snaps(include_last_disc).
    {
        // 1. Nagashi Mangan in eval_live_wall_le3_batch (live_wall == 0).
        State root_nag{};
        reset_state(root_nag);
        root_nag.current_player = 1;
        root_nag.round.dealer = 0;
        root_nag.round.round = 1;
        root_nag.round.honba = 0;
        root_nag.round.kyotaku = 0;
        root_nag.round.target = -1;
        root_nag.round.last_draw = -1;
        root_nag.round.next_deck_ix = kDeadWallTiles - 1;
        root_nag.round.last_deck_ix = kDeadWallTiles;
        root_nag.round.dora_indicators[0] = 31;
        for (int p = 0; p < 4; ++p) {
            root_nag.round.score[p] = 250;
            root_nag.players.has_nagashi_mangan[p] = (p == 1);
        }
        i8 h_nag[kTileTypesWithRed] = {};
        // Non-tenpai 14-tile hand holding both 1m (0, terminal) and 5m (4, middle tile).
        const int nag14[14] = {0, 4, 8, 9, 13, 17, 18, 22, 26, 27, 28, 29, 30, 31};
        for (int t : nag14) {
            ++h_nag[t];
        }
        set_player_hand(root_nag.players, 1, h_nag);
        root_nag.legal_action_mask[0] = 1U;
        root_nag.legal_action_mask[4] = 1U;
        root_nag.players.legal_action_mask[1][0] = 1U;
        root_nag.players.legal_action_mask[1][4] = 1U;

        belief_detail::BeliefGameMeta meta_nag{};
        belief_detail::build_belief_game_meta(root_nag, rules, nullptr, nullptr, meta_nag);
        u8 w_nag[4][37] = {};
        int rem_nag[37];
        std::memcpy(rem_nag, meta_nag.unseen_37, sizeof(rem_nag));
        // Give each opponent a deliberately scattered noten 13-tile hand.
        const int noten_opp[3][13] = {
            {1, 3, 6, 10, 12, 15, 19, 21, 24, 27, 28, 32, 33},
            {1, 3, 6, 10, 12, 15, 19, 21, 24, 27, 29, 32, 33},
            {2, 5, 7, 11, 14, 16, 20, 23, 25, 28, 30, 32, 33},
        };
        for (int o = 0; o < 3; ++o) {
            for (int t : noten_opp[o]) {
                ++w_nag[o][t];
                --rem_nag[t];
            }
        }
        int need_w = meta_nag.zone_sz[3];
        for (int t = 0; t < kTileTypesWithRed && need_w > 0; ++t) {
            while (rem_nag[t] > 0 && need_w > 0) {
                ++w_nag[3][t];
                --rem_nag[t];
                --need_w;
            }
        }
        u8 w_nag_flat[148];
        std::memcpy(w_nag_flat, w_nag, 148U);
        const u8 v1[1] = {1U};
        const LiveWallLe3BatchResult res_nag =
            eval_live_wall_le3_batch(sp, &root_nag, 1, w_nag_flat, v1, 1, 0x26D001ULL);
        const AgariCertRuleParams cr_nag = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(root_nag.round.round_limit),
            kTargetScore * 100
        );
        const u8 iw0[4] = {0U, 1U, 2U, 3U};
        const i32 sc_nag_hit[4] = {21000, 33000, 23000, 23000};
        const i32 sc_noten[4] = {25000, 25000, 25000, 25000};
        const float ref_nag =
            vgrp.eval_post_kyoku(sc_nag_hit, iw0, 0, 1, false, 1, 0, kDefaultPayoffPl120, cr_nag)
                .util[1];
        const float ref_brk =
            vgrp.eval_post_kyoku(sc_noten, iw0, 0, 1, false, 1, 0, kDefaultPayoffPl120, cr_nag)
                .util[1];
        if (res_nag.is_active.ptr[0] != 1U ||
            std::fabs(res_nag.mean_util.ptr[0] - ref_nag) > 1.0e-5F ||
            std::fabs(res_nag.mean_util.ptr[1] - ref_brk) > 1.0e-5F) {
            std::fprintf(
                stderr,
                "FAIL[26d-nag]: Nagashi mismatch u_1m=%.6f(ref=%.6f) u_5m=%.6f(ref=%.6f)\n",
                res_nag.mean_util.ptr[0],
                ref_nag,
                res_nag.mean_util.ptr[1],
                ref_brk
            );
            return false;
        }

        // 2. Pao analytical Ron across all 3 paths (single-state, batch fast, batch slow).
        State root_pao{};
        reset_state(root_pao);
        root_pao.current_player = 0;
        root_pao.round.dealer = 0;
        root_pao.round.round = 2;
        root_pao.round.honba = 2;
        root_pao.round.kyotaku = 1;
        root_pao.round.score[0] = 300;
        root_pao.round.score[1] = 250;
        root_pao.round.score[2] = 250;
        root_pao.round.score[3] = 200;
        root_pao.round.next_deck_ix = kFirstDrawIndex - 16;
        root_pao.round.dora_indicators[0] = 28;
        // Opp 1 (seat 1) has 3 open Dragon pons, 3rd confirming meld from seat 2 -> pao.liable = 2.
        root_pao.players.melds[1][0] = meld_make(kActionPon, 31, 1);
        root_pao.players.melds[1][1] = meld_make(kActionPon, 32, 3);
        root_pao.players.melds[1][2] = meld_make(kActionPon, 33, 1);
        root_pao.players.meld_counts[1] = 3;
        root_pao.players.is_hand_concealed[1] = false;
        i8 h_pao[kTileTypesWithRed] = {};
        const int pao14[14] = {9, 10, 11, 12, 13, 14, 18, 19, 20, 21, 22, 23, 27, 27};
        for (int t : pao14) {
            ++h_pao[t];
        }
        set_player_hand(root_pao.players, 0, h_pao);
        const PaoInfo pi = mahcu::pao_info(root_pao, 1, rules);
        if (!pi.active || pi.liable != 2) {
            std::fprintf(
                stderr,
                "FAIL[26d-pao]: pao_info active=%d liable=%d\n",
                pi.active ? 1 : 0,
                pi.liable
            );
            return false;
        }
        belief_detail::BeliefGameMeta meta_pao{};
        belief_detail::build_belief_game_meta(root_pao, rules, nullptr, nullptr, meta_pao);
        u8 w_pao[4][37] = {};
        int rem_pao[37];
        std::memcpy(rem_pao, meta_pao.unseen_37, sizeof(rem_pao));
        // Seat 1 (o=0, 4 tiles): 123m + 8p -> waits on 8p (16) for Daisangen yakuman!
        const int opp1_4[4] = {0, 1, 2, 16};
        for (int t : opp1_4) {
            ++w_pao[0][t];
            --rem_pao[t];
        }
        for (int z = 1; z < 4; ++z) {
            int need = meta_pao.zone_sz[z];
            for (int t = 0; t < kTileTypesWithRed && need > 0; ++t) {
                while (rem_pao[t] > 0 && need > 0) {
                    ++w_pao[z][t];
                    --rem_pao[t];
                    --need;
                }
            }
        }
        u8 w_pao_flat[148];
        std::memcpy(w_pao_flat, w_pao, 148U);
        const WorldsPrivAndDealInResult pd_s = inject_worlds_priv_extra_and_dealin(
            tb,
            root_pao,
            rules,
            w_pao_flat,
            v1,
            1,
            0x26D002ULL,
            &vgrp,
            kDefaultPayoffPl120
        );
        const InjectWorldsBatchResult pd_fast = inject_worlds_priv_extra_and_dealin_batch(
            sp,
            &root_pao,
            1,
            w_pao_flat,
            v1,
            1,
            0x26D002ULL,
            true,
            kDefaultPayoffPl120,
            true,
            false
        );
        const InjectWorldsBatchResult pd_slow = inject_worlds_priv_extra_and_dealin_batch(
            sp,
            &root_pao,
            1,
            w_pao_flat,
            v1,
            1,
            0x26D002ULL,
            true,
            kDefaultPayoffPl120,
            true,
            true
        );
        const AgariCertRuleParams cr_pao = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(root_pao.round.round_limit),
            kTargetScore * 100
        );
        const float bu_pao = vgrp.eval_state(root_pao, kDefaultPayoffPl120, cr_pao).util[0];
        // Hero pays 16,000 (0 honba), seat 2 pays 16,600 (16,000 + 2*300 honba), seat 1 gets 33,600.
        const i32 sc_pao_post[4] = {14000, 58600, 8400, 20000};
        const float ref_du_pao =
            vgrp.eval_post_kyoku(sc_pao_post, iw0, 0, 2, false, 0, 0, kDefaultPayoffPl120, cr_pao)
                .util[0] -
            bu_pao;
        if (std::fabs(pd_s.expected_ron_pts[16] - 16000.0F) > 1.0e-2F ||
            std::fabs(pd_fast.expected_ron_pts.ptr[16] - 16000.0F) > 1.0e-2F ||
            std::fabs(pd_slow.expected_ron_pts.ptr[16] - 16000.0F) > 1.0e-2F ||
            std::fabs(pd_s.ron_util_delta[16] - ref_du_pao) > 1.0e-5F ||
            std::fabs(pd_fast.ron_util_delta.ptr[16] - ref_du_pao) > 1.0e-5F ||
            std::fabs(pd_slow.ron_util_delta.ptr[16] - ref_du_pao) > 1.0e-5F) {
            std::fprintf(
                stderr,
                "FAIL[26d-pao]: pts=(%.1f,%.1f,%.1f) du=(%.6f,%.6f,%.6f ref=%.6f)\n",
                pd_s.expected_ron_pts[16],
                pd_fast.expected_ron_pts.ptr[16],
                pd_slow.expected_ron_pts.ptr[16],
                pd_s.ron_util_delta[16],
                pd_fast.ron_util_delta.ptr[16],
                pd_slow.ron_util_delta.ptr[16],
                ref_du_pao
            );
            return false;
        }

        // 3. 13D P2-3 CRN salt invariance across wave-local root index g.
        MahCuTpuPool pool(tables_dir, 4, 1, 2, 2026122601ULL, 0, 4, true);
        pool.reset_cohort(0, false, true);
        const State rA = pool.state(0, 0);
        const State rB = pool.state(0, 1);
        const auto swA =
            sample_conserved_worlds_b1_b2(tb, rA, nullptr, nullptr, 2, 111ULL, 1.0F, 0, rules);
        const auto swB =
            sample_conserved_worlds_b1_b2(tb, rB, nullptr, nullptr, 2, 222ULL, 1.0F, 0, rules);
        const i32 actA = pool.buffers(0).cand_action_id_bk.ptr[0];
        const i32 actB = pool.buffers(0).cand_action_id_bk.ptr[32];
        const State roots_ab[2] = {rA, rB};
        const State roots_ba[2] = {rB, rA};
        u8 w_ab[4 * 148];
        u8 w_ba[4 * 148];
        std::memcpy(w_ab, swA.worlds_4x37.data(), 2U * 148U);
        std::memcpy(w_ab + 2U * 148U, swB.worlds_4x37.data(), 2U * 148U);
        std::memcpy(w_ba, swB.worlds_4x37.data(), 2U * 148U);
        std::memcpy(w_ba + 2U * 148U, swA.worlds_4x37.data(), 2U * 148U);
        const i32 pr_idx[2] = {0, 1};
        const i32 pa_ab[2] = {actA, actB};
        const i32 pa_ba[2] = {actB, actA};
        Stage2WaveRaggedInput rag_ab{};
        rag_ab.root_states = roots_ab;
        rag_ab.G = 2;
        rag_ab.K = 2;
        rag_ab.n_pairs = 2;
        rag_ab.worlds_g_k_4x37 = w_ab;
        rag_ab.pair_root_idx = pr_idx;
        rag_ab.pair_cand_actions = pa_ab;
        rag_ab.wave_seed = 0x26D333ULL;
        Stage2WaveRaggedInput rag_ba = rag_ab;
        rag_ba.root_states = roots_ba;
        rag_ba.worlds_g_k_4x37 = w_ba;
        rag_ba.pair_cand_actions = pa_ba;
        (void)sp.load_stage2_wave_ragged(0, rag_ab, 16);
        (void)sp.load_stage2_wave_ragged(1, rag_ba, 16);
        const auto& bk0 = sp.slot_bank(0);
        const auto& bk1 = sp.slot_bank(1);
        for (int k = 0; k < 2; ++k) {
            const auto l0 = static_cast<std::size_t>(2 + k);
            const auto l1 = static_cast<std::size_t>(k);
            if (bk0.seeds[l0] != bk1.seeds[l1] ||
                std::memcmp(&bk0.states[l0], &bk1.states[l1], sizeof(State)) != 0) {
                std::fprintf(stderr, "FAIL[26d-salt]: wave-local g leaked into CRN salt k=%d\n", k);
                return false;
            }
        }

        // 4. 13D P2-5 river overflow in encode_priv_extra_v72's b1_cd1_u8.
        State st_ovf{};
        reset_state(st_ovf);
        st_ovf.current_player = 0;
        st_ovf.round.dora_indicators[0] = 0;
        st_ovf.players.discard_counts[0] = 26;
        for (int i = 0; i < kMaxRiverTiles; ++i) {
            st_ovf.players.river[0][i] = river_pack_discard(1, false, false);
            st_ovf.round.action_history[0][i] = 0;
            st_ovf.round.action_history[1][i] = 1;
            st_ovf.round.action_history[2][i] = 0;
        }
        // Discard #25: unclaimed Haku (31); Discard #26: Hatsu (32) claimed by seat 1 Pon.
        st_ovf.round.action_history[0][24] = 0;
        st_ovf.round.action_history[1][24] = 31;
        st_ovf.round.action_history[2][24] = 0;
        st_ovf.round.action_history[0][25] = 0;
        st_ovf.round.action_history[1][25] = 32;
        st_ovf.round.action_history[2][25] = 0;
        st_ovf.round.action_history[0][26] = 1;
        st_ovf.round.action_history[1][26] = kActionPon;
        st_ovf.round.action_history[2][26] = -1;
        st_ovf.round.round_step = 27;
        st_ovf.players.melds[1][0] = meld_make(kActionPon, 32, 3);
        st_ovf.players.meld_counts[1] = 1;
        u16 priv_ovf[kTpuTokenCountV72 * kTpuPrivExtraColsV72] = {};
        u8 b1_cd1[4 * 37] = {};
        encode_priv_extra_v72(tb, st_ovf, priv_ovf, b1_cd1, nullptr, nullptr, &rules, false);
        if (b1_cd1[3 * 37 + 31] != 3U || b1_cd1[3 * 37 + 32] != 1U) {
            std::fprintf(
                stderr,
                "FAIL[26d-ovf]: river overflow b1_cd1 wall Haku=%u(exp 3) Hatsu=%u(exp 1)\n",
                static_cast<unsigned>(b1_cd1[3 * 37 + 31]),
                static_cast<unsigned>(b1_cd1[3 * 37 + 32])
            );
            return false;
        }

        // 5. 13A P1-4 get_hero_riichi_snaps default Riichi-only vs include_last_disc=true.
        hydra3::tpu_ext::ExtEvalPool
            ext(tables_dir, 4, 1, 2, "v72", false, false, kWireVersionV72, kWireVersionV72);
        ext.reset_ext_eval(0x26D555ULL, 16, false, true, false, "v72");
        const std::vector<int> b4 = {4};
        ext.prepare_cohort_initial(0, b4, b4);
        auto& cm = ext.cohort_mut(0);
        if (cm.n_hero > 0) {
            const int hl = cm.hero_nn_lanes[0];
            const auto lu = static_cast<std::size_t>(hl);
            cm.riichi_snap_mask[lu] = 0U;
            cm.last_disc_snap_mask[lu] = 0x04U;
            const i32 hs[1] = {0};
            std::vector<u8> sb(4U * sizeof(RiichiSnapSlot), 0U);
            u8 m_rii[1] = {0xFFU};
            u8 m_all[1] = {0xFFU};
            ext.get_hero_riichi_snaps(0, hs, 1, sb.data(), m_rii);
            ext.get_hero_riichi_snaps(0, hs, 1, sb.data(), m_all, true);
            if (m_rii[0] != 0U || m_all[0] != 0x04U) {
                std::fprintf(
                    stderr,
                    "FAIL[26d-snap]: include_last_disc mismatch (rii=0x%02x all=0x%02x)\n",
                    static_cast<unsigned>(m_rii[0]),
                    static_cast<unsigned>(m_all[0])
                );
                return false;
            }
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
