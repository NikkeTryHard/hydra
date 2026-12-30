#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_wave14_pending_and_kan(
    BeliefSearchPool& sp,
    const Tables& tb,
    const RuleConfig& rules
) {
    // Part 26a: 13D P0-1 pending_winners/pending_rewards scrub + bit-identical world_phys_u32
    // + 13D P2-5 four-kan abortive draw Pon/Chi suppression.
    {
        State root_clean{};
        reset_state(root_clean);
        root_clean.current_player = 2;
        root_clean.round.last_player = 0;
        root_clean.round.target = 0;  // 1m discarded by seat 0
        root_clean.round.next_deck_ix = kFirstDrawIndex - 10;
        root_clean.round.dora_indicators[0] = 31;
        root_clean.players.river[0][0] = river_pack_discard(0, false, false);
        root_clean.players.discard_counts[0] = 1;
        i8 h_hero[kTileTypesWithRed] = {};
        const int hero13[13] = {1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 28, 28};
        for (int t : hero13) {
            ++h_hero[t];
        }
        set_player_hand(root_clean.players, 2, h_hero);
        root_clean.legal_action_mask[kActionRon] = 1U;
        root_clean.legal_action_mask[kActionPass] = 1U;
        root_clean.players.legal_action_mask[2][kActionRon] = 1U;
        root_clean.players.legal_action_mask[2][kActionPass] = 1U;

        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(root_clean, rules, nullptr, nullptr, meta);
        u8 w4[4][37] = {};
        int rem[37];
        std::memcpy(rem, meta.unseen_37, sizeof(rem));
        // Seat 1 is rel=3 (o=2) from Hero=2, acting BEFORE Hero on seat 0's 1m discard.
        // Hand waits on 1m (0) so claim-pass furiten check triggers strictly from public order.
        const int opp1_13[13] = {1, 2, 3, 4, 5, 9, 10, 11, 21, 22, 23, 30, 30};
        for (int t : opp1_13) {
            ++w4[2][t];
            --rem[t];
        }
        for (int z : {0, 1, 3}) {
            int need = meta.zone_sz[z];
            for (int t = 0; t < kTileTypesWithRed && need > 0; ++t) {
                while (rem[t] > 0 && need > 0) {
                    ++w4[z][t];
                    --rem[t];
                    --need;
                }
            }
        }
        if (!belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz)) {
            std::fprintf(stderr, "FAIL[26a]: synthetic Ron world not conserved\n");
            return false;
        }
        u8 w_flat[148];
        std::memcpy(w_flat, w4, 148U);

        State root_dirty = root_clean;
        root_dirty.pending_winners[1] = true;
        root_dirty.pending_rewards[1] = 120.0F;
        root_dirty.pending_rewards[0] = -120.0F;
        root_dirty.players.has_yaku[1][0] = true;
        root_dirty.players.fan[1][0] = 6;
        root_dirty.players.fu[1][0] = 40;
        root_dirty.players.legal_action_mask[1][kActionRon] = 1U;

        State s_clean = root_clean;
        State s_dirty = root_dirty;
        if (!inject_world_into_state_cpu(tb, rules, s_clean, 2, w_flat, 0x26A001ULL, false) ||
            !inject_world_into_state_cpu(tb, rules, s_dirty, 2, w_flat, 0x26A001ULL, false)) {
            std::fprintf(stderr, "FAIL[26a]: inject_world_into_state_cpu failed\n");
            return false;
        }
        for (int p = 0; p < kPlayers; ++p) {
            if (s_dirty.pending_winners[p] || s_dirty.pending_rewards[p] != 0.0F) {
                std::fprintf(stderr, "FAIL[26a]: pending_winners/rewards not scrubbed p=%d\n", p);
                return false;
            }
        }
        if (std::memcmp(&s_clean, &s_dirty, sizeof(State)) != 0 ||
            !s_dirty.players.furiten_by_pass[1] ||
            s_dirty.players.legal_action_mask[1][kActionRon] != 0U) {
            std::fprintf(stderr, "FAIL[26a]: dirty pending_winners leaked into injected State\n");
            return false;
        }

        const State roots2[2] = {root_clean, root_dirty};
        u8 w2[2 * 148];
        std::memcpy(w2, w_flat, 148U);
        std::memcpy(w2 + 148U, w_flat, 148U);
        const u8 v2[2] = {1U, 1U};
        const WorldPhysicsBatchResult phys =
            compute_world_physics_batch(sp, roots2, 2, w2, 1, v2, rules);
        if (std::memcmp(phys.phys_u32.ptr, phys.phys_u32.ptr + 12U, 12U * sizeof(u32)) != 0 ||
            (phys.phys_u32.ptr[8U + 2U] & (1U << 5U)) == 0U) {
            std::fprintf(
                stderr,
                "FAIL[26a]: compute_world_physics_batch leaked pending_winners "
                "(clean_w2=0x%08x dirty_w2=0x%08x)\n",
                phys.phys_u32.ptr[10U],
                phys.phys_u32.ptr[22U]
            );
            return false;
        }

        // 13D P2-5: 4-kan abortive draw blocks opponent Pon/OpenKan/Chi on Ron prompt.
        State s_4k{};
        reset_state(s_4k);
        s_4k.current_player = 1;
        s_4k.round.last_player = 3;
        s_4k.round.target = 8;  // 9m
        s_4k.round.next_deck_ix = kFirstDrawIndex - 20;
        s_4k.round.dora_indicators[0] = 31;
        s_4k.players.melds[0][0] = meld_make(kTileTypesWithRed + 29, 29, 0);
        s_4k.players.melds[0][1] = meld_make(kTileTypesWithRed + 30, 30, 0);
        s_4k.players.meld_counts[0] = 2;
        s_4k.players.n_kan[0] = 2;
        s_4k.players.melds[3][0] = meld_make(kTileTypesWithRed + 32, 32, 0);
        s_4k.players.melds[3][1] = meld_make(kTileTypesWithRed + 33, 33, 0);
        s_4k.players.meld_counts[3] = 2;
        s_4k.players.n_kan[3] = 2;
        s_4k.players.river[3][0] = river_pack_discard(8, false, false);
        s_4k.players.discard_counts[3] = 1;
        i8 h_4k[kTileTypesWithRed] = {};
        const int h4k13[13] = {0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 27, 27, 28};
        for (int t : h4k13) {
            ++h_4k[t];
        }
        set_player_hand(s_4k.players, 1, h_4k);
        s_4k.legal_action_mask[kActionRon] = 1U;
        s_4k.legal_action_mask[kActionPass] = 1U;
        s_4k.players.legal_action_mask[1][kActionRon] = 1U;
        s_4k.players.legal_action_mask[1][kActionPass] = 1U;
        belief_detail::BeliefGameMeta meta_4k{};
        belief_detail::build_belief_game_meta(s_4k, rules, nullptr, nullptr, meta_4k);
        u8 w4k[4][37] = {};
        int rem4k[37];
        std::memcpy(rem4k, meta_4k.unseen_37, sizeof(rem4k));
        // Seat 2 (o=0) gets 9m,9m (Pon candidate); Seat 0 (o=2, left_p) gets 7m,8m (Chi candidate).
        w4k[0][8] = 2U;
        rem4k[8] -= 2;
        w4k[2][6] = 1U;
        w4k[2][7] = 1U;
        --rem4k[6];
        --rem4k[7];
        for (int z = 0; z < 4; ++z) {
            int cur = 0;
            for (int t = 0; t < 37; ++t) {
                cur += static_cast<int>(w4k[z][t]);
            }
            int need = meta_4k.zone_sz[z] - cur;
            for (int t = 0; t < kTileTypesWithRed && need > 0; ++t) {
                while (rem4k[t] > 0 && need > 0) {
                    ++w4k[z][t];
                    --rem4k[t];
                    --need;
                }
            }
        }
        u8 w4k_flat[148];
        std::memcpy(w4k_flat, w4k, 148U);
        if (!mahcu::is_four_kan_draw(s_4k) ||
            !inject_world_into_state_cpu(tb, rules, s_4k, 1, w4k_flat, 0x26A444ULL, false)) {
            std::fprintf(stderr, "FAIL[26a-4k]: 4-kan setup or inject failed\n");
            return false;
        }
        if (s_4k.players.legal_action_mask[2][kActionPon] != 0U ||
            s_4k.players.legal_action_mask[2][kActionOpenKan] != 0U ||
            s_4k.players.legal_action_mask[0][kActionChiL] != 0U ||
            s_4k.players.legal_action_mask[0][kActionChiM] != 0U ||
            s_4k.players.legal_action_mask[0][kActionChiR] != 0U) {
            std::fprintf(stderr, "FAIL[26a-4k]: 4-kan draw leaked Pon/OpenKan/Chi claims\n");
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
