#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_wave7_gumbel_and_temporary_furiten(const Tables& tb, const RuleConfig& rules, int K) {
    // Part 23b: Gumbel-perturbed repair_riichi_world_swar & refine_non_riichi_shanten_swar.
    // Controlled 1-shanten hand with multiple clean non-furiten 1-swap tenpai completions so
    // deterministic argmax would collapse to 1 wait mask, whereas Gumbel produces rich diversity.
    {
        u8 w4_base[4][37] = {};
        // Opp 0 (13 tiles, 1-shanten): 123m + 456p + 789s + South x2 + 5m + 5s (using red 5m=34).
        const int h13[13] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 28, 28, 34, 22};
        for (int t : h13) {
            ++w4_base[0][t];
        }
        // Wall holds tiles completing multiple distinct waits around 5m and 5s (plus red 5s=36).
        const int wall_tiles[12] = {2, 3, 4, 5, 6, 20, 21, 36, 23, 24, 31, 32};
        for (int t : wall_tiles) {
            ++w4_base[3][t];
        }
        int unseen[37] = {};
        int zsz[4] = {};
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                unseen[t] += static_cast<int>(w4_base[z][t]);
                zsz[z] += static_cast<int>(w4_base[z][t]);
            }
        }
        float b1_r[4 * 37];
        float b2_r[3 * 34];
        std::fill_n(b1_r, 4 * 37, 0.08F);
        std::fill_n(b2_r, 3 * 34, 0.02F);
        b1_r[3] = 0.24F;
        b1_r[5] = 0.21F;
        b1_r[21] = 0.20F;
        b1_r[23] = 0.18F;
        b1_r[4] = 0.16F;
        b1_r[36] = 0.16F;
        b2_r[2] = 0.34F;
        b2_r[5] = 0.34F;
        b2_r[3] = 0.28F;
        b2_r[6] = 0.28F;
        b2_r[20] = 0.26F;
        b2_r[23] = 0.26F;
        b2_r[21] = 0.22F;
        b2_r[24] = 0.22F;
        b2_r[4] = 0.20F;
        b2_r[22] = 0.20F;

        const u64 genb0[3] = {0ULL, 0ULL, 0ULL};
        std::vector<u64> uniq_riichi_masks;
        for (int kw = 0; kw < K; ++kw) {
            u8 w4[4][37];
            u8 w4_dup[4][37];
            std::memcpy(w4, w4_base, sizeof(w4));
            std::memcpy(w4_dup, w4_base, sizeof(w4_dup));
            const bool ok1 = belief_detail::repair_riichi_world_swar(
                tb,
                w4,
                1,
                genb0,
                0x23B111ULL,
                kw,
                b1_r,
                b2_r
            );
            const bool ok2 = belief_detail::repair_riichi_world_swar(
                tb,
                w4_dup,
                1,
                genb0,
                0x23B111ULL,
                kw,
                b1_r,
                b2_r
            );
            if (!ok1 || !ok2 || std::memcmp(w4, w4_dup, sizeof(w4)) != 0 ||
                !belief_detail::check_world_conserved(w4, unseen, zsz)) {
                std::fprintf(stderr, "FAIL[23b]: Gumbel repair_riichi failed kw=%d\n", kw);
                return false;
            }
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w4[0]);
            if (cw == 0ULL) {
                std::fprintf(stderr, "FAIL[23b]: Gumbel repair_riichi non-tenpai kw=%d\n", kw);
                return false;
            }
            if (std::find(uniq_riichi_masks.begin(), uniq_riichi_masks.end(), cw) ==
                uniq_riichi_masks.end()) {
                uniq_riichi_masks.push_back(cw);
            }
        }
        if (uniq_riichi_masks.size() < 4U) {
            std::fprintf(
                stderr,
                "FAIL[23b]: Gumbel repair_riichi wait diversity collapsed (uniq=%zu)\n",
                uniq_riichi_masks.size()
            );
            return false;
        }

        // Non-Riichi open-meld refinement diversity + conservation + determinism.
        State st_open{};
        reset_state(st_open);
        st_open.current_player = 0;
        st_open.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st_open.round.seat_wind[p] = static_cast<i8>(p);
        }
        st_open.players.melds[1][0] = meld_make(kActionPon, 31, 1);  // Open Haku Pon => Yakuhai!
        st_open.players.meld_counts[1] = 1;
        st_open.players.is_hand_concealed[1] = false;
        st_open.players.riichi[1] = false;

        belief_detail::BeliefGameMeta meta_nr{};
        meta_nr.riichi_mask = 0;
        meta_nr.opp_melds[0] = 1;
        meta_nr.opp_disc_cnt[0] = 12;
        meta_nr.genb[0] = 0ULL;

        u8 w4_nr_base[4][37] = {};
        // Opp 0 (10 tiles + Pon Haku, 1-shanten): 123m + 456p + South x2 + red 5m(34) + 5s(22).
        const int h10[10] = {0, 1, 2, 12, 13, 14, 28, 28, 34, 22};
        for (int t : h10) {
            ++w4_nr_base[0][t];
        }
        for (int t : wall_tiles) {
            ++w4_nr_base[3][t];
        }
        int nr_unseen[37] = {};
        int nr_zsz[4] = {};
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                nr_unseen[t] += static_cast<int>(w4_nr_base[z][t]);
                nr_zsz[z] += static_cast<int>(w4_nr_base[z][t]);
            }
        }
        std::vector<u64> uniq_nr_masks;
        for (int kw = 0; kw < K; ++kw) {
            u8 w4[4][37];
            u8 w4_dup[4][37];
            std::memcpy(w4, w4_nr_base, sizeof(w4));
            std::memcpy(w4_dup, w4_nr_base, sizeof(w4_dup));
            belief_detail::refine_non_riichi_shanten_swar(
                tb,
                w4,
                meta_nr,
                b1_r,
                b2_r,
                0x23B222ULL,
                kw,
                false,
                0.0F,
                &st_open,
                &rules
            );
            belief_detail::refine_non_riichi_shanten_swar(
                tb,
                w4_dup,
                meta_nr,
                b1_r,
                b2_r,
                0x23B222ULL,
                kw,
                false,
                0.0F,
                &st_open,
                &rules
            );
            if (std::memcmp(w4, w4_dup, sizeof(w4)) != 0 ||
                !belief_detail::check_world_conserved(w4, nr_unseen, nr_zsz)) {
                std::fprintf(stderr, "FAIL[23b]: Gumbel refine_non_riichi failed kw=%d\n", kw);
                return false;
            }
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w4[0]);
            if (cw != 0ULL &&
                std::find(uniq_nr_masks.begin(), uniq_nr_masks.end(), cw) == uniq_nr_masks.end()) {
                uniq_nr_masks.push_back(cw);
            }
        }
        if (uniq_nr_masks.size() < 3U) {
            std::fprintf(
                stderr,
                "FAIL[23b]: Gumbel refine_non_riichi wait diversity collapsed (uniq=%zu)\n",
                uniq_nr_masks.size()
            );
            return false;
        }
    }

    // Part 23c: Non-Riichi same-cycle temporary furiten in inject_world_into_state_cpu
    // AND bit-exact fast-path parity in build_fast_priv_extra_root_ctx.
    {
        State st{};
        reset_state(st);
        std::fill_n(st.round.deck, kPhysicalTiles, static_cast<i8>(-1));
        st.current_player = 0;
        st.round.dealer = 0;
        st.round.round = 0;
        st.round.target = -1;
        st.round.dora_indicators[0] = 27;
        for (int p = 0; p < 4; ++p) {
            st.round.seat_wind[p] = static_cast<i8>(p);
            st.players.riichi[p] = false;
            st.players.riichi_declared[p] = false;
            st.players.is_hand_concealed[p] = true;
        }
        // History: Seat 1 discards 1m(0), Seat 2 discards red 5m(34 -> face 4), Seat 3 discards 7p(15).
        st.players.river[1][0] = river_pack_discard(0, false, false);
        st.players.discard_counts[1] = 1;
        st.players.river[2][0] = river_pack_discard(34, false, false);
        st.players.discard_counts[2] = 1;
        st.players.river[3][0] = river_pack_discard(15, false, false);
        st.players.discard_counts[3] = 1;
        st.round.action_history[0][0] = 1;
        st.round.action_history[1][0] = 0;
        st.round.action_history[2][0] = 0;
        st.round.action_history[0][1] = 2;
        st.round.action_history[1][1] = 34;
        st.round.action_history[2][1] = 0;
        st.round.action_history[0][2] = 3;
        st.round.action_history[1][2] = 15;
        st.round.action_history[2][2] = 0;
        st.round.round_step = 3;

        u8 w4[4 * 37] = {};
        // Opp 1 (zone 0): 123p 456p 789s 28z*2 + 34m -> waits 2m/5m (passed Seat 2's red 5m -> temp furiten!).
        for (int t : {9, 10, 11, 12, 13, 14, 24, 25, 26, 28, 28, 2, 3}) {
            ++w4[0 * 37 + t];
        }
        // Opp 2 (zone 1): 123m 456m 789s 29z*2 + 56p -> waits 4p/7p (passed Seat 3's 7p -> temp furiten!).
        for (int t : {0, 1, 2, 3, 4, 5, 24, 25, 26, 29, 29, 13, 14}) {
            ++w4[1 * 37 + t];
        }
        // Opp 3 (zone 2): 123s 456s 789m 30z*2 + 34m -> waits 2m/5m (discarded 7p AFTER Seat 2's 5m -> cleared!).
        for (int t : {18, 19, 20, 21, 22, 23, 6, 7, 8, 30, 30, 2, 3}) {
            ++w4[2 * 37 + t];
        }
        w4[3 * 37 + 31] = 4U;

        State st_inj = st;
        (void)inject_world_into_state_cpu(tb, rules, st_inj, 0, w4, 0x23C111ULL, false);
        if (st_inj.players.furiten_by_discard[1] || !st_inj.players.furiten_by_pass[1] ||
            st_inj.players.furiten_by_discard[2] || !st_inj.players.furiten_by_pass[2] ||
            st_inj.players.furiten_by_discard[3] || st_inj.players.furiten_by_pass[3]) {
            std::fprintf(
                stderr,
                "FAIL[23c]: normal-turn non-Riichi temp furiten mismatch "
                "pass=[%d,%d,%d] disc=[%d,%d,%d]\n",
                st_inj.players.furiten_by_pass[1] ? 1 : 0,
                st_inj.players.furiten_by_pass[2] ? 1 : 0,
                st_inj.players.furiten_by_pass[3] ? 1 : 0,
                st_inj.players.furiten_by_discard[1] ? 1 : 0,
                st_inj.players.furiten_by_discard[2] ? 1 : 0,
                st_inj.players.furiten_by_discard[3] ? 1 : 0
            );
            return false;
        }

        // Fast priv_extra path must stay 100% bit-exact with inject_world_into_state_cpu +
        // encode_priv_extra_v72 on non-Riichi temporary furiten states.
        belief_detail::FastPrivExtraRootCtx fctx{};
        belief_detail::build_fast_priv_extra_root_ctx(st, rules, fctx);
        u16 priv_fast[kTpuTokenCountV72 * kTpuPrivExtraColsV72] = {};
        u16 priv_ref[kTpuTokenCountV72 * kTpuPrivExtraColsV72] = {};
        belief_detail::encode_priv_extra_from_world_fast(tb, rules, st, fctx, w4, priv_fast);
        encode_priv_extra_v72(tb, st_inj, priv_ref, nullptr, nullptr, nullptr, &rules, true);
        if (std::memcmp(priv_fast, priv_ref, sizeof(priv_fast)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[23c]: encode_priv_extra_from_world_fast drifted on non-Riichi temp furiten\n"
            );
            return false;
        }

        // Live claim window: Seat 2 (last_player) just discarded 5m (face 4) at step 1, and
        // Hero (seat 0) is deciding kActionRon:
        //   - Seat 3 (between Seat 2 and Hero 0) already passed 5m -> furiten_by_pass[3] == true!
        //   - Seat 1 (after Hero 0, ron_open == true) has Tanyao waiting on 5m and has NOT acted
        //     on 5m yet -> furiten_by_pass[1] == false and legal_action_mask[1][kActionRon] == 1!
        //   - Seat 2 (discarder of 5m) just discarded -> furiten_by_pass[2] == false even though
        //     Seat 1 discarded 7p (Seat 2's wait) at step 0 BEFORE Seat 2's discard at step 1!
        State st_claim{};
        reset_state(st_claim);
        std::fill_n(st_claim.round.deck, kPhysicalTiles, static_cast<i8>(-1));
        st_claim.current_player = 0;
        st_claim.round.dealer = 0;
        st_claim.round.round = 0;
        st_claim.round.target = 4;
        st_claim.round.last_player = 2;
        st_claim.round.kan_declared = false;
        st_claim.legal_action_mask[kActionRon] = 1U;
        st_claim.round.dora_indicators[0] = 27;
        for (int p = 0; p < 4; ++p) {
            st_claim.round.seat_wind[p] = static_cast<i8>(p);
            st_claim.players.is_hand_concealed[p] = true;
        }
        st_claim.players.river[1][0] = river_pack_discard(15, false, false);  // 7p
        st_claim.players.discard_counts[1] = 1;
        st_claim.players.river[2][0] = river_pack_discard(4, false, false);  // 5m (live target)
        st_claim.players.discard_counts[2] = 1;
        st_claim.round.action_history[0][0] = 1;
        st_claim.round.action_history[1][0] = 15;
        st_claim.round.action_history[2][0] = 0;
        st_claim.round.action_history[0][1] = 2;
        st_claim.round.action_history[1][1] = 4;
        st_claim.round.action_history[2][1] = 0;
        st_claim.round.round_step = 2;

        u8 w4_c[4 * 37] = {};
        // Opp 1 (zone 0): closed Tanyao waiting 2m/5m (234p 456p 678s 33s + 34m).
        for (int t : {10, 11, 12, 12, 13, 14, 23, 24, 25, 20, 20, 2, 3}) {
            ++w4_c[0 * 37 + t];
        }
        // Opp 2 (zone 1, discarder): waiting 4p/7p (Seat 1 discarded 7p BEFORE Seat 2's turn -> cleared!).
        for (int t : {0, 1, 2, 3, 4, 5, 24, 25, 26, 29, 29, 13, 14}) {
            ++w4_c[1 * 37 + t];
        }
        // Opp 3 (zone 2, already passed 5m): waiting 2m/5m.
        for (int t : {18, 19, 20, 21, 22, 23, 6, 7, 8, 30, 30, 2, 3}) {
            ++w4_c[2 * 37 + t];
        }
        w4_c[3 * 37 + 31] = 4U;

        (void)inject_world_into_state_cpu(tb, rules, st_claim, 0, w4_c, 0x23C222ULL, false);
        if (st_claim.players.furiten_by_pass[1] ||
            st_claim.players.legal_action_mask[1][kActionRon] == 0U ||
            st_claim.players.furiten_by_pass[2] || !st_claim.players.furiten_by_pass[3]) {
            std::fprintf(
                stderr,
                "FAIL[23c]: live-claim non-Riichi temp furiten mismatch "
                "pass=[%d,%d,%d] ron1=%u\n",
                st_claim.players.furiten_by_pass[1] ? 1 : 0,
                st_claim.players.furiten_by_pass[2] ? 1 : 0,
                st_claim.players.furiten_by_pass[3] ? 1 : 0,
                static_cast<unsigned>(st_claim.players.legal_action_mask[1][kActionRon])
            );
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
