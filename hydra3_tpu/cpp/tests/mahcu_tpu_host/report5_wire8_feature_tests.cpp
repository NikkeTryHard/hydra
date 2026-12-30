#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_report5_wire8_features(
    const Tables& tbl34,
    const RuleConfig& rules34,
    const V72EncodeMeta& meta34,
    std::vector<State>& live_v8_states,
    int v6_v8_mm,
    int v8_ext_nonzero
) {
    (void)tbl34;
    (void)rules34;
    (void)meta34;
    (void)live_v8_states;
    (void)v6_v8_mm;
    (void)v8_ext_nonzero;
    return [&]() -> int {
        // (c) Breakthrough A unit check: 4th-place 20,000 vs 3rd-place 27,000 3,900-pt Ron
        // proves X_{d, third} > X_{d, first} (escaping 4th vs staying 4th).
        State st_a{};
        reset_state(st_a);
        st_a.current_player = 0;
        st_a.round.dealer = 1;
        st_a.round.round = 7;
        st_a.round.round_limit = 8;
        st_a.round.honba = 0;
        st_a.round.kyotaku = 0;
        for (int p = 0; p < kPlayers; ++p) {
            st_a.round.init_wind[p] = static_cast<i8>(p);
            st_a.players.is_hand_concealed[p] = 1;
        }
        calc_wind(1, st_a.round.seat_wind);
        st_a.round.score[0] = 200;  // Hero: 20,000 (4th)
        st_a.round.score[1] = 270;  // Shimo (o=0): 27,000 (3rd)
        st_a.round.score[2] = 290;  // Toimen (o=1): 29,000 (2nd)
        st_a.round.score[3] = 340;  // Kami (o=2): 34,000 (1st)
        st_a.round.next_deck_ix = kDeadWallTiles + 32;
        st_a.round.last_deck_ix = kDeadWallTiles;
        st_a.round.target = -1;
        st_a.round.last_draw = 26;
        st_a.round.dora_indicators[0] = 0;  // 1m -> 2m (1) is dora
        // 234m 567p 678p 34s 66s + 9s -> discard 9s(26): waits 2s(19)/5s(22) are both strictly
        // Pinfu+Tanyao+1dora = 3 han 30 fu = 3900 (no Sanshoku on 2s).
        const std::vector<int> hand_a = {1, 2, 3, 13, 14, 15, 14, 15, 16, 20, 21, 23, 23, 26};
        t34_set_hand_tiles(st_a, 0, hand_a);
        for (const int t : hand_a) {
            st_a.legal_action_mask[t] = 1U;
            st_a.players.legal_action_mask[0][t] = 1U;
        }
        for (int ix = 0; ix < kPhysicalTiles; ++ix) {
            st_a.round.deck[ix] = static_cast<i8>(ix % 34);
        }
        std::vector<u16> tok_a(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_a(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        encode_v8_ext16_tokens(tbl34, st_a, rules34, meta34, false, tok_a.data(), ext_a.data());
        const float x_third = v72_detail::bf16_bits_to_float(ext_a[26 * kTpuV8ExtWidth + 0]);
        const float x_second = v72_detail::bf16_bits_to_float(ext_a[26 * kTpuV8ExtWidth + 1]);
        const float x_first = v72_detail::bf16_bits_to_float(ext_a[26 * kTpuV8ExtWidth + 2]);
        if (!(x_third > 0.30F && x_second == 0.0F && x_first == 0.0F && x_third > x_first)) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34c Breakthrough A payer-conditioned check failed: "
                "x_third=%.4f x_second=%.4f x_first=%.4f\n",
                static_cast<double>(x_third),
                static_cast<double>(x_second),
                static_cast<double>(x_first)
            );
            return 1;
        }
        // Also check Riichi-only tenpai (no Dama yaku) gets non-zero eff_ron_rank_gain_rel via
        // Riichi fallback while dama_ron_rank_gain_rel stays 0.
        {
            State st_ar = st_a;
            // 123m 234p 678p 34s 99s + 9p -> discard 9p(17): kanchan/ryanmen? 123m 234p 678p
            // 13s 99s (no pinfu, no tanyao, no yakuhai) waiting on 2s(19) with 2 dora (2m=1?
            // Use 2p=10 dora ind 1p=9 -> 2p is dora, plus 6p? 2 han Riichi+dora=2000? Use
            // 2 dora on 2p+2p or 3 han Riichi+2dora=3900: ind 1p(9) & 1p(9) -> 2 dora on 2p).
            st_ar.round.dora_indicators[0] = 9;
            st_ar.round.dora_indicators[1] = 9;
            st_ar.round.n_kan_doras = 1;
            const std::vector<int> hand_ar = {0, 1, 2, 10, 11, 12, 14, 15, 16, 18, 20, 26, 26, 17};
            t34_set_hand_tiles(st_ar, 0, hand_ar);
            std::memset(st_ar.legal_action_mask, 0, sizeof(st_ar.legal_action_mask));
            std::memset(st_ar.players.legal_action_mask[0], 0, kMaxActions);
            for (const int t : hand_ar) {
                st_ar.legal_action_mask[t] = 1U;
                st_ar.players.legal_action_mask[0][t] = 1U;
            }
            std::vector<u16> tok_ar(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            std::vector<u16> ext_ar(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
            encode_v8_ext16_tokens(
                tbl34,
                st_ar,
                rules34,
                meta34,
                false,
                tok_ar.data(),
                ext_ar.data()
            );
            const float xr_third = v72_detail::bf16_bits_to_float(ext_ar[17 * kTpuV8ExtWidth + 0]);
            const float xr_first = v72_detail::bf16_bits_to_float(ext_ar[17 * kTpuV8ExtWidth + 2]);
            const float dama_avg =
                v72_detail::bf16_bits_to_float(tok_ar[17 * kTpuTokenWidthV72 + 115]);
            if (!(dama_avg == 0.0F && xr_third > 0.30F && xr_first == 0.0F)) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 34c Riichi-only Breakthrough A fallback failed: "
                    "dama_avg=%.4f xr_third=%.4f xr_first=%.4f\n",
                    static_cast<double>(dama_avg),
                    static_cast<double>(xr_third),
                    static_cast<double>(xr_first)
                );
                return 1;
            }
        }

        // (d) Breakthrough B unit check: equal-efficiency Chi-L vs Chi-R tie on 4m(3) where
        // Chi-L optimal discard is genbutsu 2m(1) (S_1=1.0, R_1=0.0) while Chi-R optimal discard
        // is musuji 6m(5) (S_3=0.0, R_3=0.15 > R_1), and un-unioned cols 13 vs 15 distinguish them.
        State st_b{};
        reset_state(st_b);
        st_b.current_player = 0;
        st_b.round.dealer = 0;
        st_b.round.last_player = 3;
        st_b.round.target = 3;  // 4m discarded by Kamicha (seat 3)
        st_b.round.dora_indicators[0] = 27;
        st_b.round.next_deck_ix = kDeadWallTiles + 40;
        st_b.round.last_deck_ix = kDeadWallTiles;
        for (int p = 0; p < kPlayers; ++p) {
            st_b.round.init_wind[p] = static_cast<i8>(p);
            st_b.players.is_hand_concealed[p] = 1;
        }
        calc_wind(0, st_b.round.seat_wind);
        // Toimen (seat 2, o=1) is in Riichi with 2m(1) in river -> 2m is genbutsu, 6m is musuji.
        st_b.players.riichi[2] = 1;
        st_b.players.river[2][0] = river_pack_discard(1, false, true);
        st_b.players.discard_counts[2] = 1;
        // Shimo (seat 1, not threatening) discarded 2m(1), 6m(5), 6m(5) so seen[2m]==2 and
        // seen[6m]==2 -> after Chi-L(456m) throwing 2m(1) uniquely maximizes ukeire (3m tanki=3
        // vs 2m tanki=1), and after Chi-R(234m) throwing 6m(5) uniquely maximizes ukeire (5m=3).
        st_b.players.river[1][0] = river_pack_discard(1, false, false);
        st_b.players.river[1][1] = river_pack_discard(5, false, false);
        st_b.players.river[1][2] = river_pack_discard(5, false, false);
        st_b.players.discard_counts[1] = 3;
        // Kamicha (seat 3) discarded target 4m(3).
        st_b.players.river[3][0] = river_pack_discard(3, false, false);
        st_b.players.discard_counts[3] = 1;
        // 2m 3m 5m 6m + 234p + 234s + 678s (Tanyao, 13 tiles; all 3 closed melds are sequences
        // so neither orientation breaks a triplet -> strict 2m vs 6m tie on ClaimSlotKeyV72).
        const std::vector<int> hand_b = {1, 2, 4, 5, 10, 11, 12, 19, 20, 21, 23, 24, 25};
        t34_set_hand_tiles(st_b, 0, hand_b);
        st_b.legal_action_mask[kActionChiL] = 1U;
        st_b.legal_action_mask[kActionChiR] = 1U;
        st_b.legal_action_mask[kActionPass] = 1U;
        st_b.players.legal_action_mask[0][kActionChiL] = 1U;
        st_b.players.legal_action_mask[0][kActionChiR] = 1U;
        st_b.players.legal_action_mask[0][kActionPass] = 1U;
        for (int ix = 0; ix < kPhysicalTiles; ++ix) {
            st_b.round.deck[ix] = static_cast<i8>(ix % 34);
        }
        std::vector<u16> tok_b(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_b(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        encode_v8_ext16_tokens(tbl34, st_b, rules34, meta34, false, tok_b.data(), ext_b.data());
        const float s_chil = v72_detail::bf16_bits_to_float(ext_b[34 * kTpuV8ExtWidth + 1]);
        const float s_chir = v72_detail::bf16_bits_to_float(ext_b[34 * kTpuV8ExtWidth + 3]);
        const float r_chil = v72_detail::bf16_bits_to_float(ext_b[34 * kTpuV8ExtWidth + 5]);
        const float r_chir = v72_detail::bf16_bits_to_float(ext_b[34 * kTpuV8ExtWidth + 7]);
        const u16 bf1_34 = token_wire_detail::float_to_bfloat16_bits(1.0F);
        // Verify legacy v6 unioned col 124 has BOTH 2m(1) and 6m(5) set, while v8 un-unioned
        // cols 13 (Chi-L) and 15 (Chi-R) separate them cleanly AND S_1 > S_3, R_1 < R_3!
        if (tok_b[1 * kTpuTokenWidthV72 + 124] != bf1_34 ||
            tok_b[5 * kTpuTokenWidthV72 + 124] != bf1_34 ||
            ext_b[1 * kTpuV8ExtWidth + 13] != bf1_34 || ext_b[5 * kTpuV8ExtWidth + 13] != 0U ||
            ext_b[5 * kTpuV8ExtWidth + 15] != bf1_34 || ext_b[1 * kTpuV8ExtWidth + 15] != 0U ||
            !(s_chil > 0.99F && s_chir == 0.0F && r_chil == 0.0F && r_chir > 0.10F)) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34d Breakthrough B Chi-L vs Chi-R risk check failed: "
                "s_chil=%.3f s_chir=%.3f r_chil=%.3f r_chir=%.3f\n",
                static_cast<double>(s_chil),
                static_cast<double>(s_chir),
                static_cast<double>(r_chil),
                static_cast<double>(r_chir)
            );
            return 1;
        }

        // (e) Breakthrough C unit check: singleton safe exit D_J(safe) > 0, D_J(other) == 0;
        // pair of safe exits D_J(safe) == 0; retained exact-genbutsu count matches.
        State st_c1{};
        reset_state(st_c1);
        st_c1.current_player = 0;
        st_c1.round.dealer = 0;
        st_c1.round.next_deck_ix = kDeadWallTiles + 36;
        st_c1.round.last_deck_ix = kDeadWallTiles;
        st_c1.round.target = -1;
        st_c1.round.last_draw = 0;
        st_c1.round.dora_indicators[0] = 27;
        for (int p = 0; p < kPlayers; ++p) {
            st_c1.round.init_wind[p] = static_cast<i8>(p);
            st_c1.players.is_hand_concealed[p] = 1;
        }
        calc_wind(0, st_c1.round.seat_wind);
        // Shimo (seat 1, o=0, J=1) in Riichi with 1m(0) in river (genbutsu); avoid 4m(3) suji.
        st_c1.players.riichi[1] = 1;
        st_c1.players.river[1][0] = river_pack_discard(0, false, true);
        st_c1.players.discard_counts[1] = 1;
        const std::vector<int> hand_c1 = {0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15};
        t34_set_hand_tiles(st_c1, 0, hand_c1);
        for (const int t : hand_c1) {
            st_c1.legal_action_mask[t] = 1U;
            st_c1.players.legal_action_mask[0][t] = 1U;
        }
        for (int ix = 0; ix < kPhysicalTiles; ++ix) {
            st_c1.round.deck[ix] = static_cast<i8>(ix % 34);
        }
        std::vector<u16> tok_c1(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_c1(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        encode_v8_ext16_tokens(tbl34, st_c1, rules34, meta34, false, tok_c1.data(), ext_c1.data());
        const float d1_safe = v72_detail::bf16_bits_to_float(ext_c1[0 * kTpuV8ExtWidth + 3]);
        const float d1_other = v72_detail::bf16_bits_to_float(ext_c1[1 * kTpuV8ExtWidth + 3]);
        const float g_safe1 = v72_detail::bf16_bits_to_float(ext_c1[0 * kTpuV8ExtWidth + 10]);
        const float g_other1 = v72_detail::bf16_bits_to_float(ext_c1[1 * kTpuV8ExtWidth + 10]);
        const float min1_j1 = v72_detail::bf16_bits_to_float(ext_c1[34 * kTpuV8ExtWidth + 8]);
        const float min1_act = v72_detail::bf16_bits_to_float(ext_c1[34 * kTpuV8ExtWidth + 15]);

        State st_c2 = st_c1;
        const std::vector<int> hand_c2 = {0, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14};
        t34_set_hand_tiles(st_c2, 0, hand_c2);
        std::memset(st_c2.legal_action_mask, 0, sizeof(st_c2.legal_action_mask));
        std::memset(st_c2.players.legal_action_mask[0], 0, kMaxActions);
        for (const int t : hand_c2) {
            st_c2.legal_action_mask[t] = 1U;
            st_c2.players.legal_action_mask[0][t] = 1U;
        }
        std::vector<u16> tok_c2(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_c2(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        encode_v8_ext16_tokens(tbl34, st_c2, rules34, meta34, false, tok_c2.data(), ext_c2.data());
        const float d1_pair = v72_detail::bf16_bits_to_float(ext_c2[0 * kTpuV8ExtWidth + 3]);
        const float g_safe2 = v72_detail::bf16_bits_to_float(ext_c2[0 * kTpuV8ExtWidth + 10]);
        const float g_other2 = v72_detail::bf16_bits_to_float(ext_c2[1 * kTpuV8ExtWidth + 10]);
        if (!(d1_safe > 0.99F && d1_other == 0.0F && g_safe1 == 0.0F && g_other1 > 0.05F &&
              min1_j1 == 0.0F && min1_act == 0.0F && d1_pair == 0.0F && g_safe2 > 0.05F &&
              g_other2 > g_safe2)) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34e Breakthrough C reversibility check failed: "
                "d1_safe=%.3f d1_other=%.3f d1_pair=%.3f g1=(%.3f,%.3f) g2=(%.3f,%.3f)\n",
                static_cast<double>(d1_safe),
                static_cast<double>(d1_other),
                static_cast<double>(d1_pair),
                static_cast<double>(g_safe1),
                static_cast<double>(g_other1),
                static_cast<double>(g_safe2),
                static_cast<double>(g_other2)
            );
            return 1;
        }

        // (f) Gate(a) Public-View & Hidden-State Zero-Leak + Gate(c) S_3 6-Perm Equivariance on v8.
        live_v8_states.push_back(st_a);
        live_v8_states.push_back(st_b);
        live_v8_states.push_back(st_c1);
        live_v8_states.push_back(st_c2);

        static constexpr int kS3Perms34[6][3] = {
            {0, 1, 2},
            {1, 0, 2},
            {0, 2, 1},
            {2, 1, 0},
            {1, 2, 0},
            {2, 0, 1},
        };
        int v8_pub_leaks = 0;
        int v8_hidden_leaks = 0;
        int v8_s3_checked = 0;
        int v8_s3_errs = 0;
        std::vector<u16> tok_0(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_0(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        std::vector<u16> tok_mut(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_mut(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);
        std::vector<u16> tok_p(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> ext_p(static_cast<std::size_t>(kTpuTokExtFloatsV8), 0U);

        for (std::size_t si = 0; si < live_v8_states.size(); ++si) {
            const State& st = live_v8_states[si];
            // Public-view zero-leak check (fill ext_mut with non-zero sentinel before call).
            std::fill(ext_mut.begin(), ext_mut.end(), static_cast<u16>(0x3F80U));
            encode_v8_ext16_tokens(
                tbl34,
                st,
                rules34,
                meta34,
                true,
                tok_mut.data(),
                ext_mut.data()
            );
            for (const u16 b : ext_mut) {
                if (b != 0U) {
                    ++v8_pub_leaks;
                }
            }

            // Full actor encode + hidden-state mutation invariance check.
            encode_v8_ext16_tokens(tbl34, st, rules34, meta34, false, tok_0.data(), ext_0.data());
            State st_hid = st;
            const int act_s = static_cast<int>(st_hid.current_player) & 3;
            for (int p = 0; p < kPlayers; ++p) {
                if (p != act_s) {
                    i8 bogus[kTileTypesWithRed] = {};
                    bogus[27] = 4;
                    bogus[28] = 4;
                    bogus[29] = 4;
                    bogus[30] = 1;
                    set_player_hand(st_hid.players, p, bogus);
                }
            }
            for (int ix = 0; ix < kPhysicalTiles; ++ix) {
                st_hid.round.deck[ix] = static_cast<i8>((ix * 7 + 3) % 34);
            }
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                st_hid.round.ura_dora_indicators[d] = static_cast<i8>((d * 5 + 11) % 34);
            }
            encode_v8_ext16_tokens(
                tbl34,
                st_hid,
                rules34,
                meta34,
                false,
                tok_mut.data(),
                ext_mut.data()
            );
            if (ext_0 != ext_mut) {
                ++v8_hidden_leaks;
            }

            // Gate(c) S_3 6-permutation equivariance (skipping Ryuuiisou-restricted states).
            if (!v72_s3_full_perm_allowed(st)) {
                continue;
            }
            ++v8_s3_checked;
            for (int pi = 1; pi < 6; ++pi) {
                const State st_perm = t34_perm_state_full(st, kS3Perms34[pi]);
                encode_v8_ext16_tokens(
                    tbl34,
                    st_perm,
                    rules34,
                    meta34,
                    false,
                    tok_p.data(),
                    ext_p.data()
                );
                for (int r = 0; r < kTpuTokenCountV72; ++r) {
                    const int pr = (r < 27) ? t34_perm_face(r, kS3Perms34[pi]) : r;
                    if (std::memcmp(
                            ext_0.data() + static_cast<std::size_t>(r * kTpuV8ExtWidth),
                            ext_p.data() + static_cast<std::size_t>(pr * kTpuV8ExtWidth),
                            static_cast<std::size_t>(kTpuV8ExtWidth) * sizeof(u16)
                        ) != 0) {
                        ++v8_s3_errs;
                    }
                }
            }
        }

        std::printf(
            "[TEST 34] wire_version=8 (v6_ext16 Breakthroughs A+B+C) OK: "
            "v6_v8_mm=%d v8_ext_nz=%d A=(%.3f>%.3f) B=(S=%.2f/%.2f,R=%.2f/%.2f) "
            "C=(D=%.2f/%.2f/%.2f) pub_leaks=%d hid_leaks=%d s3_checked=%d s3_errs=%d\n",
            v6_v8_mm,
            v8_ext_nonzero,
            static_cast<double>(x_third),
            static_cast<double>(x_first),
            static_cast<double>(s_chil),
            static_cast<double>(s_chir),
            static_cast<double>(r_chil),
            static_cast<double>(r_chir),
            static_cast<double>(d1_safe),
            static_cast<double>(d1_other),
            static_cast<double>(d1_pair),
            v8_pub_leaks,
            v8_hidden_leaks,
            v8_s3_checked,
            v8_s3_errs
        );
        if (v8_pub_leaks != 0 || v8_hidden_leaks != 0 || v8_s3_checked < 128 || v8_s3_errs != 0) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34f Gate(a)/Gate(c) check failed: pub_leaks=%d hid_leaks=%d "
                "s3_checked=%d s3_errs=%d\n",
                v8_pub_leaks,
                v8_hidden_leaks,
                v8_s3_checked,
                v8_s3_errs
            );
            return 1;
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
