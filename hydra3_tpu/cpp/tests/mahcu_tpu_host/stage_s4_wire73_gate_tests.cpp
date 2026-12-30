#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_stage_s4_wire73_gate_g2(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
) {
    (void)tables_dir;
    (void)pool;
    (void)B;
    (void)ref_pub;
    (void)ref_priv;
    return [&]() -> int {
        auto set_hand25 = [](State& s, int p, const std::vector<int>& tiles37) {
            std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
            std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
            for (int t : tiles37) {
                ++s.players.hand_with_red[p][t];
                ++s.players.hand[p][to_tile_type(t)];
            }
        };
        auto bf16_f = [](u16 b) -> float {
            return v72_detail::bf16_bits_to_float(b);
        };
        auto encode_v73_state = [&](const State& s,
                                    bool pub_view,
                                    std::vector<u16>& tok128,
                                    std::vector<u16>& tok_ext,
                                    std::vector<u16>& cand_feat,
                                    std::vector<i8>& desc_bk,
                                    int& out_lc) {
            tok128.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            tok_ext.assign(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
            cand_feat.assign(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
            desc_bk.assign(32U * 16U, 0);
            ShantenOutV71 sh{};
            encode_actor_tokens_v72_fast(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                pub_view,
                tok128.data(),
                &sh
            );
            PublicEventV72 ev96[kMaxEventsV73];
            const int ev_len = encode_public_events_v73(s, ev96);
            i8 d_tmp[kNumActionsV71 * 16];
            const int raw_lc =
                encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
            out_lc = std::min(std::max(raw_lc, 0), 32);
            if (out_lc > 0) {
                std::memcpy(desc_bk.data(), d_tmp, static_cast<std::size_t>(out_lc) * 16U);
            }
            encode_v73_ext_and_cand_feat(
                pool.tables(),
                s,
                pool.rules(),
                pool.meta(),
                sh,
                desc_bk.data(),
                out_lc,
                ev_len,
                pub_view,
                tok_ext.data(),
                cand_feat.data()
            );
        };
        auto find_cand_slot = [](const std::vector<i8>& desc_bk, int lc, int action_id) -> int {
            for (int k = 0; k < lc; ++k) {
                if (static_cast<int>(static_cast<u8>(desc_bk[static_cast<std::size_t>(k) * 16U])) ==
                    action_id) {
                    return k;
                }
            }
            return -1;
        };
        auto ext_at = [&](const std::vector<u16>& ext, int r, int c) -> float {
            return bf16_f(ext[static_cast<std::size_t>(r * kTpuTokExtColsV73 + c)]);
        };
        auto cf_at = [&](const std::vector<u16>& cf, int k, int c) -> float {
            return bf16_f(cf[static_cast<std::size_t>(k * kTpuCandFeatColsV73 + c)]);
        };

        // 25a. wire_v6 invariance + v7 split-BF16 prefix layout + pool rollout finite check
        {
            static_assert(kWireVersionV72 == 6 && kMaxEventsV72 == 72);
            static_assert(kWireVersionV73 == 7 && kMaxEventsV73 == 96);
            static_assert(kTokExtColsV73 == 16 && kCandFeatColsV73 == 16);

            const FlatRawKLayout rk6 = compute_flat_raw_k_layout(4, 64, 6);
            const FlatRawKLayout rk6_def = compute_flat_raw_k_layout(4, 64);
            const FlatRawKLayout rk7 = compute_flat_raw_k_layout(4, 64, 7);
            if (rk6.total_words != rk6_def.total_words ||
                rk6.events_u32.start != rk6_def.events_u32.start ||
                rk7.tok_pub_pad128_u16.end > rk7.priv_extra_u16.start ||
                rk7.priv_extra_u16.end > rk7.tok_ext_u16.start ||
                rk7.tok_ext_u16.end > rk7.cand_feat_u16.start ||
                rk7.cand_feat_u16.end > rk7.events_u32.start ||
                (rk7.events_u32.end - rk7.events_u32.start) < 4U * 64U * 96U) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25a FlatRawKLayout v6/v7 split-BF16 layout invalid!\n"
                );
                return 1;
            }
            const FlatPartLayout fp7 = compute_flat_part_layout(48, 16, 7);
            const FlatPart4Layout fp4_7 = compute_flat_part4_layout(16, 16, 16, 16, 7);
            if (fp7.min_cand_feat_u16.end > fp7.maj_ev_u32.start ||
                fp4_7.cand_feat_u16[3].end > fp4_7.ev_u32[0].start) {
                std::fprintf(stderr, "FAIL: TEST 25a FlatPart/FlatPart4 v7 BF16 prefix invalid!\n");
                return 1;
            }

            constexpr int BV = 64;
            MahCuTpuPool p6(tables_dir, BV, 2, 4, 20261220ULL, 0, 16, true, 1, true, false, 6);
            MahCuTpuPool p7(tables_dir, BV, 2, 4, 20261220ULL, 0, 16, true, 1, true, false, 7);
            if (p6.wire_version() != 6 || p6.max_events() != 72 || p7.wire_version() != 7 ||
                p7.max_events() != 96) {
                std::fprintf(stderr, "FAIL: TEST 25a pool wire_version/max_events mismatch!\n");
                return 1;
            }
            p6.reset_cohort(0, true, true);
            p7.reset_cohort(0, true, true);
            p7.init_raw_k_staging(4, 2);
            int v6_v7_mm = 0;
            int v7_nonfinite = 0;
            std::vector<i32> vacts(BV, 0);
            for (int stp = 0; stp < 24; ++stp) {
                const auto& b6 = p6.buffers(0);
                const auto& b7 = p7.buffers(0);
                if (std::memcmp(
                        b6.tok_pub.ptr,
                        b7.tok_pub.ptr,
                        static_cast<std::size_t>(BV * kTpuTokenFloatsV72) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        b6.priv_extra.ptr,
                        b7.priv_extra.ptr,
                        static_cast<std::size_t>(BV * kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                            sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        b6.desc_bk.ptr,
                        b7.desc_bk.ptr,
                        static_cast<std::size_t>(BV) * 32U * 16U
                    ) != 0) {
                    ++v6_v7_mm;
                }
                for (int g = 0; g < BV; ++g) {
                    const int el6 = b6.event_lens.ptr[g];
                    const int el7 = b7.event_lens.ptr[g];
                    if (el6 < 72 &&
                        (el7 != el6 ||
                         std::memcmp(
                             b6.events_u32.ptr + static_cast<std::size_t>(g) * 72U,
                             b7.events_u32.ptr + static_cast<std::size_t>(g) * 96U,
                             static_cast<std::size_t>(el6) * sizeof(u32)
                         ) != 0)) {
                        ++v6_v7_mm;
                    }
                    const u16* ext_g =
                        b7.tok_ext.ptr + static_cast<std::size_t>(g * kTpuTokExtFloatsV73);
                    const u16* cf_g =
                        b7.cand_feat.ptr + static_cast<std::size_t>(g * kTpuCandFeatFloatsV73);
                    for (int i = 0; i < kTpuTokExtFloatsV73; ++i) {
                        if (!std::isfinite(bf16_f(ext_g[i]))) {
                            ++v7_nonfinite;
                        }
                    }
                    for (int i = 0; i < kTpuCandFeatFloatsV73; ++i) {
                        if (!std::isfinite(bf16_f(cf_g[i]))) {
                            ++v7_nonfinite;
                        }
                    }
                    const int lc = b6.legal_counts.ptr[g];
                    vacts[g] = (lc > 0) ? b6.cand_action_id_bk.ptr[g * 32 + (stp % lc)] : 0;
                }
                if (stp < 4) {
                    p7.stage_raw_tick(0, 0, stp, 4);
                }
                p6.step_and_encode(0, vacts.data(), true, true, true);
                p7.step_and_encode(0, vacts.data(), true, true, true);
            }
            // Exercise v7 flat partition packers and imag deals
            std::vector<u8> um(BV, 0U);
            std::vector<u8> b4(BV, 0U);
            for (int g = 0; g < BV; ++g) {
                um[g] = static_cast<u8>((g & 3) == 0 ? 1U : 0U);
                b4[g] = static_cast<u8>(g & 3);
            }
            const auto& fpb7 = p7.pack_rollout_step_flat_u32(0, um.data(), 48, 16);
            const auto& fp4b7 = p7.pack_rollout_step_flat_3opp_u32(0, b4.data(), 16, 16, 16, 16);
            auto ib7 = p7.materialize_imag_deals(0, 2, 12345ULL, true, false, false);
            if (v6_v7_mm != 0 || v7_nonfinite != 0 || fpb7.last_overflow || fp4b7.last_overflow ||
                ib7->wire_version != 7 || ib7->max_events != 96) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25a v6/v7 pool invariance failed (mm=%d nf=%d)!\n",
                    v6_v7_mm,
                    v7_nonfinite
                );
                return 1;
            }
        }

        // 25b. Pon vs PonRed, ChiL/M/R vs ChiL/M/R-Red, Daiminkan, Ankan, Kakan
        {
            // Pon vs PonRed + Daiminkan on target=5m(4)
            State sp{};
            reset_state(sp);
            sp.current_player = 0;
            sp.round.dealer = 1;
            sp.round.last_player = 1;
            sp.round.target = 4;  // black 5m
            sp.round.dora_indicators[0] = 27;
            sp.round.next_deck_ix = kDeadWallTiles + 40;
            // 23,24 = 67s -> waits 5s(22) & 8s(25), 100% pure Tanyao waits (dama_yaku_live_frac == 1.0)!
            set_hand25(sp, 0, {4, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24});
            sp.legal_action_mask[kActionPon] = 1;
            sp.legal_action_mask[kActionPonRed] = 1;
            sp.legal_action_mask[kActionOpenKan] = 1;
            sp.legal_action_mask[kActionPass] = 1;

            std::vector<u16> tok128, ext, cf;
            std::vector<i8> dbk;
            int lc = 0;
            encode_v73_state(sp, false, tok128, ext, cf, dbk, lc);
            const int k_pon = find_cand_slot(dbk, lc, kActionPon);
            const int k_ponr = find_cand_slot(dbk, lc, kActionPonRed);
            const int k_okan = find_cand_slot(dbk, lc, kActionOpenKan);
            if (k_pon < 0 || k_ponr < 0 || k_okan < 0 || cf_at(cf, k_pon, 14) != 0.0F ||
                cf_at(cf, k_ponr, 14) != 1.0F || cf_at(cf, k_okan, 0) != 1.0F ||
                cf_at(cf, k_okan, 4) != 1.0F || cf_at(cf, k_okan, 7) <= 0.3F ||
                cf_at(cf, k_okan, 8) <= 0.0F || cf_at(cf, k_okan, 14) != 1.0F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25b Pon vs PonRed / Daiminkan check failed (k=%d,%d,%d "
                    "pon14=%.2f ponr14=%.2f okan[0,4,7,8,14]=%.2f,%.2f,%.2f,%.3f,%.2f)!\n",
                    k_pon,
                    k_ponr,
                    k_okan,
                    k_pon >= 0 ? static_cast<double>(cf_at(cf, k_pon, 14)) : -9.0,
                    k_ponr >= 0 ? static_cast<double>(cf_at(cf, k_ponr, 14)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 0)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 4)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 7)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 8)) : -9.0,
                    k_okan >= 0 ? static_cast<double>(cf_at(cf, k_okan, 14)) : -9.0
                );
                return 1;
            }

            // ChiL vs ChiLRed, ChiM vs ChiMRed, ChiR vs ChiRRed:
            // Leftover 5m is optimal discard -> *Red keeps 0m in meld, black Chi discards 0m!
            auto check_chi_pair = [&](int tgt_tile,
                                      const std::vector<int>& h_tiles,
                                      int act_blk,
                                      int act_red,
                                      const char* label) -> bool {
                State sc{};
                reset_state(sc);
                sc.current_player = 0;
                sc.round.dealer = 3;
                sc.round.last_player = 3;
                sc.round.target = static_cast<i8>(tgt_tile);
                sc.round.dora_indicators[0] = 27;
                sc.round.next_deck_ix = kDeadWallTiles + 40;
                set_hand25(sc, 0, h_tiles);
                sc.legal_action_mask[act_blk] = 1;
                sc.legal_action_mask[act_red] = 1;
                sc.legal_action_mask[kActionPass] = 1;
                encode_v73_state(sc, false, tok128, ext, cf, dbk, lc);
                const int kb = find_cand_slot(dbk, lc, act_blk);
                const int kr = find_cand_slot(dbk, lc, act_red);
                if (kb < 0 || kr < 0) {
                    std::fprintf(stderr, "FAIL: TEST 25b %s missing cand slot!\n", label);
                    return false;
                }
                const bool ok = (cf_at(cf, kr, 7) > cf_at(cf, kb, 7) + 0.25F) &&
                    (cf_at(cf, kr, 14) == 1.0F && cf_at(cf, kb, 14) == 0.0F) &&
                    (cf_at(cf, kr, 5) > cf_at(cf, kb, 5) + 0.05F) &&
                    (cf_at(cf, kr, 8) > cf_at(cf, kb, 8) + 0.01F);
                if (!ok) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 25b %s diff failed (aka %.3f vs %.3f, red5 %.1f vs %.1f, "
                        "han %.3f vs %.3f, pts %.3f vs %.3f)\n",
                        label,
                        static_cast<double>(cf_at(cf, kr, 7)),
                        static_cast<double>(cf_at(cf, kb, 7)),
                        static_cast<double>(cf_at(cf, kr, 14)),
                        static_cast<double>(cf_at(cf, kb, 14)),
                        static_cast<double>(cf_at(cf, kr, 5)),
                        static_cast<double>(cf_at(cf, kb, 5)),
                        static_cast<double>(cf_at(cf, kr, 8)),
                        static_cast<double>(cf_at(cf, kb, 8))
                    );
                }
                return ok;
            };
            if (!check_chi_pair(
                    2,
                    {3, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24},
                    kActionChiL,
                    kActionChiLRed,
                    "ChiL/ChiLRed"
                ) ||
                !check_chi_pair(
                    3,
                    {2, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24},
                    kActionChiM,
                    kActionChiMRed,
                    "ChiM/ChiMRed"
                ) ||
                !check_chi_pair(
                    5,
                    {3, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24},
                    kActionChiR,
                    kActionChiRRed,
                    "ChiR/ChiRRed"
                )) {
                return 1;
            }

            // Ankan & Kakan
            State sa{};
            reset_state(sa);
            sa.current_player = 0;
            sa.round.dealer = 0;
            sa.round.dora_indicators[0] = 27;
            sa.round.next_deck_ix = kDeadWallTiles + 40;
            set_hand25(sa, 0, {4, 4, 4, 34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24});
            sa.legal_action_mask[kTileTypesWithRed + 4] = 1;
            sa.legal_action_mask[4] = 1;
            encode_v73_state(sa, false, tok128, ext, cf, dbk, lc);
            const int k_ank = find_cand_slot(dbk, lc, kTileTypesWithRed + 4);
            if (k_ank < 0 || cf_at(cf, k_ank, 0) != 1.0F || cf_at(cf, k_ank, 12) != 1.0F ||
                cf_at(cf, k_ank, 7) <= 0.3F || cf_at(cf, k_ank, 14) != 1.0F ||
                cf_at(cf, k_ank, 11) != 1.0F) {
                std::fprintf(stderr, "FAIL: TEST 25b Ankan cand_feat check failed!\n");
                return 1;
            }

            State sk{};
            reset_state(sk);
            sk.current_player = 0;
            sk.round.dealer = 0;
            sk.round.dora_indicators[0] = 27;
            sk.round.next_deck_ix = kDeadWallTiles + 40;
            sk.players.melds[0][0] = meld_make(kActionPon, 4, 1);
            sk.players.meld_counts[0] = 1;
            sk.players.is_hand_concealed[0] = false;
            sk.players.pon[0][4] = 1;
            sk.players.riichi[1] = true;  // Opp1 in Riichi -> Kakan of live 5m has Chankan risk!
            set_hand25(sk, 0, {34, 10, 11, 12, 14, 14, 19, 20, 21, 23, 24});
            sk.legal_action_mask[kTileTypesWithRed + 4] = 1;
            sk.legal_action_mask[34] = 1;
            encode_v73_state(sk, false, tok128, ext, cf, dbk, lc);
            const int k_kak = find_cand_slot(dbk, lc, kTileTypesWithRed + 4);
            if (k_kak < 0 || cf_at(cf, k_kak, 0) != 1.0F || cf_at(cf, k_kak, 12) != 0.0F ||
                cf_at(cf, k_kak, 7) <= 0.3F || cf_at(cf, k_kak, 14) != 1.0F ||
                cf_at(cf, k_kak, 11) >= 0.5F) {
                std::fprintf(stderr, "FAIL: TEST 25b Kakan cand_feat check failed!\n");
                return 1;
            }
        }

        // 25c. 10-family open-yaku readiness on non-tenpai open hands (Toitoi/Sanshoku/Ittsu/Chanta/1-sh Tanyao)
        {
            auto check_open_ready = [&](u16 meld0,
                                        const std::vector<int>& h10,
                                        bool expect_pos,
                                        const char* label) -> bool {
                State so{};
                reset_state(so);
                so.current_player = 0;
                so.round.dealer = 1;
                so.round.last_player = 1;
                so.round.target = 27;
                so.round.dora_indicators[0] = 27;
                so.round.next_deck_ix = kDeadWallTiles + 40;
                so.players.melds[0][0] = meld0;
                so.players.meld_counts[0] = 1;
                so.players.is_hand_concealed[0] = false;
                set_hand25(so, 0, h10);
                so.legal_action_mask[kActionPass] = 1;
                std::vector<u16> tok128, ext, cf;
                std::vector<i8> dbk;
                int lc = 0;
                encode_v73_state(so, false, tok128, ext, cf, dbk, lc);
                const int kp = find_cand_slot(dbk, lc, kActionPass);
                if (kp < 0) {
                    return false;
                }
                const float yr = cf_at(cf, kp, 4);
                const float sh_n = cf_at(cf, kp, 0);
                // Must be non-tenpai (sh_n < 1.0F -> post_sh >= 1).
                const bool ok = (sh_n < 0.99F) && (expect_pos ? (yr >= 0.40F) : (yr == 0.0F));
                if (!ok) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 25c open-yaku %s failed (sh_n=%.3f yaku_ready=%.3f)\n",
                        label,
                        static_cast<double>(sh_n),
                        static_cast<double>(yr)
                    );
                }
                return ok;
            };
            // Toitoi: Pon(1m=0) + 999p + 22s + 55s + East,East + 3m (10 tiles, 1-shanten Toitoi)
            if (!check_open_ready(
                    meld_make(kActionPon, 0, 1),
                    {17, 17, 17, 19, 19, 22, 22, 27, 27, 2},
                    true,
                    "Toitoi"
                )) {
                return 1;
            }
            // Sanshoku: ChiL(123m) + 123p + 12s + 5p,8p,9p,5s,7s (10 tiles, 1-away Sanshoku)
            if (!check_open_ready(
                    meld_make(kActionChiL, 0, 3),
                    {9, 10, 11, 18, 19, 13, 16, 17, 22, 24},
                    true,
                    "Sanshoku"
                )) {
                return 1;
            }
            // Ittsu: ChiL(123m) + 456m + 78m + 2p,5p,8p,3s,6s (10 tiles, 1-away Ittsu)
            if (!check_open_ready(
                    meld_make(kActionChiL, 0, 3),
                    {3, 4, 5, 6, 7, 10, 13, 16, 20, 23},
                    true,
                    "Ittsu"
                )) {
                return 1;
            }
            // Chanta: ChiL(123m) + 789m + 123p + 99s + South(guest),5s (10 tiles, 1-away Chanta)
            if (!check_open_ready(
                    meld_make(kActionChiL, 0, 3),
                    {6, 7, 8, 9, 10, 11, 26, 26, 28, 22},
                    true,
                    "Chanta"
                )) {
                return 1;
            }
            // 1-shanten Tanyao: ChiL(234m) + 345p + 67p + 34s + 66s + 9m (1 terminal floating!)
            if (!check_open_ready(
                    meld_make(kActionChiL, 1, 3),
                    {11, 12, 13, 14, 15, 20, 21, 23, 23, 8},
                    true,
                    "1-shanten-Tanyao"
                )) {
                return 1;
            }
            // Blocked open hand: ChiL(456m) + mixed suits + 4 terminals/guest winds -> 0.0!
            if (!check_open_ready(
                    meld_make(kActionChiL, 3, 3),
                    {0, 8, 9, 17, 18, 26, 28, 29, 30, 13},
                    false,
                    "Blocked-No-Yaku"
                )) {
                return 1;
            }
        }

        // 25d. Unconditional signed_dama_vs_rii_ev produces BOTH signs
        {
            // Negative case: South-4 1st place Mangan Dama + opp Riichi threat
            State sd_neg{};
            reset_state(sd_neg);
            sd_neg.current_player = 0;
            sd_neg.round.round = 7;
            sd_neg.round.round_limit = 7;
            sd_neg.round.dealer = 1;
            sd_neg.round.score[0] = 360;
            sd_neg.round.score[1] = 300;
            sd_neg.round.score[2] = 200;
            sd_neg.round.score[3] = 140;
            sd_neg.round.dora_indicators[0] = 13;  // 5p -> 6p(14) is dora (2 copies in hand!)
            sd_neg.round.next_deck_ix = kDeadWallTiles + 24;
            sd_neg.players.riichi[1] = true;
            // Discard 9s(26) -> 234m 406m 234p 66p 45s: Pinfu(1)+Tanyao(1)+Aka(1)+2xDora(2) = 5 han Mangan Dama!
            set_hand25(sd_neg, 0, {1, 2, 3, 3, 34, 5, 10, 11, 12, 14, 14, 21, 22, 26});
            sd_neg.legal_action_mask[26] = 1;
            sd_neg.legal_action_mask[kActionRiichi] = 1;

            std::vector<u16> tok128, ext, cf;
            std::vector<i8> dbk;
            int lc = 0;
            encode_v73_state(sd_neg, false, tok128, ext, cf, dbk, lc);
            const int k_dama = find_cand_slot(dbk, lc, 26);
            const int k_rii = find_cand_slot(dbk, lc, kActionRiichiDiscardFirst + 26);
            if (k_dama < 0 || k_rii < 0 || ext_at(ext, 26, 0) >= -0.02F ||
                ext_at(ext, 38, 1) != 1.0F || cf_at(cf, k_rii, 15) >= -0.02F ||
                cf_at(cf, k_dama, 15) <= 0.02F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25d Oorasu-1st Mangan Dama EV not negative (ext=%.4f flag=%.1f "
                    "rii=%.4f dama=%.4f)\n",
                    static_cast<double>(ext_at(ext, 26, 0)),
                    static_cast<double>(ext_at(ext, 38, 1)),
                    static_cast<double>(cf_at(cf, k_rii, 15)),
                    static_cast<double>(cf_at(cf, k_dama, 15))
                );
                return 1;
            }

            // Positive case: East-1 trailing in 4th, zero-yaku tenpai, no threats
            State sd_pos{};
            reset_state(sd_pos);
            sd_pos.current_player = 0;
            sd_pos.round.round = 0;
            sd_pos.round.dealer = 0;
            sd_pos.round.score[0] = 240;
            sd_pos.round.score[1] = 255;
            sd_pos.round.score[2] = 255;
            sd_pos.round.score[3] = 250;
            sd_pos.round.dora_indicators[0] = 27;
            sd_pos.round.next_deck_ix = kDeadWallTiles + 48;
            set_hand25(sd_pos, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
            sd_pos.legal_action_mask[30] = 1;
            sd_pos.legal_action_mask[kActionRiichi] = 1;

            encode_v73_state(sd_pos, false, tok128, ext, cf, dbk, lc);
            const int kp_dama = find_cand_slot(dbk, lc, 30);
            const int kp_rii = find_cand_slot(dbk, lc, kActionRiichiDiscardFirst + 30);
            if (kp_dama < 0 || kp_rii < 0 || ext_at(ext, 30, 0) <= 0.02F ||
                ext_at(ext, 38, 1) != 0.0F || cf_at(cf, kp_rii, 15) <= 0.02F ||
                cf_at(cf, kp_dama, 15) >= -0.02F) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 25d Zero-Yaku tenpai EV not positive (ext=%.4f rii=%.4f "
                    "dama=%.4f)\n",
                    static_cast<double>(ext_at(ext, 30, 0)),
                    static_cast<double>(cf_at(cf, kp_rii, 15)),
                    static_cast<double>(cf_at(cf, kp_dama, 15))
                );
                return 1;
            }
        }
        if (!verify_stage_s4_open_yaku_and_bucketa(tables_dir, pool)) {
            return 1;
        }
        std::printf(
            "[TEST 25] Stage S4 Zero-Init v7.3 Gate G2 Suite OK (v6 invariance + split-BF16 "
            "layout + Pon/Chi*Red + Daiminkan/Ankan/Kakan + 10-family open yaku + signed EV both "
            "signs + 1-meld danger + T=96 events + 0%% leakage + Bucket A P1-1/3/4 + 0 NaN/Inf)!\n"
        );
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
