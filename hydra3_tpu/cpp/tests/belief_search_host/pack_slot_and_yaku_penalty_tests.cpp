#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_pack_slot_flat_pub_indexed_zero_tail(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 777123ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 12; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 512, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G = 3;
    constexpr int m = 4;
    constexpr int K = 32;
    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> cand_acts(static_cast<std::size_t>(G * m), -1);
    const auto& bf = pool.buffers(0);
    for (int g = 0; g < G; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
        const auto sw = sample_conserved_worlds_b1_b2(
            sp.tables(),
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            K,
            6000ULL + static_cast<u64>(g),
            1.35F,
            2,
            sp.rules()
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(g * K) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(K) * 148U
        );
        std::memcpy(wvalid.data() + static_cast<std::size_t>(g * K), sw.world_valid.data(), K);
        const int lc = bf.legal_counts.ptr[g];
        for (int a = 0; a < m; ++a) {
            cand_acts[static_cast<std::size_t>(g * m + a)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (a % lc)] : 0;
        }
    }

    Stage2WaveInput in{};
    in.root_states = roots.data();
    in.G = G;
    in.m = m;
    in.K = K;
    in.worlds_g_k_4x37 = worlds.data();
    in.cand_actions_g_m = cand_acts.data();
    in.world_valid_g_k = wvalid.data();
    in.wave_seed = 0x7A1100ULL;

    (void)sp.load_stage2_wave(0, in, 512);
    sp.encode_open_leaves_priv(0);
    const auto& bk = sp.slot_bank(0);

    // 1. Dirty cached bucket=256 pub buffer completely, then repack n_sel=100 < 256.
    std::vector<i32> full_256(256);
    for (int i = 0; i < 256; ++i) {
        full_256[static_cast<std::size_t>(i)] = i;
    }
    const FlatPartBuffer& dirty_fb =
        sp.pack_slot_flat_pub_indexed_u32(0, full_256.data(), 256, 256);
    const auto& L256 = dirty_fb.layout;
    const auto* dirty_tok =
        reinterpret_cast<const u16*>(dirty_fb.flat_u32.ptr + L256.maj_tok_u16.start);
    bool had_nonzero_tail = false;
    for (std::size_t k = 100U * 39U * 128U; k < 256U * 39U * 128U; ++k) {
        if (dirty_tok[k] != 0U) {
            had_nonzero_tail = true;
            break;
        }
    }
    if (!had_nonzero_tail) {
        std::fprintf(stderr, "FAIL[10]: dirty prefill had all-zero tail tokens\n");
        return false;
    }

    std::vector<i32> sub_100(100);
    for (int i = 0; i < 100; ++i) {
        sub_100[static_cast<std::size_t>(i)] = 255 - i * 2;
    }
    const FlatPartBuffer& fb = sp.pack_slot_flat_pub_indexed_u32(0, sub_100.data(), 100, 256);
    const u32* base = fb.flat_u32.ptr;
    const auto* tok_p = reinterpret_cast<const u16*>(base + L256.maj_tok_u16.start);
    const u32* ev_p = base + L256.maj_ev_u32.start;
    const auto* db_p = reinterpret_cast<const i8*>(base + L256.maj_desc_bk_i8.start);
    const auto* el_p = reinterpret_cast<const i32*>(base + L256.meta_i32.start);
    const auto* lc_p = reinterpret_cast<const i32*>(base + L256.meta_i32.start + 256U);
    for (int i = 0; i < 100; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const auto su = static_cast<std::size_t>(sub_100[iu]);
        if (std::memcmp(
                tok_p + iu * 39U * 128U,
                bk.tok_pub_u16.ptr + su * 39U * 128U,
                39U * 128U * sizeof(u16)
            ) != 0 ||
            std::memcmp(ev_p + iu * 72U, bk.events_u32.ptr + su * 72U, 72U * sizeof(u32)) != 0 ||
            std::memcmp(db_p + iu * 32U * 16U, bk.desc_bk.ptr + su * 32U * 16U, 32U * 16U) != 0 ||
            el_p[iu] != bk.event_lens.ptr[su] || lc_p[iu] != std::max(bk.legal_counts.ptr[su], 1)) {
            std::fprintf(stderr, "FAIL[10]: pub indexed payload mismatch i=%d\n", i);
            return false;
        }
    }
    for (int i = 100; i < 256; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        for (std::size_t k = 0U; k < 39U * 128U; ++k) {
            if (tok_p[iu * 39U * 128U + k] != 0U) {
                std::fprintf(stderr, "FAIL[10]: stale tok_d in pub tail lane=%d\n", i);
                return false;
            }
        }
        for (std::size_t k = 0U; k < 72U; ++k) {
            if (ev_p[iu * 72U + k] != 0U) {
                std::fprintf(stderr, "FAIL[10]: stale ev_d in pub tail lane=%d\n", i);
                return false;
            }
        }
        for (std::size_t k = 0U; k < 32U * 16U; ++k) {
            if (db_p[iu * 32U * 16U + k] != 0) {
                std::fprintf(stderr, "FAIL[10]: stale db_d in pub tail lane=%d\n", i);
                return false;
            }
        }
        if (el_p[iu] != 0 || lc_p[iu] != 1) {
            std::fprintf(stderr, "FAIL[10]: stale meta in pub tail lane=%d\n", i);
            return false;
        }
    }

    // 2. Serial small-bucket path (bucket=32): dirty all 32, repack 10, verify [10..32) zeroed.
    (void)sp.pack_slot_flat_pub_indexed_u32(0, full_256.data(), 32, 32);
    const FlatPartBuffer& fb32 = sp.pack_slot_flat_pub_indexed_u32(0, sub_100.data(), 10, 32);
    const auto& L32 = fb32.layout;
    const auto* tok32 = reinterpret_cast<const u16*>(fb32.flat_u32.ptr + L32.maj_tok_u16.start);
    const u32* ev32 = fb32.flat_u32.ptr + L32.maj_ev_u32.start;
    for (int i = 10; i < 32; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        for (std::size_t k = 0U; k < 39U * 128U; ++k) {
            if (tok32[iu * 39U * 128U + k] != 0U) {
                std::fprintf(stderr, "FAIL[10]: stale tok_d in bucket=32 tail lane=%d\n", i);
                return false;
            }
        }
        for (std::size_t k = 0U; k < 72U; ++k) {
            if (ev32[iu * 72U + k] != 0U) {
                std::fprintf(stderr, "FAIL[10]: stale ev_d in bucket=32 tail lane=%d\n", i);
                return false;
            }
        }
    }

    // 3. Stale reuse check on pack_slot_flat_boot_indexed_u32 (bucket=256: 256 -> 100).
    (void)sp.pack_slot_flat_boot_indexed_u32(0, full_256.data(), 256, 256);
    const FlatBootBuffer& bfb = sp.pack_slot_flat_boot_indexed_u32(0, sub_100.data(), 100, 256);
    const auto& BL = bfb.layout;
    const auto* btok = reinterpret_cast<const u16*>(bfb.flat_u32.ptr + BL.tok_pub_u16.start);
    const auto* bpriv = reinterpret_cast<const u16*>(bfb.flat_u32.ptr + BL.priv_extra_u16.start);
    const u32* bev = bfb.flat_u32.ptr + BL.ev_u32.start;
    for (int i = 100; i < 256; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        for (std::size_t k = 0U; k < 39U * 128U; ++k) {
            if (btok[iu * 39U * 128U + k] != 0U) {
                std::fprintf(stderr, "FAIL[10]: stale tok_d in boot tail lane=%d\n", i);
                return false;
            }
        }
        for (std::size_t k = 0U; k < 39U * 16U; ++k) {
            if (bpriv[iu * 39U * 16U + k] != 0U) {
                std::fprintf(stderr, "FAIL[10]: stale priv_d in boot tail lane=%d\n", i);
                return false;
            }
        }
        for (std::size_t k = 0U; k < 72U; ++k) {
            if (bev[iu * 72U + k] != 0U) {
                std::fprintf(stderr, "FAIL[10]: stale ev_d in boot tail lane=%d\n", i);
                return false;
            }
        }
    }

    std::printf(
        "[TEST 10] PathB-P2-1 pack_slot_flat_{pub,boot}_indexed_u32 tail zeroing (256->100, "
        "32->10) OK\n"
    );
    return true;
}

bool test_refine_non_riichi_yaku_penalty(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);
    const Tables& tb = sp.tables();
    const RuleConfig& rules = sp.rules();

    // Open-meld opponent 1 (z=0): East-1, seat South, open Pon of 1m (blocks Tanyao & Menzen).
    State st{};
    reset_state(st);
    st.current_player = 0;
    st.round.round = 0;
    for (int p = 0; p < 4; ++p) {
        st.round.seat_wind[p] = static_cast<i8>(p);
    }
    st.players.melds[1][0] = meld_make(kActionPon, 0, 1);
    st.players.meld_counts[1] = 1;
    st.players.is_hand_concealed[1] = false;
    st.players.riichi[1] = false;

    belief_detail::BeliefGameMeta meta{};
    meta.riichi_mask = 0;
    meta.opp_melds[0] = 1;
    meta.opp_disc_cnt[0] = 12;
    meta.genb[0] = 0ULL;

    // w4_init[0] (10 tiles, 1-shanten, includes red 5p slot 35):
    //   234p (10,11,12) + 5p_red,6p,7p (35,14,15) + Haku,Haku (31,31) + 3s (20) + 8s (25)
    // Wall w4_init[3]: 1x Haku (31) [gives Yakuhai tenpai] + 1x 4s (21) [gives yaku-less 34s wait].
    // Other opp w4_init[1]: live unseen wait tiles 2s (19), 3s (20), 5s (22), 8s (25).
    u8 w4_init[4][37] = {};
    w4_init[0][10] = 1U;
    w4_init[0][11] = 1U;
    w4_init[0][12] = 1U;
    w4_init[0][35] = 1U;
    w4_init[0][14] = 1U;
    w4_init[0][15] = 1U;
    w4_init[0][31] = 2U;
    w4_init[0][20] = 1U;
    w4_init[0][25] = 1U;

    w4_init[1][19] = 1U;
    w4_init[1][20] = 1U;
    w4_init[1][22] = 1U;
    w4_init[1][25] = 1U;

    w4_init[3][31] = 1U;
    w4_init[3][21] = 1U;

    int unseen[37] = {};
    int zone_sz[4] = {};
    for (int z = 0; z < 4; ++z) {
        for (int t = 0; t < 37; ++t) {
            unseen[t] += static_cast<int>(w4_init[z][t]);
            zone_sz[z] += static_cast<int>(w4_init[z][t]);
        }
    }

    // Strongly bias B1/B2 toward the yaku-less 4s swap (waits 2s/5s) over Haku (wait 3s/8s).
    float b1[4 * 37];
    float b2[3 * 34];
    std::fill_n(b1, 4 * 37, 0.05F);
    std::fill_n(b2, 3 * 34, 0.0F);
    b1[0 * 37 + 21] = 0.95F;
    b1[0 * 37 + 31] = 0.01F;
    std::fill_n(b2, 34, 0.01F);
    b2[0 * 34 + 19] = 0.90F;
    b2[0 * 34 + 22] = 0.90F;
    b2[0 * 34 + 20] = 0.01F;
    b2[0 * 34 + 25] = 0.01F;

    constexpr u64 kSeed = 0xC100C100ULL;
    int kw_tenpai = -1;
    for (int kw = 0; kw < 128; ++kw) {
        if (belief_detail::non_riichi_tenpai_u01(kSeed, kw, 0) < 0.05F) {
            kw_tenpai = kw;
            break;
        }
    }
    if (kw_tenpai < 0) {
        std::fprintf(stderr, "FAIL[11]: could not find deterministic tenpai kw\n");
        return false;
    }

    auto hand_has_any_yaku_wait = [&](const u8 w37[37], u64& out_cw) -> bool {
        u8 h34[34];
        const int tot = belief_detail::fold34(w37, h34);
        const int mc = clamp_int((13 - tot + 1) / 3, 0, 4);
        out_cw = belief_detail::tenpai_mask_u8(tb, h34, mc);
        static constexpr i8 kZeroDora[34] = {};
        i8 h37[37] = {};
        for (int f = 0; f < 34; ++f) {
            h37[f] = static_cast<i8>(h34[f]);
        }
        for (u64 wm = out_cw; wm != 0ULL; wm &= wm - 1ULL) {
            const int wf = std::countr_zero(wm);
            if (belief_detail::eval_seat_yaku(tb, rules, st, 1, h37, wf, true, kZeroDora)
                    .has_yaku) {
                return true;
            }
        }
        return false;
    };

    // Without root/rules: B1/B2 bias selects yaku-less 4s swap (34s wait on 2s/5s).
    u8 w4_no_yaku[4][37];
    std::memcpy(w4_no_yaku, w4_init, sizeof(w4_no_yaku));
    belief_detail::refine_non_riichi_shanten_swar(
        tb,
        w4_no_yaku,
        meta,
        b1,
        b2,
        kSeed,
        kw_tenpai,
        false,
        0.0F,
        nullptr,
        nullptr
    );
    u64 cw_no = 0ULL;
    const bool yaku_no = hand_has_any_yaku_wait(w4_no_yaku[0], cw_no);
    if (!belief_detail::check_world_conserved(w4_no_yaku, unseen, zone_sz) || cw_no == 0ULL ||
        yaku_no) {
        std::fprintf(
            stderr,
            "FAIL[11]: baseline without yaku penalty expected conserved yaku-less tenpai "
            "(cw=%llu yaku=%d)\n",
            static_cast<unsigned long long>(cw_no),
            yaku_no ? 1 : 0
        );
        return false;
    }

    // With root/rules: +2 yaku-less penalty overrides B1/B2 bias and selects Yakuhai Haku tenpai!
    u8 w4_with_yaku[4][37];
    std::memcpy(w4_with_yaku, w4_init, sizeof(w4_with_yaku));
    belief_detail::refine_non_riichi_shanten_swar(
        tb,
        w4_with_yaku,
        meta,
        b1,
        b2,
        kSeed,
        kw_tenpai,
        false,
        0.0F,
        &st,
        &rules
    );
    u64 cw_yes = 0ULL;
    const bool yaku_yes = hand_has_any_yaku_wait(w4_with_yaku[0], cw_yes);
    if (!belief_detail::check_world_conserved(w4_with_yaku, unseen, zone_sz) ||
        w4_with_yaku[0][35] != 1U || cw_yes == 0ULL || !yaku_yes || w4_with_yaku[0][31] != 3U) {
        std::fprintf(
            stderr,
            "FAIL[11]: Path C1 yaku penalty failed (cw=%llu yaku=%d haku=%u red5p=%u)\n",
            static_cast<unsigned long long>(cw_yes),
            yaku_yes ? 1 : 0,
            static_cast<unsigned>(w4_with_yaku[0][31]),
            static_cast<unsigned>(w4_with_yaku[0][35])
        );
        return false;
    }

    // Also verify batch sampler with non-riichi yaku penalty keeps 100% 37-tile conservation.
    MahCuTpuPool pool(tables_dir, 8, 1, 4, 111222ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> acts(8, 0);
    for (int s = 0; s < 16; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 8; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((s + g) % lc)] : 0;
        }
        pool.step_and_encode(0, acts.data(), false, true, true);
    }
    std::vector<State> batch_roots(4);
    for (int g = 0; g < 4; ++g) {
        batch_roots[static_cast<std::size_t>(g)] = pool.state(0, g);
    }
    SampleWorldsBatchOpts opts{};
    opts.seed = 0xC1BA7C4ULL;
    opts.enable_non_riichi_shanten_match = true;
    const auto bres =
        sample_conserved_worlds_b1_b2_batch(sp, batch_roots.data(), 4, nullptr, nullptr, 16, opts);
    for (int g = 0; g < 4; ++g) {
        int exp_unseen[37];
        int exp_zsz[4];
        for (int t = 0; t < 37; ++t) {
            exp_unseen[t] = bres.unseen_37.ptr[g * 37 + t];
        }
        for (int z = 0; z < 4; ++z) {
            exp_zsz[z] = bres.zone_sz.ptr[g * 4 + z];
        }
        for (int k = 0; k < 16; ++k) {
            u8 w4[4][37];
            std::memcpy(
                w4,
                bres.worlds_4x37.ptr + static_cast<std::size_t>(g * 16 + k) * 148U,
                148U
            );
            if (!belief_detail::check_world_conserved(w4, exp_unseen, exp_zsz)) {
                std::fprintf(stderr, "FAIL[11]: batch conservation mismatch g=%d k=%d\n", g, k);
                return false;
            }
        }
    }

    std::printf(
        "[TEST 11] Path C1 refine_non_riichi_shanten_swar yaku penalty + 37-tile/red-5 "
        "conservation OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
