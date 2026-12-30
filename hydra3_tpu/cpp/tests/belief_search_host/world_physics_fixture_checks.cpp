#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool check_world_physics_fixtures(BeliefSearchPool& sp, const RuleConfig& rules) {
    // Empty edge cases (G == 0 and K == 0).
    const WorldPhysicsBatchResult empty_g =
        compute_world_physics_batch(sp, nullptr, 0, nullptr, 4, nullptr, rules);

    if (empty_g.G != 0 || empty_g.K != 4 || empty_g.phys_u32.count != 0U) {
        std::fprintf(stderr, "FAIL[14]: G==0 edge case mismatch\n");
        return false;
    }

    // Build synthetic root state (Hero = 0, East-1, dora indicator = 3m -> dora face = 4m (3)).
    State syn{};

    reset_state(syn);

    std::fill_n(syn.round.deck, kPhysicalTiles, static_cast<i8>(-1));

    syn.current_player = 0;

    syn.round.round = 0;

    for (int p = 0; p < 4; ++p) {
        syn.round.seat_wind[p] = static_cast<i8>(p);
    }

    syn.round.dora_indicators[0] = 2;
    // 3m -> dora = 4m (face 3)

    // Opp 0 (seat 1, South): closed, non-riichi, clean river.
    syn.players.riichi[1] = false;

    syn.players.is_hand_concealed[1] = true;

    syn.players.meld_counts[1] = 0;

    // Opp 1 (seat 2, West): closed, Riichi, river contains 2m (face 1) -> discard furiten.
    syn.players.riichi[2] = true;

    syn.players.is_hand_concealed[2] = true;

    syn.players.meld_counts[2] = 0;

    syn.players.river[2][0] = 1U;

    syn.players.discard_counts[2] = 1;

    // Opp 2 (seat 3, North): open Pon of 6s (face 23) -> allows Kuitan (open Tanyao), blocks Menzen.
    syn.players.melds[3][0] = meld_make(kActionPon, 23, 1);

    syn.players.meld_counts[3] = 1;

    syn.players.is_hand_concealed[3] = false;

    syn.players.riichi[3] = false;

    const WorldPhysicsBatchResult empty_k =
        compute_world_physics_batch(sp, &syn, 1, nullptr, 0, nullptr, rules);

    if (empty_k.G != 1 || empty_k.K != 0 || empty_k.phys_u32.count != 0U) {
        std::fprintf(stderr, "FAIL[14]: K==0 edge case mismatch\n");
        return false;
    }

    // 3 worlds for synthetic root:
    //   k=0 (valid=1): Opp0 Hatsu/Chun shanpon (tests bits 32..33, dora+red=2, wait_live=3),
    //                  Opp1 Riichi 2m/5m furiten (can_win={1,4}, legal_ron=0, wait_live=4),
    //                  Opp2 open kata-agari 1p/4p (can_win={9,12}, legal_ron={12}, dora+red=2).
    //   k=1 (valid=0): same tiles as k=0, must output all 12 u32 words == 0U.
    //   k=2 (valid=1): Opp0 non-tenpai, Opp1 furiten, Opp2 open yakuless 3m wait (has_ron_yaku=0).
    constexpr int K_syn = 3;

    std::vector<u8> w_syn(static_cast<std::size_t>(K_syn) * 148U, 0U);

    auto set_hand = [&](int k, int z, std::initializer_list<int> tiles) {
        u8* dst =
            w_syn.data() + static_cast<std::size_t>(k) * 148U + static_cast<std::size_t>(z) * 37U;
        for (int t : tiles) {
            ++dst[t];
        }
    };

    // World 0:
    // Opp 0 (13 tiles): 234m (1,2,3) + 0p6p7p (35,14,15) + 456s (21,22,23) + Hatsu x2 + Chun x2.
    set_hand(0, 0, {1, 2, 3, 35, 14, 15, 21, 22, 23, 32, 32, 33, 33});

    // Opp 1 (13 tiles): 34m (2,3) + 678m (5,6,7) + 234p (10,11,12) + 789s (24,25,26) + South x2.
    set_hand(0, 1, {2, 3, 5, 6, 7, 10, 11, 12, 24, 25, 26, 28, 28});

    // Opp 2 (10 tiles + Pon 6s): 23p (10,11) + 456m (3,4,5) + 340s (20,21,36) + 77p (15,15).
    set_hand(0, 2, {10, 11, 3, 4, 5, 20, 21, 36, 15, 15});

    // Wall bag for World 0: 2x Hatsu (32), 1x Chun (33), 2x 2m (1), 1x 5m (4), 1x 0m (34),
    //                       3x 1p (9), 2x 4p (12).
    set_hand(0, 3, {32, 32, 33, 1, 1, 4, 34, 9, 9, 9, 12, 12});

    // World 1: exact copy of World 0, marked invalid.
    std::memcpy(w_syn.data() + 148U, w_syn.data(), 148U);

    // World 2:
    // Opp 0: non-tenpai scattered 13-tile hand.
    set_hand(2, 0, {0, 3, 6, 10, 13, 16, 20, 23, 26, 27, 28, 29, 30});

    // Opp 1: same furiten hand as world 0.
    set_hand(2, 1, {2, 3, 5, 6, 7, 10, 11, 12, 24, 25, 26, 28, 28});

    // Opp 2 (10 tiles + Pon 6s): 12m (0,1) + 123p (9,10,11) + 789s (24,25,26) + South x2 (28,28).
    // Waits on 3m (face 2) only; open hand with 1m/1p/9s/666s/South pair has zero yaku.
    set_hand(2, 2, {0, 1, 9, 10, 11, 24, 25, 26, 28, 28});

    set_hand(2, 3, {2, 2});

    const u8 valid_syn[K_syn] = {1U, 0U, 1U};

    const WorldPhysicsBatchResult syn_res =
        compute_world_physics_batch(sp, &syn, 1, w_syn.data(), K_syn, valid_syn, rules);

    if (syn_res.G != 1 || syn_res.K != K_syn ||
        syn_res.phys_u32.count != static_cast<std::size_t>(K_syn) * 12U) {
        std::fprintf(stderr, "FAIL[14]: synthetic result shape mismatch\n");
        return false;
    }

    // Check World 0, Opp 0: tenpai non-furiten with Yakuhai on faces 32 (Hatsu) and 33 (Chun).
    // Omote: Yakuhai(1) + dora 4m(1) + red 0p(1) = 3 han 40 fu -> 1280 bp (tier 2) on both waits.
    const u32* w0 = syn_res.phys_u32.ptr;

    const UnpackedWorldPhys p00 = unpack_world_phys(w0 + 0U);

    const u64 exp_cw0 = (1ULL << 32U) | (1ULL << 33U);

    const u32 exp_w3_00 = pack_world_phys_word3(1280, 2560, 2U);

    if (p00.can_win_34 != exp_cw0 || p00.legal_ron_34 != exp_cw0 || !p00.is_tenpai ||
        p00.is_furiten || !p00.has_ron_yaku || p00.is_riichi || p00.shanten != 0 ||
        p00.wait_live != 3 || p00.dora_plus_red != 2 || p00.w3 != exp_w3_00) {
        std::fprintf(
            stderr,
            "FAIL[14]: World0 Opp0 mismatch cw=%llx lr=%llx ten=%d fur=%d yk=%d rii=%d sh=%d "
            "wl=%d dr=%d w3=0x%08x (exp 0x%08x)\n",
            static_cast<unsigned long long>(p00.can_win_34),
            static_cast<unsigned long long>(p00.legal_ron_34),
            p00.is_tenpai ? 1 : 0,
            p00.is_furiten ? 1 : 0,
            p00.has_ron_yaku ? 1 : 0,
            p00.is_riichi ? 1 : 0,
            p00.shanten,
            p00.wait_live,
            p00.dora_plus_red,
            p00.w3,
            exp_w3_00
        );
        return false;
    }

    // Check World 0, Opp 1: furiten Riichi tenpai (2m in river) -> legal_ron_34 == 0 across all 34.
    const UnpackedWorldPhys p01 = unpack_world_phys(w0 + 4U);

    const u64 exp_cw1 = (1ULL << 1U) | (1ULL << 4U);

    if (p01.can_win_34 != exp_cw1 || p01.legal_ron_34 != 0ULL || !p01.is_tenpai ||
        !p01.is_furiten || !p01.has_ron_yaku || !p01.is_riichi || p01.shanten != 0 ||
        p01.wait_live != 4 || p01.dora_plus_red != 1 || p01.w3 != 0U) {
        std::fprintf(
            stderr,
            "FAIL[14]: World0 Opp1 furiten mismatch cw=%llx lr=%llx ten=%d fur=%d yk=%d rii=%d "
            "sh=%d wl=%d dr=%d\n",
            static_cast<unsigned long long>(p01.can_win_34),
            static_cast<unsigned long long>(p01.legal_ron_34),
            p01.is_tenpai ? 1 : 0,
            p01.is_furiten ? 1 : 0,
            p01.has_ron_yaku ? 1 : 0,
            p01.is_riichi ? 1 : 0,
            p01.shanten,
            p01.wait_live,
            p01.dora_plus_red
        );
        return false;
    }

    // Check World 0, Opp 2: open kata-agari 1p/4p -> can_win={1p,4p}, legal_ron={4p} only!
    // Omote on 4p: Tanyao(1) + dora 4m(1) + red 0s(1) = 3 han 30 fu -> 960 bp (tier 2).
    const UnpackedWorldPhys p02 = unpack_world_phys(w0 + 8U);

    const u64 exp_cw2 = (1ULL << 9U) | (1ULL << 12U);

    const u64 exp_lr2 = (1ULL << 12U);

    const u32 exp_w3_02 = pack_world_phys_word3(960, 960, 1U);

    if (p02.can_win_34 != exp_cw2 || p02.legal_ron_34 != exp_lr2 || !p02.is_tenpai ||
        p02.is_furiten || !p02.has_ron_yaku || p02.is_riichi || p02.shanten != 0 ||
        p02.wait_live != 5 || p02.dora_plus_red != 2 || p02.w3 != exp_w3_02) {
        std::fprintf(
            stderr,
            "FAIL[14]: World0 Opp2 kata-agari mismatch cw=%llx lr=%llx ten=%d fur=%d yk=%d "
            "sh=%d wl=%d dr=%d w3=0x%08x (exp 0x%08x)\n",
            static_cast<unsigned long long>(p02.can_win_34),
            static_cast<unsigned long long>(p02.legal_ron_34),
            p02.is_tenpai ? 1 : 0,
            p02.is_furiten ? 1 : 0,
            p02.has_ron_yaku ? 1 : 0,
            p02.shanten,
            p02.wait_live,
            p02.dora_plus_red,
            p02.w3,
            exp_w3_02
        );
        return false;
    }

    // Check World 1 (invalid): all 3*4 = 12 u32 words must be exact 0U.
    const u32* w1 = syn_res.phys_u32.ptr + 12U;

    for (int i = 0; i < 12; ++i) {
        if (w1[i] != 0U) {
            std::fprintf(
                stderr,
                "FAIL[14]: invalid World1 non-zero word[%d]=%u\n",
                i,
                static_cast<unsigned>(w1[i])
            );
            return false;
        }
    }

    // Check World 2: Opp 0 non-tenpai, Opp 2 open yakuless tenpai (has_ron_yaku == 0).
    const u32* w2 = syn_res.phys_u32.ptr + 24U;

    const UnpackedWorldPhys p20 = unpack_world_phys(w2 + 0U);

    if (p20.can_win_34 != 0ULL || p20.legal_ron_34 != 0ULL || p20.is_tenpai || p20.is_furiten ||
        p20.has_ron_yaku || p20.shanten <= 0 || p20.wait_live != 0 || p20.w3 != 0U) {
        std::fprintf(stderr, "FAIL[14]: World2 Opp0 non-tenpai mismatch (sh=%d)\n", p20.shanten);
        return false;
    }

    const UnpackedWorldPhys p22 = unpack_world_phys(w2 + 8U);

    if (p22.can_win_34 != (1ULL << 2U) || p22.legal_ron_34 != 0ULL || !p22.is_tenpai ||
        p22.is_furiten || p22.has_ron_yaku || p22.shanten != 0 || p22.wait_live != 2 ||
        p22.w3 != 0U) {
        std::fprintf(
            stderr,
            "FAIL[14]: World2 Opp2 yakuless tenpai mismatch cw=%llx lr=%llx yk=%d sh=%d wl=%d\n",
            static_cast<unsigned long long>(p22.can_win_34),
            static_cast<unsigned long long>(p22.legal_ron_34),
            p22.has_ron_yaku ? 1 : 0,
            p22.shanten,
            p22.wait_live
        );
        return false;
    }

    // P1-2 (Houtei): open yakuless tenpai (World 2 Opp 2) gains Ron yaku on is_haitei OR empty
    // live wall -> has_ron_yaku == 1 and legal_ron_34 == can_win_34.
    const u8* w2_ptr = w_syn.data() + 2U * 148U;

    for (int mode = 0; mode < 2; ++mode) {
        State syn_houtei = syn;
        if (mode == 0) {
            syn_houtei.round.is_haitei = true;
        } else {
            syn_houtei.round.is_haitei = false;
            syn_houtei.round.next_deck_ix = syn_houtei.round.last_deck_ix - 1;
        }
        const WorldPhysicsBatchResult ht_res =
            compute_world_physics_batch(sp, &syn_houtei, 1, w2_ptr, 1, nullptr, rules);
        const UnpackedWorldPhys pht2 = unpack_world_phys(ht_res.phys_u32.ptr + 8U);
        const u32 exp_w3_ht = pack_world_phys_word3(240, 240, 1U);
        if (pht2.can_win_34 != (1ULL << 2U) || pht2.legal_ron_34 != pht2.can_win_34 ||
            !pht2.is_tenpai || pht2.is_furiten || !pht2.has_ron_yaku || pht2.is_riichi ||
            pht2.shanten != 0 || pht2.w3 != exp_w3_ht) {
            std::fprintf(
                stderr,
                "FAIL[14]: Houtei mode=%d Opp2 mismatch cw=%llx lr=%llx yk=%d rii=%d w3=0x%08x\n",
                mode,
                static_cast<unsigned long long>(pht2.can_win_34),
                static_cast<unsigned long long>(pht2.legal_ron_34),
                pht2.has_ron_yaku ? 1 : 0,
                pht2.is_riichi ? 1 : 0,
                pht2.w3
            );
            return false;
        }
    }

    // P1-2 (riichi_declared claim turn) + encode_priv_extra_from_world_fast parity guard:
    // Opp 0 (seat 1, South, East round) holds closed nomi-riichi kanchan 2s (face 19):
    // 123m (0,1,2) + 456p (12,13,14) + 13s (18,20) + 789s (24,25,26) + West x2 (29,29).
    std::vector<u8> w_rdecl(148U, 0U);

    for (int t : {0, 1, 2, 12, 13, 14, 18, 20, 24, 25, 26, 29, 29}) {
        ++w_rdecl[static_cast<std::size_t>(t)];
    }

    for (int t : {2, 3, 5, 6, 7, 10, 11, 12, 24, 25, 26, 28, 28}) {
        ++w_rdecl[37U + static_cast<std::size_t>(t)];
    }

    for (int t : {0, 1, 9, 10, 11, 24, 25, 26, 28, 28}) {
        ++w_rdecl[74U + static_cast<std::size_t>(t)];
    }

    w_rdecl[111U + 19U] = 2U;

    const WorldPhysicsBatchResult nomi_base_res =
        compute_world_physics_batch(sp, &syn, 1, w_rdecl.data(), 1, nullptr, rules);

    const UnpackedWorldPhys p_nomi_base = unpack_world_phys(nomi_base_res.phys_u32.ptr + 0U);

    if (p_nomi_base.can_win_34 != (1ULL << 19U) || p_nomi_base.legal_ron_34 != 0ULL ||
        !p_nomi_base.is_tenpai || p_nomi_base.has_ron_yaku || p_nomi_base.is_riichi) {
        std::fprintf(
            stderr,
            "FAIL[14]: nomi-riichi baseline unexpected yaku cw=%llx lr=%llx yk=%d rii=%d\n",
            static_cast<unsigned long long>(p_nomi_base.can_win_34),
            static_cast<unsigned long long>(p_nomi_base.legal_ron_34),
            p_nomi_base.has_ron_yaku ? 1 : 0,
            p_nomi_base.is_riichi ? 1 : 0
        );
        return false;
    }

    State syn_rdecl = syn;

    syn_rdecl.players.riichi[1] = false;

    syn_rdecl.players.riichi_declared[1] = true;

    const WorldPhysicsBatchResult rdecl_res =
        compute_world_physics_batch(sp, &syn_rdecl, 1, w_rdecl.data(), 1, nullptr, rules);

    const UnpackedWorldPhys p_rdecl = unpack_world_phys(rdecl_res.phys_u32.ptr + 0U);

    const u32 exp_w3_rdecl = pack_world_phys_word3(320, 320, 1U);

    if (p_rdecl.can_win_34 != (1ULL << 19U) || p_rdecl.legal_ron_34 != p_rdecl.can_win_34 ||
        !p_rdecl.is_tenpai || p_rdecl.is_furiten || !p_rdecl.has_ron_yaku || !p_rdecl.is_riichi ||
        p_rdecl.wait_live != 2 || p_rdecl.w3 != exp_w3_rdecl) {
        std::fprintf(
            stderr,
            "FAIL[14]: riichi_declared Opp0 mismatch cw=%llx lr=%llx yk=%d rii=%d wl=%d "
            "w3=0x%08x\n",
            static_cast<unsigned long long>(p_rdecl.can_win_34),
            static_cast<unsigned long long>(p_rdecl.legal_ron_34),
            p_rdecl.has_ron_yaku ? 1 : 0,
            p_rdecl.is_riichi ? 1 : 0,
            p_rdecl.wait_live,
            p_rdecl.w3
        );
        return false;
    }

    // Critical parity guard: encode_priv_extra_from_world_fast must keep opp_riichi[0]==false
    // and match encode_priv_extra_v72 bit-for-bit on a riichi_declared state.
    belief_detail::FastPrivExtraRootCtx rdecl_ctx{};

    belief_detail::build_fast_priv_extra_root_ctx(syn_rdecl, rules, rdecl_ctx);

    if (rdecl_ctx.opp_riichi[0] || !rdecl_ctx.opp_riichi_eff[0]) {
        std::fprintf(stderr, "FAIL[14]: FastPrivExtraRootCtx opp_riichi parity guard violated\n");
        return false;
    }

    u16 priv_fast[kTpuTokenCountV72 * kTpuPrivExtraColsV72] = {};

    u16 priv_ref[kTpuTokenCountV72 * kTpuPrivExtraColsV72] = {};

    belief_detail::encode_priv_extra_from_world_fast(
        sp.tables(),
        rules,
        syn_rdecl,
        rdecl_ctx,
        w_rdecl.data(),
        priv_fast
    );

    State st_rdecl_ref = syn_rdecl;

    inject_world_into_state_cpu(
        sp.tables(),
        rules,
        st_rdecl_ref,
        0,
        w_rdecl.data(),
        0x12345678ULL,
        false
    );

    encode_priv_extra_v72(
        sp.tables(),
        st_rdecl_ref,
        priv_ref,
        nullptr,
        nullptr,
        nullptr,
        &rules,
        true
    );

    if (std::memcmp(priv_fast, priv_ref, sizeof(priv_fast)) != 0) {
        std::fprintf(
            stderr,
            "FAIL[14]: encode_priv_extra_from_world_fast drifted from encode_priv_extra_v72 on "
            "riichi_declared\n"
        );
        return false;
    }

    // P2-1: Out-of-range invalid tile counts (src[0]=200, red overflow) with world_valid=nullptr
    // must be safely clamped to [0, 4] with zero pow5 table OOB, crash, or UB.
    std::vector<u8> w_oob(148U, 0U);

    w_oob[0] = 200U;

    w_oob[37U + 4U] = 4U;

    w_oob[37U + 34U] = 200U;

    w_oob[74U + 27U] = 255U;

    const WorldPhysicsBatchResult oob_res =
        compute_world_physics_batch(sp, &syn, 1, w_oob.data(), 1, nullptr, rules);

    if (oob_res.G != 1 || oob_res.K != 1 || oob_res.phys_u32.count != 12U) {
        std::fprintf(stderr, "FAIL[14]: OOB clamp result shape mismatch\n");
        return false;
    }

    for (int o = 0; o < 3; ++o) {
        const UnpackedWorldPhys po =
            unpack_world_phys(oob_res.phys_u32.ptr + static_cast<std::size_t>(o) * 4U);
        if (po.w3 != 0U || po.can_win_34 != 0ULL || po.is_tenpai || po.shanten < 0 ||
            po.shanten > 8 || po.wait_live != 0 || po.dora_plus_red < 0 || po.dora_plus_red > 16) {
            std::fprintf(
                stderr,
                "FAIL[14]: OOB clamp o=%d invariant violation cw=%llx sh=%d wl=%d dr=%d w3=%u\n",
                o,
                static_cast<unsigned long long>(po.can_win_34),
                po.shanten,
                po.wait_live,
                po.dora_plus_red,
                po.w3
            );
            return false;
        }
    }

    const UnpackedWorldPhys p_oob1 = unpack_world_phys(oob_res.phys_u32.ptr + 4U);

    if (p_oob1.dora_plus_red != 1) {
        std::fprintf(
            stderr,
            "FAIL[14]: OOB clamp Opp1 red-5 count expected 1 got %d\n",
            p_oob1.dora_plus_red
        );
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
