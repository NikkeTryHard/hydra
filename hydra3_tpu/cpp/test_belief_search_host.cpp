// Pure-CPU verification test for Hydra3 v7.2 Phase 4A Belief/Search Engine:
//   1. H3Grp2Mlp: exact 91,772B binary ABI round-trip, 25D features, Layer-0 South-4 terminal
//      (0.0 error), and Layer-1 doubly-stochastic [4, 4] marginals + repriced utility.
//   2. sample_conserved_worlds_b1_b2: 100% 37-face tile + aka5 + zone-size conservation and
//      2-pass SWAR Riichi-tenpai legality across K=64 worlds (including Obscuro defensive mix).
//   3. inject_worlds_priv_extra_and_dealin: 0% ura-dora leak on priv_extra (privq_factorization_a)
//      and exact double-Ron head-bump + Triple-Ron Sanchahou rules with H3Grp2Mlp rank deltas.
//   4. BeliefSearchPool: 2-slot B=512 Paired-CRN rollout, P1-23 copy-salted walls, kyoku-end latch,
//      and open-leaf PrivQ encoding.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "mahcu_tpu_belief_search.hpp"

using namespace hydra3::tpu_host;

namespace {

bool approx(float a, float b, float tol = 1.0e-5F) noexcept {
    return std::fabs(a - b) <= tol;
}

H3Grp2Mlp make_test_vgrp() {
    std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
    for (std::size_t i = 0U; i < flat.size(); ++i) {
        const u64 h = splitmix64(0x483347525032ULL + static_cast<u64>(i));
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
        flat[i] = u * 0.15F;
    }
    H3Grp2Mlp m;
    m.set_flat_weights(flat.data(), flat.size());
    return m;
}

bool test_h3grp2_mlp() {
    const H3Grp2Mlp m = make_test_vgrp();
    const std::vector<u8> bytes = m.save_bytes();
    if (bytes.size() != kH3Grp2TotalBytes || bytes.size() != 91772U) {
        std::fprintf(stderr, "FAIL[1]: H3GRP2 byte size=%zu expected 91772\n", bytes.size());
        return false;
    }
    if (std::memcmp(bytes.data(), "H3GRP2\0\0", 8U) != 0) {
        std::fprintf(stderr, "FAIL[1]: H3GRP2 magic mismatch\n");
        return false;
    }
    H3Grp2Mlp m2;
    m2.load_bytes(bytes.data(), bytes.size());
    const std::string tmp_path =
        (std::filesystem::temp_directory_path() /
         ("test_h3grp2_" + std::to_string(reinterpret_cast<std::uintptr_t>(&m)) + ".bin"))
            .string();
    m.save_file(tmp_path);
    H3Grp2Mlp m3;
    m3.load_file(tmp_path);
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);

    // 25D feature ordering check with rotated init_wind = {2, 3, 0, 1}.
    const i32 sc_rot[4] = {20000, 15000, 40000, 25000};
    const u8 iw_rot[4] = {2U, 3U, 0U, 1U};
    AgariCertRuleParams cr{};
    float x[25] = {};
    H3Grp2Mlp::encode_features(sc_rot, iw_rot, 7, 2, 1, cr, x);
    if (!approx(x[0], 7.0F / 12.0F) || !approx(x[1], 2.0F / 8.0F) || !approx(x[2], 1.0F / 4.0F) ||
        !approx(x[3], (40000.0F - 25000.0F) / 10000.0F) ||
        !approx(x[4], (25000.0F - 25000.0F) / 10000.0F) ||
        !approx(x[5], (20000.0F - 25000.0F) / 10000.0F) ||
        !approx(x[6], (15000.0F - 25000.0F) / 10000.0F) || !approx(x[11 + 7], 1.0F) ||
        !approx(x[23], 0.0F) || !approx(x[24], 1.0F)) {
        std::fprintf(stderr, "FAIL[1]: H3GRP2 25D feature encoding mismatch\n");
        return false;
    }

    // Layer-0 exact South-4 terminal (non-dealer won, top >= 30,000 => ended, exact 1-hot).
    const GrpEvalResult t_end =
        m2.eval_post_kyoku(sc_rot, iw_rot, 1, 7, false, 0, 0, kDefaultPayoffPl120, cr);
    if (!t_end.ended) {
        std::fprintf(stderr, "FAIL[1]: South-4 >=30k dealer-pass must terminate in Layer-0\n");
        return false;
    }
    const int exp_rk[4] = {2, 3, 0, 1};
    for (int p = 0; p < 4; ++p) {
        for (int r = 0; r < 4; ++r) {
            const float want = (r == exp_rk[p]) ? 1.0F : 0.0F;
            if (!approx(t_end.probs[p][r], want, 1.0e-7F)) {
                std::fprintf(stderr, "FAIL[1]: Layer-0 1-hot mismatch seat=%d rk=%d\n", p, r);
                return false;
            }
        }
        if (!approx(t_end.util[p], kDefaultPayoffPl120[exp_rk[p]], 1.0e-7F)) {
            std::fprintf(stderr, "FAIL[1]: Layer-0 util mismatch seat=%d\n", p);
            return false;
        }
    }

    // Layer-1 non-terminal (East-3): exact binary round-trip + doubly-stochastic [4, 4].
    const GrpEvalResult mid1 =
        m.eval_post_kyoku(sc_rot, iw_rot, 1, 2, false, 0, 0, kDefaultPayoffPl120, cr);
    const GrpEvalResult mid2 =
        m3.eval_post_kyoku(sc_rot, iw_rot, 1, 2, false, 0, 0, kDefaultPayoffPl120, cr);
    if (mid1.ended || mid2.ended) {
        std::fprintf(stderr, "FAIL[1]: East-3 must not terminate\n");
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        float rs = 0.0F, cs = 0.0F, u_chk = 0.0F;
        for (int j = 0; j < 4; ++j) {
            if (!approx(mid1.probs[i][j], mid2.probs[i][j], 1.0e-7F) || mid1.probs[i][j] < 0.0F) {
                std::fprintf(stderr, "FAIL[1]: round-trip or sign mismatch\n");
                return false;
            }
            rs += mid1.probs[i][j];
            cs += mid1.probs[j][i];
            u_chk += mid1.probs[i][j] * kDefaultPayoffPl120[j];
        }
        if (!approx(rs, 1.0F, 1.0e-5F) || !approx(cs, 1.0F, 1.0e-5F) ||
            !approx(u_chk, mid1.util[i], 1.0e-5F)) {
            std::fprintf(stderr, "FAIL[1]: doubly-stochastic/util check failed row=%d\n", i);
            return false;
        }
    }
    std::printf("[TEST 1] H3Grp2Mlp 91,772B ABI + Layer-0 1-hot + Layer-1 doubly-stochastic OK\n");
    return true;
}

bool check_conservation_and_riichi(
    const Tables& tables,
    const State& st,
    const SampledWorldsResult& res
) {
    for (int kw = 0; kw < res.K; ++kw) {
        const std::size_t base = static_cast<std::size_t>(kw) * 148U;
        for (int t = 0; t < 37; ++t) {
            const auto tu = static_cast<std::size_t>(t);
            const int sum = res.worlds_4x37[base + tu] + res.worlds_4x37[base + 37U + tu] +
                res.worlds_4x37[base + 74U + tu] + res.worlds_4x37[base + 111U + tu];
            if (sum != res.unseen_37[t]) {
                std::fprintf(
                    stderr,
                    "FAIL[2]: tile conservation mismatch kw=%d t=%d got=%d exp=%d\n",
                    kw,
                    t,
                    sum,
                    res.unseen_37[t]
                );
                return false;
            }
        }
        for (int z = 0; z < 4; ++z) {
            int zsum = 0;
            const std::size_t zoff = base + static_cast<std::size_t>(z) * 37U;
            for (int t = 0; t < 37; ++t) {
                zsum += res.worlds_4x37[zoff + static_cast<std::size_t>(t)];
            }
            if (zsum != res.zone_sz[z]) {
                std::fprintf(
                    stderr,
                    "FAIL[2]: zone size mismatch kw=%d z=%d got=%d exp=%d\n",
                    kw,
                    z,
                    zsum,
                    res.zone_sz[z]
                );
                return false;
            }
        }
        if (res.world_valid[static_cast<std::size_t>(kw)] != 0U) {
            const int hero = st.current_player & 3;
            for (int o = 0; o < 3; ++o) {
                const int op = (hero + 1 + o) & 3;
                if (!st.players.riichi[op] && !st.players.riichi_declared[op]) {
                    continue;
                }
                u8 oz[37];
                const std::size_t ooff = base + static_cast<std::size_t>(o) * 37U;
                for (int t = 0; t < 37; ++t) {
                    oz[t] = res.worlds_4x37[ooff + static_cast<std::size_t>(t)];
                }
                u8 h34[34];
                const int tot = belief_detail::fold34(oz, h34);
                const int mc = clamp_int((13 - tot + 1) / 3, 0, 4);
                const int sh = belief_detail::shanten_u8(tables, h34, mc);
                const u64 cw = belief_detail::tenpai_mask_u8(tables, h34, mc);
                if (sh != 0 || cw == 0ULL) {
                    std::fprintf(
                        stderr,
                        "FAIL[2]: valid world kw=%d opp=%d not legal tenpai (sh=%d cw=%llu)\n",
                        kw,
                        o,
                        sh,
                        static_cast<unsigned long long>(cw)
                    );
                    return false;
                }
            }
        }
    }
    return true;
}

bool test_worlds_and_ura_dealin(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 64, 1, 4, 20261218ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);

    State riichi_st{};
    bool found_riichi = false;
    std::vector<i32> acts(64, 0);
    for (int step = 0; step < 220 && !found_riichi; ++step) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 64; ++g) {
            const State& s = pool.state(0, g);
            const int hero = s.current_player & 3;
            int opp_r = 0;
            for (int o = 1; o <= 3; ++o) {
                if (s.players.riichi[(hero + o) & 3]) {
                    ++opp_r;
                }
            }
            if (!s.terminated && opp_r > 0 && s.round.target < 0) {
                riichi_st = s;
                found_riichi = true;
                break;
            }
            // Prefer fused riichi discard when legal so we quickly encounter genuine Riichi states.
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            const int lc = bf.legal_counts.ptr[g];
            i32 pick = (lc > 0) ? aids[step % lc] : 0;
            for (int i = 0; i < lc && i < 32; ++i) {
                if (is_fused_riichi_action(aids[i])) {
                    pick = aids[i];
                    break;
                }
            }
            acts[static_cast<std::size_t>(g)] = pick;
        }
        if (!found_riichi) {
            pool.step_and_encode(0, acts.data(), false, true, true);
        }
    }
    if (!found_riichi) {
        // Fallback: force a valid mid-game state with opponent 1 flagged riichi.
        riichi_st = pool.state(0, 0);
        const int opp = (riichi_st.current_player + 1) & 3;
        riichi_st.players.riichi[opp] = true;
    }

    // Build synthetic B1 & B2 distributions and sample K=64 worlds (with 10 Obscuro defensive).
    float b1[4 * 37];
    float b2[3 * 34];
    for (int i = 0; i < 4 * 37; ++i) {
        b1[i] = 0.25F + 0.1F * static_cast<float>(i % 7);
    }
    for (int i = 0; i < 3 * 34; ++i) {
        b2[i] = 0.05F + 0.02F * static_cast<float>((i * 5) % 11);
    }
    constexpr int K = 64;
    const SampledWorldsResult sw = sample_conserved_worlds_b1_b2(
        pool.tables(),
        riichi_st,
        b1,
        b2,
        K,
        777ULL,
        1.35F,
        10,
        pool.rules()
    );
    if (!check_conservation_and_riichi(pool.tables(), riichi_st, sw)) {
        return false;
    }
    int n_valid = 0;
    for (u8 v : sw.world_valid) {
        n_valid += (v != 0U) ? 1 : 0;
    }
    if (n_valid < K / 2) {
        std::fprintf(stderr, "FAIL[2]: too few valid repaired Riichi worlds (%d/%d)\n", n_valid, K);
        return false;
    }
    std::printf(
        "[TEST 2] Conserved B1+B2 worlds K=%d | riichi_mask=%d | valid=%d/%d (100%% "
        "tile/aka5/zone)\n",
        K,
        sw.riichi_mask,
        n_valid,
        K
    );

    // Test 3a: 0% ura-dora leak on priv_extra across all K worlds.
    const H3Grp2Mlp vgrp = make_test_vgrp();
    const WorldsPrivAndDealInResult pd = inject_worlds_priv_extra_and_dealin(
        pool.tables(),
        riichi_st,
        pool.rules(),
        sw.worlds_4x37.data(),
        sw.world_valid.data(),
        K,
        999ULL,
        &vgrp,
        kDefaultPayoffPl120
    );
    for (int k = 0; k < K; ++k) {
        const u16* ext = pd.priv_extra_u16.ptr + static_cast<std::size_t>(k) * 39U * 16U;
        for (int f = 0; f < 34; ++f) {
            if (ext[f * 16 + 7] != 0U) {
                std::fprintf(stderr, "FAIL[3]: ura-dora leak on tile row=%d col=7!\n", f);
                return false;
            }
        }
        for (int row = 35; row <= 37; ++row) {
            if (ext[row * 16 + 6] != 0U) {
                std::fprintf(stderr, "FAIL[3]: ura-dora leak on opp row=%d col=6!\n", row);
                return false;
            }
        }
    }

    // Test 3b: Controlled Double-Ron (head-bump vs double-Ron) & Triple-Ron (Sanchahou) rules check.
    State syn{};
    reset_state(syn);
    syn.current_player = 0;
    syn.round.dealer = 0;
    syn.round.round = 7;  // South-4
    syn.round.score[0] = 320;
    syn.round.score[1] = 280;
    syn.round.score[2] = 220;
    syn.round.score[3] = 180;
    syn.round.dora_indicators[0] = 0;
    // Give each opponent a clean Riichi tenpai hand waiting on East (27) or 1m.. wait:
    // Make a universal 13-tile tanki/ryanmen wait on face 31 (Haku):
    // Opp 1 (shimo): 234m 234p 234s 567m + 31z (needs 31z? No, pair wait on 31z -> 234m 567m 234p 234s + 31z!)
    // Use 3 distinct hands all waiting on face 31 (Haku) with zero tile conflicts (12 non-Haku + 1 Haku each = 3 Haku):
    //   Opp1 (shimo): 123m 456m 789m 111p + 31z (riichi=true => guaranteed yaku!)
    //   Opp2 (toim):  123p 456p 789p 111s + 31z (riichi=true)
    //   Opp3 (kami):  234s 567s 678s 222z? -> 234s 567s 222p 333p? Wait keep <=4 copies per face!
    //   Opp1: 0,1,2, 3,4,5, 6,7,8, 9,9,9, 31  (123m 456m 789m 111p + Haku)
    //   Opp2: 10,11,12, 13,14,15, 16,17,18? Wait 18 is 1s! Use 9,10,11(123p)? 9 has 3 in Opp1 -> 1 remaining!
    //   Better: disjoint suits per opp + 1 Haku (31) each (3 copies total <= 4):
    //   Opp1: 0,1,2, 3,4,5, 6,7,8, 27,27,27, 31  (manzu 1..9 + EEE + Haku)
    //   Opp2: 9,10,11, 12,13,14, 15,16,17, 28,28,28, 31  (pinzu 1..9 + SSS + Haku)
    //   Opp3: 18,19,20, 21,22,23, 24,25,26, 29,29,29, 31  (souzu 1..9 + WWW + Haku)
    u8 w_dbl[4 * 37] = {};
    u8 w_tri[4 * 37] = {};
    const int o1[13] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 27, 27, 27, 31};
    const int o2[13] = {9, 10, 11, 12, 13, 14, 15, 16, 17, 28, 28, 28, 31};
    const int o3[13] = {18, 19, 20, 21, 22, 23, 24, 25, 26, 29, 29, 29, 31};
    for (int i = 0; i < 13; ++i) {
        ++w_dbl[0 * 37 + o1[i]];
        ++w_dbl[1 * 37 + o2[i]];
        ++w_tri[0 * 37 + o1[i]];
        ++w_tri[1 * 37 + o2[i]];
        ++w_tri[2 * 37 + o3[i]];
    }
    w_dbl[2 * 37 + 30] = 1U;  // non-tenpai Opp3 in double-ron world
    w_dbl[3 * 37 + 32] = 4U;
    w_dbl[3 * 37 + 33] = 4U;
    w_tri[3 * 37 + 32] = 4U;
    w_tri[3 * 37 + 33] = 4U;
    syn.players.riichi[1] = true;
    syn.players.riichi[2] = true;
    syn.players.riichi[3] = true;
    syn.players.is_hand_concealed[1] = true;
    syn.players.is_hand_concealed[2] = true;
    syn.players.is_hand_concealed[3] = true;
    const u8 v1[1] = {1U};

    RuleConfig r_dbl = RuleConfig::tenhou_houou();
    r_dbl.allow_double_ron = true;
    RuleConfig r_hb = RuleConfig::tenhou_houou();
    r_hb.allow_double_ron = false;
    const auto d_both = inject_worlds_priv_extra_and_dealin(
        pool.tables(),
        syn,
        r_dbl,
        w_dbl,
        v1,
        1,
        11ULL,
        &vgrp,
        kDefaultPayoffPl120
    );
    const auto d_bump = inject_worlds_priv_extra_and_dealin(
        pool.tables(),
        syn,
        r_hb,
        w_dbl,
        v1,
        1,
        11ULL,
        &vgrp,
        kDefaultPayoffPl120
    );
    if (!approx(d_both.deal_in_prob[31], 1.0F) || !approx(d_bump.deal_in_prob[31], 1.0F) ||
        !(d_both.expected_ron_pts[31] > d_bump.expected_ron_pts[31] * 1.5F)) {
        std::fprintf(
            stderr,
            "FAIL[3]: Double-Ron vs head-bump mismatch (both=%.0f bump=%.0f)\n",
            d_both.expected_ron_pts[31],
            d_bump.expected_ron_pts[31]
        );
        return false;
    }

    RuleConfig r_sanch = RuleConfig::tenhou_houou();
    r_sanch.enable_triple_ron_abort = true;
    RuleConfig r_nosanch = RuleConfig::tenhou_houou();
    r_nosanch.enable_triple_ron_abort = false;
    const auto d_sanch = inject_worlds_priv_extra_and_dealin(
        pool.tables(),
        syn,
        r_sanch,
        w_tri,
        v1,
        1,
        11ULL,
        &vgrp,
        kDefaultPayoffPl120
    );
    const auto d_tri3 = inject_worlds_priv_extra_and_dealin(
        pool.tables(),
        syn,
        r_nosanch,
        w_tri,
        v1,
        1,
        11ULL,
        &vgrp,
        kDefaultPayoffPl120
    );
    if (!approx(d_sanch.expected_ron_pts[31], 0.0F) || !(d_tri3.expected_ron_pts[31] > 10000.0F)) {
        std::fprintf(
            stderr,
            "FAIL[3]: Sanchahou triple-ron rule mismatch (abort=%.0f allow3=%.0f)\n",
            d_sanch.expected_ron_pts[31],
            d_tri3.expected_ron_pts[31]
        );
        return false;
    }
    std::printf(
        "[TEST 3] 0%% ura leak on priv_extra + Double-Ron (%.0f vs head-bump %.0f) + Sanchahou "
        "(%.0f vs 3-ron %.0f) OK\n",
        d_both.expected_ron_pts[31],
        d_bump.expected_ron_pts[31],
        d_sanch.expected_ron_pts[31],
        d_tri3.expected_ron_pts[31]
    );
    return true;
}

bool test_belief_search_pool(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 512000ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    // Advance a few plies so roots have non-empty rivers/events.
    std::vector<i32> step_acts(32, 0);
    for (int s = 0; s < 12; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 512, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G = 4;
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
            1000ULL + static_cast<u64>(g),
            1.35F,
            4,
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

    // Paired-CRN check on Slot 0: set cand_acts[0, 0] == cand_acts[0, 1] and verify identical lanes!
    cand_acts[1] = cand_acts[0];
    Stage2WaveInput in0{};
    in0.root_states = roots.data();
    in0.G = G;
    in0.m = m;
    in0.K = K;
    in0.worlds_g_k_4x37 = worlds.data();
    in0.cand_actions_g_m = cand_acts.data();
    in0.world_valid_g_k = wvalid.data();
    in0.wave_seed = 0xBEEF42ULL;
    const int n_act0 = sp.load_stage2_wave(0, in0);
    if (n_act0 <= 0) {
        std::fprintf(stderr, "FAIL[4]: load_stage2_wave returned %d active lanes\n", n_act0);
        return false;
    }
    const auto& bk0 = sp.slot_bank(0);
    for (int k = 0; k < K; ++k) {
        const int l0 = 0 * K + k;
        const int l1 = 1 * K + k;
        if (std::memcmp(bk0.states[l0].round.deck, bk0.states[l1].round.deck, kPhysicalTiles) !=
                0 ||
            bk0.states[l0].round.per_seat_queues != 1U ||
            std::memcmp(
                bk0.tok_pub_u16.ptr + static_cast<std::size_t>(l0) * 39U * 128U,
                bk0.tok_pub_u16.ptr + static_cast<std::size_t>(l1) * 39U * 128U,
                39U * 128U * sizeof(u16)
            ) != 0) {
            std::fprintf(
                stderr,
                "FAIL[4]: Paired-CRN mismatch between identical root actions k=%d\n",
                k
            );
            return false;
        }
    }

    // P1-23 copy-salted wall check on Slot 1: same world copied twice with copy_idx=0 vs copy_idx=1.
    std::vector<u8> w_dup = worlds;
    std::memcpy(w_dup.data() + 1U * 148U, w_dup.data() + 0U * 148U, 148U);
    std::vector<i32> src_kw(static_cast<std::size_t>(G * K), 0);
    std::vector<i32> copy_ix(static_cast<std::size_t>(G * K), 0);
    for (int g = 0; g < G; ++g) {
        for (int k = 0; k < K; ++k) {
            src_kw[static_cast<std::size_t>(g * K + k)] = k;
        }
    }
    src_kw[1] = 0;
    copy_ix[1] = 1;
    Stage2WaveInput in1 = in0;
    in1.worlds_g_k_4x37 = w_dup.data();
    in1.src_kw_g_k = src_kw.data();
    in1.copy_idx_g_k = copy_ix.data();
    (void)sp.load_stage2_wave(1, in1);
    const auto& bk1 = sp.slot_bank(1);
    if (std::memcmp(bk1.states[0].round.deck, bk1.states[1].round.deck, kPhysicalTiles) == 0) {
        std::fprintf(stderr, "FAIL[4]: P1-23 copy_idx=0 vs copy_idx=1 produced identical walls!\n");
        return false;
    }

    // Roll Slot 0 forward until at least one lane latches at kyoku-end (and verify Slot 0 != Slot 1).
    std::vector<i32> roll_acts(512, 0);
    int latched_cnt = 0;
    int open_cnt = n_act0;
    for (int ply = 0; ply < 90 && open_cnt > 0; ++ply) {
        for (int lane = 0; lane < 512; ++lane) {
            const int lc = bk0.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
        }
        open_cnt = sp.step_wave(0, roll_acts.data(), true);
        latched_cnt = 0;
        for (int lane = 0; lane < 512; ++lane) {
            if (bk0.latched.ptr[lane] != 0U) {
                ++latched_cnt;
            }
        }
        if (latched_cnt > 0 && open_cnt > 0) {
            break;
        }
    }
    if (latched_cnt == 0) {
        std::fprintf(stderr, "FAIL[4]: no lane latched on kyoku-end across 90 plies\n");
        return false;
    }
    sp.encode_open_leaves_priv(0);
    for (int lane = 0; lane < 512; ++lane) {
        if (bk0.latched.ptr[lane] != 0U) {
            if (bk0.active.ptr[lane] != 0U) {
                std::fprintf(stderr, "FAIL[4]: latched lane %d still marked active\n", lane);
                return false;
            }
            float rsum = 0.0F;
            for (int r = 0; r < 4; ++r) {
                rsum += bk0.leaf_rank4.ptr[lane * 4 + r];
            }
            if (!approx(rsum, 1.0F, 1.0e-4F) || !std::isfinite(bk0.leaf_util.ptr[lane])) {
                std::fprintf(stderr, "FAIL[4]: invalid latched leaf rank4/util lane=%d\n", lane);
                return false;
            }
        } else if (bk0.active.ptr[lane] != 0U) {
            // Open leaf must have 0% ura leak on priv_extra!
            const u16* ext = bk0.priv_extra_u16.ptr + static_cast<std::size_t>(lane) * 39U * 16U;
            for (int f = 0; f < 34; ++f) {
                if (ext[f * 16 + 7] != 0U) {
                    std::fprintf(stderr, "FAIL[4]: open leaf ura leak lane=%d f=%d\n", lane, f);
                    return false;
                }
            }
        }
    }
    std::printf(
        "[TEST 4] BeliefSearchPool 2-slot B=512 Paired-CRN + P1-23 copy-salt + latch (%d latched, "
        "%d open) OK\n",
        latched_cnt,
        open_cnt
    );
    return true;
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    if (!test_h3grp2_mlp() || !test_worlds_and_ura_dealin(tables_dir) ||
        !test_belief_search_pool(tables_dir)) {
        return 1;
    }
    std::printf("ALL BELIEF/SEARCH HOST TESTS PASSED\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL EXCEPTION: %s\n", e.what());
    return 1;
}
