// Pure-CPU verification test for Hydra3 v7.2 Phase 4A Belief/Search Engine:
//   1. H3Grp2Mlp: exact 91,772B binary ABI round-trip, 25D features, Layer-0 South-4 terminal
//      (0.0 error), and Layer-1 doubly-stochastic [4, 4] marginals + repriced utility.
//   2. sample_conserved_worlds_b1_b2: 100% 37-face tile + aka5 + zone-size conservation and
//      2-pass SWAR Riichi-tenpai legality across K=64 worlds (including Obscuro defensive mix).
//   3. inject_worlds_priv_extra_and_dealin: 0% ura-dora leak on priv_extra (privq_factorization_a)
//      and exact double-Ron head-bump + Triple-Ron Sanchahou rules with H3Grp2Mlp rank deltas.
//   4. BeliefSearchPool: 2-slot B=512 Paired-CRN rollout, P1-23 copy-salted walls, kyoku-end latch,
//      and open-leaf PrivQ encoding.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "ext_eval_pool_tpu.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu_tpu_belief_search.hpp"
#include "v8_rank_cube_batch.hpp"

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

bool compare_flat_pub_lanes(
    const FlatPartBuffer& fb,
    const SearchSlotBank& ref_bk,
    int bucket,
    int n_ref_lanes,
    const char* tag
) {
    const FlatPartLayout exp_L = compute_flat_part_layout(bucket, 0);
    if (fb.layout.total_words != exp_L.total_words) {
        std::fprintf(
            stderr,
            "FAIL[%s]: layout total_words=%zu expected %zu\n",
            tag,
            fb.layout.total_words,
            exp_L.total_words
        );
        return false;
    }
    const u32* base = fb.flat_u32.ptr;
    const auto bu = static_cast<std::size_t>(bucket);
    const auto* tok_p = reinterpret_cast<const u16*>(base + exp_L.maj_tok_u16.start);
    const u32* ev_p = base + exp_L.maj_ev_u32.start;
    const auto* db_p = reinterpret_cast<const i8*>(base + exp_L.maj_desc_bk_i8.start);
    const auto* el_p = reinterpret_cast<const i32*>(base + exp_L.meta_i32.start);
    const auto* lc_p = reinterpret_cast<const i32*>(base + exp_L.meta_i32.start + bu);

    for (int lane = 0; lane < bucket; ++lane) {
        const auto lu = static_cast<std::size_t>(lane);
        if (lane < n_ref_lanes) {
            if (std::memcmp(
                    tok_p + lu * 39U * 128U,
                    ref_bk.tok_pub_u16.ptr + lu * 39U * 128U,
                    39U * 128U * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[%s]: tok_pub mismatch lane=%d\n", tag, lane);
                return false;
            }
            if (std::memcmp(ev_p + lu * 72U, ref_bk.events_u32.ptr + lu * 72U, 72U * sizeof(u32)) !=
                0) {
                std::fprintf(stderr, "FAIL[%s]: events_u32 mismatch lane=%d\n", tag, lane);
                return false;
            }
            if (std::memcmp(
                    db_p + lu * 32U * 16U,
                    ref_bk.desc_bk.ptr + lu * 32U * 16U,
                    32U * 16U
                ) != 0) {
                std::fprintf(stderr, "FAIL[%s]: desc_bk mismatch lane=%d\n", tag, lane);
                return false;
            }
            if (el_p[lu] != ref_bk.event_lens.ptr[lu] || lc_p[lu] != ref_bk.legal_counts.ptr[lu]) {
                std::fprintf(
                    stderr,
                    "FAIL[%s]: meta mismatch lane=%d el=(%d vs %d) lc=(%d vs %d)\n",
                    tag,
                    lane,
                    el_p[lu],
                    ref_bk.event_lens.ptr[lu],
                    lc_p[lu],
                    ref_bk.legal_counts.ptr[lu]
                );
                return false;
            }
        } else {
            for (std::size_t i = 0U; i < 39U * 128U; ++i) {
                if (tok_p[lu * 39U * 128U + i] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad tok_pub non-zero lane=%d\n", tag, lane);
                    return false;
                }
            }
            for (std::size_t i = 0U; i < 72U; ++i) {
                if (ev_p[lu * 72U + i] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad events_u32 non-zero lane=%d\n", tag, lane);
                    return false;
                }
            }
            for (std::size_t i = 0U; i < 32U * 16U; ++i) {
                if (db_p[lu * 32U * 16U + i] != 0) {
                    std::fprintf(stderr, "FAIL[%s]: pad desc_bk non-zero lane=%d\n", tag, lane);
                    return false;
                }
            }
            if (el_p[lu] != 0 || lc_p[lu] != 1) {
                std::fprintf(
                    stderr,
                    "FAIL[%s]: pad meta mismatch lane=%d el=%d lc=%d\n",
                    tag,
                    lane,
                    el_p[lu],
                    lc_p[lu]
                );
                return false;
            }
        }
    }
    return true;
}

bool test_zero_copy_active_bucket_pub(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 987654ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(32, 0);
    for (int s = 0; s < 14; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 2048, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G_max = 16;
    constexpr int m = 4;
    constexpr int K = 32;
    std::vector<State> roots(G_max);
    std::vector<u8> worlds(static_cast<std::size_t>(G_max * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G_max * K), 1U);
    std::vector<i32> cand_acts(static_cast<std::size_t>(G_max * m), -1);
    const auto& bf = pool.buffers(0);
    for (int g = 0; g < G_max; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
        const auto sw = sample_conserved_worlds_b1_b2(
            sp.tables(),
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            K,
            2000ULL + static_cast<u64>(g),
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

    // Subwave: G=3, m=4, K=32 -> 384 active lanes packed into active_bucket=512 vs 0 (2048).
    Stage2WaveInput in_sub{};
    in_sub.root_states = roots.data();
    in_sub.G = 3;
    in_sub.m = m;
    in_sub.K = K;
    in_sub.worlds_g_k_4x37 = worlds.data();
    in_sub.cand_actions_g_m = cand_acts.data();
    in_sub.world_valid_g_k = wvalid.data();
    in_sub.wave_seed = 0x512CAFEULL;

    const int n_act0 = sp.load_stage2_wave(0, in_sub, 512);
    const int n_act1 = sp.load_stage2_wave(1, in_sub, 0);
    const auto& bk0 = sp.slot_bank(0);
    const auto& bk1 = sp.slot_bank(1);
    if (n_act0 != n_act1 || bk0.active_pub_bucket != 512 || bk1.active_pub_bucket != 2048) {
        std::fprintf(
            stderr,
            "FAIL[5]: active/bucket mismatch act=(%d vs %d) ab=(%d vs %d)\n",
            n_act0,
            n_act1,
            bk0.active_pub_bucket,
            bk1.active_pub_bucket
        );
        return false;
    }

    // Verify true zero-copy pointer identity on Slot 0 and parallel fallback parity on Slot 1.
    const FlatPartBuffer& fb0 = sp.pack_slot_flat_pub_u32(0, 512);
    const FlatPartBuffer& fb1_512 = sp.pack_slot_flat_pub_u32(1, 512);
    if (&fb0 != &bk0.flat_pub || fb0.flat_u32.ptr != bk0.flat_pub.flat_u32.ptr ||
        &fb1_512 == &bk1.flat_pub) {
        std::fprintf(stderr, "FAIL[5]: zero-copy / fallback buffer identity check failed\n");
        return false;
    }
    if (fb0.layout.total_words != fb1_512.layout.total_words ||
        std::memcmp(fb0.flat_u32.ptr, fb1_512.flat_u32.ptr, fb0.layout.total_words * sizeof(u32)) !=
            0) {
        std::fprintf(stderr, "FAIL[5]: initial active_bucket=512 flat_u32 mismatch vs cap=2048\n");
        return false;
    }
    if (!compare_flat_pub_lanes(fb0, bk1, 512, 512, "5a-init512")) {
        return false;
    }

    // Requesting bucket > active_pub_bucket (1024 > 512) must copy [0..512) and cleanly pad tail.
    const FlatPartBuffer& fb0_1024 = sp.pack_slot_flat_pub_u32(0, 1024);
    if (!compare_flat_pub_lanes(fb0_1024, bk1, 1024, 512, "5b-up1024")) {
        return false;
    }

    // Step 12 plies on both slots and verify bit-exact parity + zero slice overwrite every ply.
    std::vector<i32> roll_acts(2048, 0);
    for (int ply = 0; ply < 12; ++ply) {
        for (int lane = 0; lane < 384; ++lane) {
            const int lc = bk1.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? ((ply + lane) % lc) : 0;
        }
        const int a0 = sp.step_wave(0, roll_acts.data(), true);
        const int a1 = sp.step_wave(1, roll_acts.data(), true);
        if (a0 != a1) {
            std::fprintf(stderr, "FAIL[5]: ply=%d n_active mismatch (%d vs %d)\n", ply, a0, a1);
            return false;
        }
        const FlatPartBuffer& p0 = sp.pack_slot_flat_pub_u32(0, 512);
        const FlatPartBuffer& p1 = sp.pack_slot_flat_pub_u32(1, 512);
        if (&p0 != &bk0.flat_pub ||
            std::memcmp(p0.flat_u32.ptr, p1.flat_u32.ptr, p0.layout.total_words * sizeof(u32)) !=
                0) {
            std::fprintf(stderr, "FAIL[5]: ply=%d flat_pub_u32 diverged (slice overwrite!)\n", ply);
            return false;
        }
        if (std::memcmp(bk0.active.ptr, bk1.active.ptr, 512U) != 0 ||
            std::memcmp(bk0.latched.ptr, bk1.latched.ptr, 512U) != 0 ||
            std::memcmp(bk0.leaf_util.ptr, bk1.leaf_util.ptr, 512U * sizeof(float)) != 0 ||
            std::memcmp(bk0.leaf_rank4.ptr, bk1.leaf_rank4.ptr, 512U * 4U * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL[5]: ply=%d leaf/latch metadata mismatch\n", ply);
            return false;
        }
    }

    // Clamp check: active_bucket=256 < total=384 must safely clamp up to capacity=2048.
    (void)sp.load_stage2_wave(0, in_sub, 256);
    if (bk0.active_pub_bucket != 2048) {
        std::fprintf(
            stderr,
            "FAIL[5]: active_bucket=256 < total=384 did not clamp to 2048 (got %d)\n",
            bk0.active_pub_bucket
        );
        return false;
    }

    // Switch back up to full 2048-lane wave (G=16, m=4, K=32) with active_bucket=2048 vs 0.
    Stage2WaveInput in_full = in_sub;
    in_full.G = G_max;
    in_full.wave_seed = 0x2048BEEFULL;
    const int fa0 = sp.load_stage2_wave(0, in_full, 2048);
    const int fa1 = sp.load_stage2_wave(1, in_full, 0);
    if (fa0 != fa1 || bk0.active_pub_bucket != 2048 || bk1.active_pub_bucket != 2048) {
        std::fprintf(stderr, "FAIL[5]: switch back to 2048 wave failed\n");
        return false;
    }
    for (int ply = 0; ply < 4; ++ply) {
        for (int lane = 0; lane < 2048; ++lane) {
            const int lc = bk1.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? ((ply + lane) % lc) : 0;
        }
        if (sp.step_wave(0, roll_acts.data(), true) != sp.step_wave(1, roll_acts.data(), true)) {
            std::fprintf(stderr, "FAIL[5]: 2048 wave ply=%d n_active mismatch\n", ply);
            return false;
        }
    }
    const FlatPartBuffer& f0 = sp.pack_slot_flat_pub_u32(0, 2048);
    const FlatPartBuffer& f1 = sp.pack_slot_flat_pub_u32(1, 2048);
    if (&f0 != &bk0.flat_pub ||
        std::memcmp(f0.flat_u32.ptr, f1.flat_u32.ptr, f0.layout.total_words * sizeof(u32)) != 0) {
        std::fprintf(stderr, "FAIL[5]: switch back to 2048 flat_u32 mismatch\n");
        return false;
    }

    // Switch back down to active_bucket=512 and confirm tail [512..2048) non-pub arrays are clean.
    (void)sp.load_stage2_wave(0, in_sub, 512);
    for (int lane = 512; lane < 2048; ++lane) {
        if (bk0.active.ptr[lane] != 0U || bk0.latched.ptr[lane] != 0U ||
            bk0.latched_term.ptr[lane] != 0U || bk0.leaf_util.ptr[lane] != 0.0F ||
            bk0.root_seat.ptr[lane] != 0 || bk0.actor_seat.ptr[lane] != 0 ||
            bk0.cand_action_id_bk.ptr[lane * 32] != -1) {
            std::fprintf(stderr, "FAIL[5]: stale non-pub tail after 2048->512 lane=%d\n", lane);
            return false;
        }
    }

    std::printf(
        "[TEST 5] H1 zero-copy active_bucket=512 vs 2048 + 12-ply step + 512->2048->512 switch OK\n"
    );
    return true;
}

bool test_parallel_boot_pack_and_indexed(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 314159ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(32, 0);
    for (int s = 0; s < 10; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 1024, 4);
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
            3000ULL + static_cast<u64>(g),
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

    Stage2WaveInput in{};
    in.root_states = roots.data();
    in.G = G;
    in.m = m;
    in.K = K;
    in.worlds_g_k_4x37 = worlds.data();
    in.cand_actions_g_m = cand_acts.data();
    in.world_valid_g_k = wvalid.data();
    in.wave_seed = 0xB0071234ULL;

    (void)sp.load_stage2_wave(0, in, 512);
    const auto& bk = sp.slot_bank(0);
    std::vector<i32> roll_acts(512, 0);
    for (int ply = 0; ply < 8; ++ply) {
        for (int lane = 0; lane < 384; ++lane) {
            const int lc = bk.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
        }
        (void)sp.step_wave(0, roll_acts.data(), true);
    }
    sp.encode_open_leaves_priv(0);

    auto check_boot_lane =
        [&](const FlatBootBuffer& fb, int dst_i, int src_lane, const char* tag) -> bool {
        const auto& L = fb.layout;
        const u32* base = fb.flat_u32.ptr;
        const auto bu = static_cast<std::size_t>(L.bsz);
        const auto di = static_cast<std::size_t>(dst_i);
        const auto* tok_p = reinterpret_cast<const u16*>(base + L.tok_pub_u16.start);
        const auto* priv_p = reinterpret_cast<const u16*>(base + L.priv_extra_u16.start);
        const u32* ev_p = base + L.ev_u32.start;
        const auto* el_p = reinterpret_cast<const i32*>(base + L.meta_i32.start);
        const auto* rh_p = reinterpret_cast<const i32*>(base + L.meta_i32.start + bu);
        if (src_lane >= 0) {
            const auto su = static_cast<std::size_t>(src_lane);
            if (std::memcmp(
                    tok_p + di * 39U * 128U,
                    bk.tok_pub_u16.ptr + su * 39U * 128U,
                    39U * 128U * sizeof(u16)
                ) != 0 ||
                std::memcmp(
                    priv_p + di * 39U * 16U,
                    bk.priv_extra_u16.ptr + su * 39U * 16U,
                    39U * 16U * sizeof(u16)
                ) != 0 ||
                std::memcmp(ev_p + di * 72U, bk.events_u32.ptr + su * 72U, 72U * sizeof(u32)) !=
                    0) {
                std::fprintf(
                    stderr,
                    "FAIL[%s]: payload mismatch dst=%d src=%d\n",
                    tag,
                    dst_i,
                    src_lane
                );
                return false;
            }
            const i32 exp_rh = (bk.root_seat.ptr[su] - bk.actor_seat.ptr[su]) & 3;
            if (el_p[di] != bk.event_lens.ptr[su] || rh_p[di] != exp_rh) {
                std::fprintf(
                    stderr,
                    "FAIL[%s]: meta mismatch dst=%d src=%d el=(%d vs %d) rh=(%d vs %d)\n",
                    tag,
                    dst_i,
                    src_lane,
                    el_p[di],
                    bk.event_lens.ptr[su],
                    rh_p[di],
                    exp_rh
                );
                return false;
            }
        } else {
            for (std::size_t k = 0U; k < 39U * 128U; ++k) {
                if (tok_p[di * 39U * 128U + k] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad tok non-zero dst=%d\n", tag, dst_i);
                    return false;
                }
            }
            for (std::size_t k = 0U; k < 39U * 16U; ++k) {
                if (priv_p[di * 39U * 16U + k] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad priv non-zero dst=%d\n", tag, dst_i);
                    return false;
                }
            }
            for (std::size_t k = 0U; k < 72U; ++k) {
                if (ev_p[di * 72U + k] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad ev non-zero dst=%d\n", tag, dst_i);
                    return false;
                }
            }
            if (el_p[di] != 0 || rh_p[di] != 0) {
                std::fprintf(stderr, "FAIL[%s]: pad meta non-zero dst=%d\n", tag, dst_i);
                return false;
            }
        }
        return true;
    };

    // 1. Parallel pack_slot_flat_boot_u32(0, 512) bit-exact check.
    const FlatBootBuffer& fb512 = sp.pack_slot_flat_boot_u32(0, 512);
    for (int i = 0; i < 512; ++i) {
        if (!check_boot_lane(fb512, i, i, "6a-boot512")) {
            return false;
        }
    }

    // 2. pack_slot_flat_boot_u32(0, 1024) when active_pub_bucket=512 -> [0..512) copy + [512..1024) zero.
    const FlatBootBuffer& fb1024 = sp.pack_slot_flat_boot_u32(0, 1024);
    for (int i = 0; i < 1024; ++i) {
        if (!check_boot_lane(fb1024, i, (i < 512) ? i : -1, "6b-boot1024")) {
            return false;
        }
    }

    // 3. Parallel pack_slot_flat_boot_indexed_u32 with non-contiguous reversed open-lane subset.
    std::vector<i32> sel;
    for (int lane = 383; lane >= 0; lane -= 2) {
        sel.push_back(lane);
    }
    const int n_sel =
        static_cast<int>(sel.size());  // 192 lanes (>= 64 -> parallel, < 256 -> padded!)
    const FlatBootBuffer& fb_idx = sp.pack_slot_flat_boot_indexed_u32(0, sel.data(), n_sel, 256);
    for (int i = 0; i < 256; ++i) {
        const int src = (i < n_sel) ? sel[static_cast<std::size_t>(i)] : -1;
        if (!check_boot_lane(fb_idx, i, src, "6c-boot-idx")) {
            return false;
        }
    }

    // 4. Bounds safety: lane_id >= active_pub_bucket (512) must throw out_of_range on both indexed packers.
    const i32 oob_id = 512;
    bool pub_threw = false;
    bool boot_threw = false;
    try {
        (void)sp.pack_slot_flat_pub_indexed_u32(0, &oob_id, 1, 64);
    } catch (const std::out_of_range&) {
        pub_threw = true;
    }
    try {
        (void)sp.pack_slot_flat_boot_indexed_u32(0, &oob_id, 1, 64);
    } catch (const std::out_of_range&) {
        boot_threw = true;
    }
    if (!pub_threw || !boot_threw) {
        std::fprintf(
            stderr,
            "FAIL[6]: OOB active_pub_bucket guard failed (pub=%d boot=%d)\n",
            pub_threw ? 1 : 0,
            boot_threw ? 1 : 0
        );
        return false;
    }

    std::printf(
        "[TEST 6] Parallel pack_slot_flat_boot_u32 (512/1024) + indexed (%d->256) + OOB guards "
        "OK\n",
        n_sel
    );
    return true;
}

bool test_extract_true_worlds_batch(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 64, 1, 4, 20261219ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);

    std::vector<State> roots;
    roots.reserve(64U);
    std::vector<i32> acts(64, 0);
    for (int step = 0; step < 50 && roots.size() < 64U; ++step) {
        const auto& bf = pool.buffers(0);
        if (step == 10 || step == 22 || step == 35 || step == 48) {
            for (int g = 0; g < 64 && roots.size() < 64U; ++g) {
                const State& st = pool.state(0, g);
                if (!st.terminated && (g % 4 == (step % 4))) {
                    roots.push_back(st);
                }
            }
        }
        for (int g = 0; g < 64; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            // Pick diverse actions including calls/melds/riichi to stress red-5 & meld accounting.
            acts[static_cast<std::size_t>(g)] = (lc > 0) ? aids[(step * 3 + g) % lc] : 0;
        }
        pool.step_and_encode(0, acts.data(), false, true, true);
    }
    if (roots.size() < 32U) {
        std::fprintf(stderr, "FAIL[7]: collected only %zu live roots\n", roots.size());
        return false;
    }

    const int G = static_cast<int>(roots.size());
    const ExtractTrueWorldsBatchResult res = extract_true_worlds_batch(roots, pool.rules());
    if (res.G != G) {
        std::fprintf(stderr, "FAIL[7]: result G=%d expected %d\n", res.G, G);
        return false;
    }

    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const State& root = roots[gu];
        if (res.world_valid.ptr[gu] != 1U) {
            std::fprintf(stderr, "FAIL[7]: live state g=%d marked invalid\n", g);
            return false;
        }
        const u8* w4 = res.worlds_4x37.ptr + gu * 148U;

        // 1. Exact bit-for-bit parity against encode_priv_extra_v72's b1_cd1_u8 target.
        u16 dummy_priv[39 * 16];
        u8 b1_ref[4 * 37] = {};
        encode_priv_extra_v72(
            pool.tables(),
            root,
            dummy_priv,
            b1_ref,
            nullptr,
            nullptr,
            &pool.rules(),
            true
        );
        if (std::memcmp(w4, b1_ref, 148U) != 0) {
            std::fprintf(stderr, "FAIL[7]: worlds_4x37 != b1_cd1_u8 parity mismatch g=%d\n", g);
            return false;
        }

        // 2. Explicit 37-tile red-separated conservation check against total 4 copies per tile.
        const int hero = root.current_player & 3;
        int total_37[37] = {};
        for (int t = 0; t < 37; ++t) {
            total_37[t] = static_cast<int>(root.players.hand_with_red[hero][t]);
            for (int z = 0; z < 4; ++z) {
                total_37[t] += static_cast<int>(w4[z * 37 + t]);
            }
        }
        auto add_vis = [&](int t) {
            if (t >= 0 && t < 37) {
                ++total_37[t];
            }
        };
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            add_vis(root.round.dora_indicators[i]);
        }
        for (int p = 0; p < kPlayers; ++p) {
            for (int i = 0; i < std::min<int>(root.players.discard_counts[p], kMaxRiverTiles);
                 ++i) {
                const u16 e = root.players.river[p][i];
                if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                    add_vis(static_cast<int>(e & kRiverTileMask));
                }
            }
            for (int m = 0; m < std::min<int>(root.players.meld_counts[p], kMaxMelds); ++m) {
                const u16 mw = root.players.melds[p][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                const int tf = meld_target_type(mw);
                const bool red = pool.rules().use_red_fives && meld_contains_red(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    for (int k = 0; k < 3; ++k) {
                        add_vis((red && is_five_type(lo + k)) ? to_red(lo + k) : (lo + k));
                    }
                } else {
                    for (int k = 0; k < (meld_is_kan(mw) ? 4 : 3); ++k) {
                        add_vis((k == 0 && red && is_five_type(tf)) ? to_red(tf) : tf);
                    }
                }
            }
        }
        for (int t = 0; t < 37; ++t) {
            const int exp_cnt = (t >= 34) ? 1 : ((t == 4 || t == 13 || t == 22) ? 3 : 4);
            if (total_37[t] != exp_cnt) {
                std::fprintf(
                    stderr,
                    "FAIL[7]: conservation mismatch g=%d t=%d got=%d exp=%d\n",
                    g,
                    t,
                    total_37[t],
                    exp_cnt
                );
                return false;
            }
        }

        // 3. Round-trip identity through inject_world_into_state_cpu after scrambling opponent hands.
        State rt = root;
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (hero + rel) & 3;
            std::memset(rt.players.hand[opp], 0, kTileTypes);
            std::memset(rt.players.hand_with_red[opp], 0, kTileTypesWithRed);
            std::fill_n(rt.players.hand_ids[opp], kMaxHandTiles, static_cast<i8>(-1));
            std::memset(rt.players.can_win[opp], 0, kTileTypes);
        }
        inject_world_into_state_cpu(
            pool.tables(),
            pool.rules(),
            rt,
            hero,
            w4,
            123456ULL + static_cast<u64>(g),
            false
        );
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (hero + rel) & 3;
            if (std::memcmp(
                    rt.players.hand_with_red[opp],
                    root.players.hand_with_red[opp],
                    kTileTypesWithRed
                ) != 0 ||
                std::memcmp(rt.players.hand[opp], root.players.hand[opp], kTileTypes) != 0 ||
                std::memcmp(rt.players.can_win[opp], root.players.can_win[opp], kTileTypes) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[7]: inject_world_into_state_cpu round-trip mismatch g=%d opp=%d\n",
                    g,
                    opp
                );
                return false;
            }
        }
    }

    // 4. Edge cases: empty batch and terminated state.
    const std::vector<State> empty_roots;
    const ExtractTrueWorldsBatchResult empty_res = extract_true_worlds_batch(empty_roots);
    if (empty_res.G != 0) {
        std::fprintf(stderr, "FAIL[7]: empty batch returned G=%d\n", empty_res.G);
        return false;
    }
    State term_st = roots[0];
    term_st.terminated = true;
    const ExtractTrueWorldsBatchResult term_res =
        extract_true_worlds_batch(&term_st, 1, pool.rules());
    if (term_res.G != 1 || term_res.world_valid.ptr[0] != 0U) {
        std::fprintf(stderr, "FAIL[7]: terminated state must return world_valid=0\n");
        return false;
    }

    std::printf(
        "[TEST 7] extract_true_worlds_batch G=%d (100%% 37-tile conservation + b1_cd1_u8 + "
        "inject round-trip) OK\n",
        G
    );
    return true;
}

bool test_step_wave_skip_hero_turn(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 424242ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(32, 0);
    for (int s = 0; s < 10; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((s + g) % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 256, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G = 8;
    constexpr int m = 2;
    constexpr int K = 16;
    constexpr int N = G * m * K;  // 256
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
            4000ULL + static_cast<u64>(g),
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
    in.wave_seed = 0xC4A119ULL;

    (void)sp.load_stage2_wave(0, in, N);
    const auto& bk = sp.slot_bank(0);
    std::vector<i32> roll_acts(N, 0);

    // Step normally until we have both Hero-turn and non-Hero-turn active lanes.
    int hero_act = 0;
    int nonhero_act = 0;
    for (int ply = 0; ply < 20; ++ply) {
        hero_act = 0;
        nonhero_act = 0;
        for (int lane = 0; lane < N; ++lane) {
            if (bk.active.ptr[lane] != 0U) {
                if (bk.actor_seat.ptr[lane] == bk.root_seat.ptr[lane]) {
                    ++hero_act;
                } else {
                    ++nonhero_act;
                }
            }
        }
        if (hero_act > 0 && nonhero_act > 0) {
            break;
        }
        for (int lane = 0; lane < N; ++lane) {
            const int lc = bk.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? ((ply + lane) % lc) : 0;
        }
        (void)sp.step_wave(0, roll_acts.data(), true, kDefaultPayoffPl120, false);
    }
    if (hero_act == 0 || nonhero_act == 0) {
        std::fprintf(
            stderr,
            "FAIL[8]: failed to reach mixed hero/non-hero turn state (hero=%d nonhero=%d)\n",
            hero_act,
            nonhero_act
        );
        return false;
    }
    if (sp.count_nonhero_active(0) != nonhero_act) {
        std::fprintf(
            stderr,
            "FAIL[8]: count_nonhero_active=%d expected %d\n",
            sp.count_nonhero_active(0),
            nonhero_act
        );
        return false;
    }

    // Snapshot every active Hero-turn lane and non-Hero lane state before skip_hero_turn step.
    struct HeroSnap {
        int lane = -1;
        State st{};
        std::vector<u16> tok;
        std::vector<u32> ev;
        std::vector<i8> desc;
        i32 el = 0;
        i32 lc = 0;
        i32 actor = 0;
    };

    std::vector<HeroSnap> hero_snaps;
    std::vector<std::pair<int, State>> nonhero_snaps;
    for (int lane = 0; lane < N; ++lane) {
        if (bk.active.ptr[lane] == 0U) {
            continue;
        }
        const auto lu = static_cast<std::size_t>(lane);
        if (bk.actor_seat.ptr[lane] == bk.root_seat.ptr[lane]) {
            HeroSnap snap;
            snap.lane = lane;
            snap.st = bk.states[lu];
            snap.tok.assign(
                bk.tok_pub_u16.ptr + lu * 39U * 128U,
                bk.tok_pub_u16.ptr + (lu + 1U) * 39U * 128U
            );
            snap.ev.assign(bk.events_u32.ptr + lu * 72U, bk.events_u32.ptr + (lu + 1U) * 72U);
            snap.desc.assign(
                bk.desc_bk.ptr + lu * 32U * 16U,
                bk.desc_bk.ptr + (lu + 1U) * 32U * 16U
            );
            snap.el = bk.event_lens.ptr[lu];
            snap.lc = bk.legal_counts.ptr[lu];
            snap.actor = bk.actor_seat.ptr[lu];
            hero_snaps.push_back(std::move(snap));
        } else {
            nonhero_snaps.emplace_back(lane, bk.states[lu]);
        }
    }

    for (int lane = 0; lane < N; ++lane) {
        const int lc = bk.legal_counts.ptr[lane];
        roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (lane % lc) : 0;
    }
    const int n_act_after = sp.step_wave(0, roll_acts.data(), true, kDefaultPayoffPl120, true);
    int manual_act = 0;
    for (int lane = 0; lane < N; ++lane) {
        manual_act += (bk.active.ptr[lane] != 0U) ? 1 : 0;
    }
    if (n_act_after != manual_act) {
        std::fprintf(
            stderr,
            "FAIL[8]: step_wave(skip_hero_turn=true) returned %d expected %d\n",
            n_act_after,
            manual_act
        );
        return false;
    }
    for (const auto& snap : hero_snaps) {
        const auto lu = static_cast<std::size_t>(snap.lane);
        if (bk.active.ptr[lu] != 1U || bk.actor_seat.ptr[lu] != snap.actor ||
            bk.actor_seat.ptr[lu] != bk.root_seat.ptr[lu] || bk.event_lens.ptr[lu] != snap.el ||
            bk.legal_counts.ptr[lu] != snap.lc ||
            std::memcmp(&bk.states[lu], &snap.st, sizeof(State)) != 0 ||
            std::memcmp(
                bk.tok_pub_u16.ptr + lu * 39U * 128U,
                snap.tok.data(),
                39U * 128U * sizeof(u16)
            ) != 0 ||
            std::memcmp(bk.events_u32.ptr + lu * 72U, snap.ev.data(), 72U * sizeof(u32)) != 0 ||
            std::memcmp(bk.desc_bk.ptr + lu * 32U * 16U, snap.desc.data(), 32U * 16U) != 0) {
            std::fprintf(
                stderr,
                "FAIL[8]: Hero-turn lane %d mutated under skip_hero_turn=true\n",
                snap.lane
            );
            return false;
        }
    }
    int nonhero_changed = 0;
    for (const auto& [lane, prev_st] : nonhero_snaps) {
        const auto lu = static_cast<std::size_t>(lane);
        if (bk.active.ptr[lu] == 0U || std::memcmp(&bk.states[lu], &prev_st, sizeof(State)) != 0) {
            ++nonhero_changed;
        }
    }
    if (nonhero_changed != static_cast<int>(nonhero_snaps.size())) {
        std::fprintf(
            stderr,
            "FAIL[8]: only %d/%zu non-Hero lanes advanced under skip_hero_turn=true\n",
            nonhero_changed,
            nonhero_snaps.size()
        );
        return false;
    }

    // Drain remaining non-Hero lanes to Hero turn (or kyoku latch) with skip_hero_turn=true.
    for (int ply = 0; ply < 32 && sp.count_nonhero_active(0) > 0; ++ply) {
        for (int lane = 0; lane < N; ++lane) {
            const int lc = bk.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
        }
        (void)sp.step_wave(0, roll_acts.data(), true, kDefaultPayoffPl120, true);
    }
    if (sp.count_nonhero_active(0) != 0) {
        std::fprintf(
            stderr,
            "FAIL[8]: %d non-Hero lanes still active after cleanup plies\n",
            sp.count_nonhero_active(0)
        );
        return false;
    }
    for (int lane = 0; lane < N; ++lane) {
        if (bk.active.ptr[lane] != 0U && bk.actor_seat.ptr[lane] != bk.root_seat.ptr[lane]) {
            std::fprintf(stderr, "FAIL[8]: active lane %d not aligned to Hero turn\n", lane);
            return false;
        }
    }
    for (const auto& snap : hero_snaps) {
        const auto lu = static_cast<std::size_t>(snap.lane);
        if (bk.active.ptr[lu] != 1U || std::memcmp(&bk.states[lu], &snap.st, sizeof(State)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[8]: original Hero-turn lane %d drifted during cleanup\n",
                snap.lane
            );
            return false;
        }
    }

    std::printf(
        "[TEST 8] Path C4 step_wave(skip_hero_turn=true) froze %zu Hero lanes, advanced %d "
        "non-Hero lanes, aligned 100%% OK\n",
        hero_snaps.size(),
        nonhero_changed
    );
    return true;
}

bool test_eval_open_leaves_vgrp(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 654321ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 10; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 256, 4);
    constexpr int G = 4;
    constexpr int m = 2;
    constexpr int K = 16;
    constexpr int N = G * m * K;  // 128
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
            5000ULL + static_cast<u64>(g),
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
    in.wave_seed = 0x76677270ULL;

    (void)sp.load_stage2_wave(0, in, N);

    // Must throw std::runtime_error when V_GRP is not loaded.
    bool threw_unloaded = false;
    try {
        (void)sp.eval_open_leaves_vgrp(0);
    } catch (const std::runtime_error&) {
        threw_unloaded = true;
    }
    if (!threw_unloaded) {
        std::fprintf(stderr, "FAIL[9]: eval_open_leaves_vgrp did not throw without V_GRP loaded\n");
        return false;
    }

    const H3Grp2Mlp vgrp = make_test_vgrp();
    sp.set_vgrp(vgrp);
    (void)sp.load_stage2_wave(0, in, N);
    auto& bk = sp.slot_bank(0);

    std::vector<i32> roll_acts(N, 0);
    int latched_cnt = 0;
    int open_cnt = 0;
    for (int ply = 0; ply < 90; ++ply) {
        for (int lane = 0; lane < N; ++lane) {
            const int lc = bk.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
        }
        open_cnt = sp.step_wave(0, roll_acts.data(), true);
        latched_cnt = 0;
        for (int lane = 0; lane < N; ++lane) {
            latched_cnt += (bk.latched.ptr[lane] != 0U) ? 1 : 0;
        }
        if (latched_cnt > 0 && open_cnt > 0) {
            break;
        }
    }
    if (latched_cnt == 0 || open_cnt == 0) {
        std::fprintf(
            stderr,
            "FAIL[9]: expected both latched and open lanes (latched=%d open=%d)\n",
            latched_cnt,
            open_cnt
        );
        return false;
    }

    std::vector<float> snap_lat_u(N, 0.0F);
    std::vector<float> snap_lat_r4(static_cast<std::size_t>(N) * 4U, 0.0F);
    for (int lane = 0; lane < N; ++lane) {
        snap_lat_u[static_cast<std::size_t>(lane)] = bk.leaf_util.ptr[lane];
        std::memcpy(
            snap_lat_r4.data() + static_cast<std::size_t>(lane) * 4U,
            bk.leaf_rank4.ptr + static_cast<std::size_t>(lane) * 4U,
            4U * sizeof(float)
        );
    }

    const float custom_pf[4] = {0.9F, 0.5F, -0.1F, -1.3F};
    const int n_eval = sp.eval_open_leaves_vgrp(0, custom_pf);
    if (n_eval != open_cnt) {
        std::fprintf(
            stderr,
            "FAIL[9]: eval_open_leaves_vgrp evaluated %d expected %d\n",
            n_eval,
            open_cnt
        );
        return false;
    }
    int first_open = -1;
    for (int lane = 0; lane < N; ++lane) {
        const auto lu = static_cast<std::size_t>(lane);
        if (bk.active.ptr[lu] != 0U) {
            if (first_open < 0) {
                first_open = lane;
            }
            const State& s = bk.states[lu];
            const int hero = bk.root_seat.ptr[lu] & 3;
            const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                sp.rules(),
                static_cast<int>(s.round.round_limit),
                kTargetScore * 100
            );
            const GrpEvalResult ref = vgrp.eval_state(s, custom_pf, lane_cr);
            if (!approx(bk.leaf_util.ptr[lu], ref.util[hero], 1.0e-6F)) {
                std::fprintf(stderr, "FAIL[9]: open leaf util mismatch lane=%d\n", lane);
                return false;
            }
            for (int r = 0; r < 4; ++r) {
                if (!approx(bk.leaf_rank4.ptr[lu * 4U + r], ref.probs[hero][r], 1.0e-6F)) {
                    std::fprintf(
                        stderr,
                        "FAIL[9]: open leaf rank4 mismatch lane=%d r=%d\n",
                        lane,
                        r
                    );
                    return false;
                }
            }
        } else if (bk.latched.ptr[lu] != 0U) {
            if (!approx(bk.leaf_util.ptr[lu], snap_lat_u[lu], 1.0e-7F) ||
                std::memcmp(
                    bk.leaf_rank4.ptr + lu * 4U,
                    snap_lat_r4.data() + lu * 4U,
                    4U * sizeof(float)
                ) != 0) {
                std::fprintf(stderr, "FAIL[9]: latched lane %d overwritten\n", lane);
                return false;
            }
        }
    }

    // Verify per-lane round_limit (Tonpuusen = 3) is honored instead of hardcoded 7.
    if (first_open >= 0) {
        const auto fu = static_cast<std::size_t>(first_open);
        bk.states[fu].round.round_limit = 3;
        bk.states[fu].round.round = 3;
        (void)sp.eval_open_leaves_vgrp(0, custom_pf);
        const int hero = bk.root_seat.ptr[fu] & 3;
        const AgariCertRuleParams cr_tonpuu =
            agari_cert_rules_from_rule_config(sp.rules(), 3, kTargetScore * 100);
        const GrpEvalResult ref_tp = vgrp.eval_state(bk.states[fu], custom_pf, cr_tonpuu);
        if (!approx(bk.leaf_util.ptr[fu], ref_tp.util[hero], 1.0e-6F)) {
            std::fprintf(stderr, "FAIL[9]: Tonpuusen round_limit=3 mismatch\n");
            return false;
        }
    }

    std::printf(
        "[TEST 9] PathB-P0-1 eval_open_leaves_vgrp throw-on-unloaded + exact match (%d open, %d "
        "latched untouched) OK\n",
        n_eval,
        latched_cnt
    );
    return true;
}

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

bool test_load_stage2_wave_ragged_parity_and_per_lane_max_ply(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 2026121901ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 10; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((s + g) % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 512, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G = 4;
    constexpr int K = 16;
    constexpr int m_max = 3;
    const int m_per_root[G] = {2, 3, 2, 3};
    const int depth_per_root[G] = {4, 8, 8, 4};

    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> rect_cands(static_cast<std::size_t>(G * m_max), -1);
    std::vector<i32> pair_root_idx;
    std::vector<i32> pair_cand_actions;
    std::vector<i32> pair_max_ply;
    std::vector<int> pair_cand_slot;

    const auto& bf = pool.buffers(0);
    for (int g = 0; g < G; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
        const auto sw = sample_conserved_worlds_b1_b2(
            sp.tables(),
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            K,
            7000ULL + static_cast<u64>(g),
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
        for (int a = 0; a < m_per_root[g]; ++a) {
            const i32 aid = (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (a % lc)] : 0;
            rect_cands[static_cast<std::size_t>(g * m_max + a)] = aid;
            pair_root_idx.push_back(g);
            pair_cand_actions.push_back(aid);
            pair_max_ply.push_back(depth_per_root[g]);
            pair_cand_slot.push_back(a);
        }
    }

    const int n_pairs = static_cast<int>(pair_root_idx.size());  // 10 pairs -> 160 lanes
    const int n_rag_lanes = n_pairs * K;
    constexpr int n_rect_lanes = G * m_max * K;  // 192 lanes
    constexpr u64 kWaveSeed = 0x2A66ED12ULL;

    struct LaneSnap {
        State st{};
        std::vector<u16> tok;
        std::vector<u32> ev;
        std::vector<i8> desc;
        i32 el = 0;
        i32 lc = 0;
        u8 active = 0U;
        u8 latched = 0U;
        float leaf_util = 0.0F;
        float leaf_rank4[4] = {};
    };

    auto snap_lane = [](const SearchSlotBank& bk, int lane) -> LaneSnap {
        const auto lu = static_cast<std::size_t>(lane);
        LaneSnap s;
        s.st = bk.states[lu];
        s.tok.assign(
            bk.tok_pub_u16.ptr + lu * 39U * 128U,
            bk.tok_pub_u16.ptr + (lu + 1U) * 39U * 128U
        );
        s.ev.assign(bk.events_u32.ptr + lu * 72U, bk.events_u32.ptr + (lu + 1U) * 72U);
        s.desc.assign(bk.desc_bk.ptr + lu * 32U * 16U, bk.desc_bk.ptr + (lu + 1U) * 32U * 16U);
        s.el = bk.event_lens.ptr[lu];
        s.lc = bk.legal_counts.ptr[lu];
        s.active = bk.active.ptr[lu];
        s.latched = bk.latched.ptr[lu];
        s.leaf_util = bk.leaf_util.ptr[lu];
        std::memcpy(s.leaf_rank4, bk.leaf_rank4.ptr + lu * 4U, 4U * sizeof(float));
        return s;
    };

    auto check_lane_eq =
        [](const SearchSlotBank& bk, int lane, const LaneSnap& ref, const char* tag) -> bool {
        const auto lu = static_cast<std::size_t>(lane);
        if (bk.active.ptr[lu] != ref.active || bk.latched.ptr[lu] != ref.latched ||
            bk.event_lens.ptr[lu] != ref.el || bk.legal_counts.ptr[lu] != ref.lc ||
            std::memcmp(&bk.states[lu], &ref.st, sizeof(State)) != 0 ||
            std::memcmp(
                bk.tok_pub_u16.ptr + lu * 39U * 128U,
                ref.tok.data(),
                39U * 128U * sizeof(u16)
            ) != 0 ||
            std::memcmp(bk.events_u32.ptr + lu * 72U, ref.ev.data(), 72U * sizeof(u32)) != 0 ||
            std::memcmp(bk.desc_bk.ptr + lu * 32U * 16U, ref.desc.data(), 32U * 16U) != 0 ||
            std::memcmp(&bk.leaf_util.ptr[lu], &ref.leaf_util, sizeof(float)) != 0 ||
            std::memcmp(bk.leaf_rank4.ptr + lu * 4U, ref.leaf_rank4, 4U * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL[12-%s]: lane=%d diverged from reference\n", tag, lane);
            return false;
        }
        return true;
    };

    // Load rectangular reference on Slot 1 (m=3 with -1 padding for m=2 roots).
    Stage2WaveInput in_rect{};
    in_rect.root_states = roots.data();
    in_rect.G = G;
    in_rect.m = m_max;
    in_rect.K = K;
    in_rect.worlds_g_k_4x37 = worlds.data();
    in_rect.cand_actions_g_m = rect_cands.data();
    in_rect.world_valid_g_k = wvalid.data();
    in_rect.wave_seed = kWaveSeed;
    const int act_rect0 = sp.load_stage2_wave(1, in_rect, 256);

    // Load ragged wave on Slot 0 mixing m=2/m=3 roots and max_ply=4/8.
    Stage2WaveRaggedInput in_rag{};
    in_rag.root_states = roots.data();
    in_rag.G = G;
    in_rag.K = K;
    in_rag.n_pairs = n_pairs;
    in_rag.worlds_g_k_4x37 = worlds.data();
    in_rag.pair_root_idx = pair_root_idx.data();
    in_rag.pair_cand_actions = pair_cand_actions.data();
    in_rag.world_valid_g_k = wvalid.data();
    in_rag.pair_max_ply = pair_max_ply.data();
    in_rag.wave_seed = kWaveSeed;
    const int act_rag0 = sp.load_stage2_wave_ragged(0, in_rag, 256);

    const auto& bk0 = sp.slot_bank(0);
    const auto& bk1 = sp.slot_bank(1);
    if (act_rag0 != act_rect0 || act_rag0 <= 0 || bk0.n_lanes != n_rag_lanes ||
        bk0.active_pub_bucket != 256 || sp.count_steppable_active(0) != act_rag0) {
        std::fprintf(
            stderr,
            "FAIL[12]: init mismatch rag=%d rect=%d n_lanes=%d steppable=%d\n",
            act_rag0,
            act_rect0,
            bk0.n_lanes,
            sp.count_steppable_active(0)
        );
        return false;
    }

    // Verify ply-0 bit-for-bit parity and max_ply/ply_done initialization.
    for (int p = 0; p < n_pairs; ++p) {
        const int g = pair_root_idx[static_cast<std::size_t>(p)];
        const int ai = pair_cand_slot[static_cast<std::size_t>(p)];
        for (int k = 0; k < K; ++k) {
            const int l_rag = p * K + k;
            const int l_ref = (g * m_max + ai) * K + k;
            if (bk0.max_ply.ptr[l_rag] != pair_max_ply[static_cast<std::size_t>(p)] ||
                bk0.ply_done.ptr[l_rag] != 0 || bk1.max_ply.ptr[l_ref] != 0 ||
                bk1.ply_done.ptr[l_ref] != 0) {
                std::fprintf(stderr, "FAIL[12]: ply-0 max_ply/ply_done init mismatch\n");
                return false;
            }
            const LaneSnap ref0 = snap_lane(bk1, l_ref);
            if (!check_lane_eq(bk0, l_rag, ref0, "ply0")) {
                return false;
            }
        }
    }

    // Step rectangular reference on Slot 1 and capture exact ply-4 and ply-8 snapshots.
    std::vector<LaneSnap> ref_ply4(static_cast<std::size_t>(n_rect_lanes));
    std::vector<LaneSnap> ref_ply8(static_cast<std::size_t>(n_rect_lanes));
    std::vector<i32> rect_acts(static_cast<std::size_t>(n_rect_lanes), 0);
    for (int ply = 0; ply < 8; ++ply) {
        for (int g = 0; g < G; ++g) {
            for (int ai = 0; ai < m_max; ++ai) {
                for (int k = 0; k < K; ++k) {
                    const int l_ref = (g * m_max + ai) * K + k;
                    const int lc = bk1.legal_counts.ptr[l_ref];
                    rect_acts[static_cast<std::size_t>(l_ref)] =
                        (lc > 0) ? ((ply + g * 17 + ai * 7 + k) % lc) : 0;
                }
            }
        }
        (void)sp.step_wave(1, rect_acts.data(), true);
        if (ply == 3) {
            for (int l = 0; l < n_rect_lanes; ++l) {
                ref_ply4[static_cast<std::size_t>(l)] = snap_lane(bk1, l);
            }
        } else if (ply == 7) {
            for (int l = 0; l < n_rect_lanes; ++l) {
                ref_ply8[static_cast<std::size_t>(l)] = snap_lane(bk1, l);
            }
        }
    }

    // Step ragged wave on Slot 0 for 8 plies with identical per-(g, ai, k) actions.
    std::vector<i32> rag_acts(static_cast<std::size_t>(n_rag_lanes), 0);
    for (int ply = 0; ply < 8; ++ply) {
        for (int p = 0; p < n_pairs; ++p) {
            const int g = pair_root_idx[static_cast<std::size_t>(p)];
            const int ai = pair_cand_slot[static_cast<std::size_t>(p)];
            for (int k = 0; k < K; ++k) {
                const int l_rag = p * K + k;
                const int lc = bk0.legal_counts.ptr[l_rag];
                rag_acts[static_cast<std::size_t>(l_rag)] =
                    (lc > 0) ? ((ply + g * 17 + ai * 7 + k) % lc) : 0;
            }
        }
        const int n_act_now = sp.step_wave(0, rag_acts.data(), true);
        const int steppable = sp.count_steppable_active(0);
        int exp_steppable = 0;
        int exp_active = 0;
        for (int l = 0; l < n_rag_lanes; ++l) {
            if (bk0.active.ptr[l] != 0U) {
                ++exp_active;
                if (bk0.max_ply.ptr[l] <= 0 || bk0.ply_done.ptr[l] < bk0.max_ply.ptr[l]) {
                    ++exp_steppable;
                }
            }
        }
        if (n_act_now != exp_active || steppable != exp_steppable) {
            std::fprintf(
                stderr,
                "FAIL[12]: ply=%d count mismatch act=(%d vs %d) step=(%d vs %d)\n",
                ply,
                n_act_now,
                exp_active,
                steppable,
                exp_steppable
            );
            return false;
        }
        if (ply == 3) {
            if (steppable == 0 || steppable >= n_act_now) {
                std::fprintf(
                    stderr,
                    "FAIL[12]: at ply=4 expected 0 < steppable(%d) < n_active(%d)\n",
                    steppable,
                    n_act_now
                );
                return false;
            }
        }
    }

    if (sp.count_steppable_active(0) != 0 || bk0.n_active <= 0) {
        std::fprintf(
            stderr,
            "FAIL[12]: after ply=8 expected steppable=0 and n_active>0 (step=%d act=%d)\n",
            sp.count_steppable_active(0),
            bk0.n_active
        );
        return false;
    }

    // Verify exact bit-for-bit parity of every ragged lane at its own target depth (4 vs 8).
    for (int p = 0; p < n_pairs; ++p) {
        const int g = pair_root_idx[static_cast<std::size_t>(p)];
        const int ai = pair_cand_slot[static_cast<std::size_t>(p)];
        const int target_d = pair_max_ply[static_cast<std::size_t>(p)];
        for (int k = 0; k < K; ++k) {
            const int l_rag = p * K + k;
            const int l_ref = (g * m_max + ai) * K + k;
            const LaneSnap& want = (target_d == 4) ? ref_ply4[static_cast<std::size_t>(l_ref)]
                                                   : ref_ply8[static_cast<std::size_t>(l_ref)];
            if (bk0.active.ptr[l_rag] != 0U && bk0.ply_done.ptr[l_rag] != target_d) {
                std::fprintf(
                    stderr,
                    "FAIL[12]: lane=%d ply_done=%d expected %d\n",
                    l_rag,
                    bk0.ply_done.ptr[l_rag],
                    target_d
                );
                return false;
            }
            if (!check_lane_eq(bk0, l_rag, want, target_d == 4 ? "depth4" : "depth8")) {
                return false;
            }
        }
    }
    for (int lane = 256; lane < 512; ++lane) {
        if (bk0.max_ply.ptr[lane] != 0 || bk0.ply_done.ptr[lane] != 0) {
            std::fprintf(stderr, "FAIL[12]: stale tail max_ply/ply_done at lane=%d\n", lane);
            return false;
        }
    }

    // Path C4 bypass check: when every open lane already has ply_done >= max_ply,
    // step_wave(..., skip_hero_turn=true) MUST still advance non-Hero lanes while freezing Hero!
    const int nh_before = sp.count_nonhero_active(0);
    if (nh_before <= 0) {
        std::fprintf(stderr, "FAIL[12]: expected non-Hero active lanes before Path C4 cleanup\n");
        return false;
    }
    std::vector<std::pair<int, LaneSnap>> hero_snaps;
    std::vector<std::tuple<int, State, i32>> nonhero_snaps;
    for (int l = 0; l < n_rag_lanes; ++l) {
        if (bk0.active.ptr[l] == 0U) {
            continue;
        }
        if (bk0.actor_seat.ptr[l] == bk0.root_seat.ptr[l]) {
            hero_snaps.emplace_back(l, snap_lane(bk0, l));
        } else {
            nonhero_snaps
                .emplace_back(l, bk0.states[static_cast<std::size_t>(l)], bk0.ply_done.ptr[l]);
        }
    }
    for (int l = 0; l < n_rag_lanes; ++l) {
        const int lc = bk0.legal_counts.ptr[l];
        rag_acts[static_cast<std::size_t>(l)] = (lc > 0) ? (l % lc) : 0;
    }
    (void)sp.step_wave(0, rag_acts.data(), true, kDefaultPayoffPl120, true);
    for (const auto& [l, snap] : hero_snaps) {
        if (!check_lane_eq(bk0, l, snap, "c4-hero-freeze")) {
            return false;
        }
    }
    for (const auto& [l, prev_st, prev_pd] : nonhero_snaps) {
        if (bk0.ply_done.ptr[l] != prev_pd + 1 ||
            (bk0.active.ptr[l] != 0U &&
             std::memcmp(&bk0.states[static_cast<std::size_t>(l)], &prev_st, sizeof(State)) == 0)) {
            std::fprintf(
                stderr,
                "FAIL[12]: non-Hero lane %d blocked by max_ply under skip_hero_turn=true\n",
                l
            );
            return false;
        }
    }
    for (int ply = 0; ply < 32 && sp.count_nonhero_active(0) > 0; ++ply) {
        for (int l = 0; l < n_rag_lanes; ++l) {
            const int lc = bk0.legal_counts.ptr[l];
            rag_acts[static_cast<std::size_t>(l)] = (lc > 0) ? (ply % lc) : 0;
        }
        (void)sp.step_wave(0, rag_acts.data(), true, kDefaultPayoffPl120, true);
    }
    if (sp.count_nonhero_active(0) != 0) {
        std::fprintf(
            stderr,
            "FAIL[12]: %d non-Hero lanes remained after skip_hero_turn cleanup\n",
            sp.count_nonhero_active(0)
        );
        return false;
    }

    // Verify OOB pair_root_idx throws std::out_of_range, and pair_max_ply=nullptr => unlimited.
    std::vector<i32> bad_roots = pair_root_idx;
    bad_roots[0] = G;
    Stage2WaveRaggedInput in_bad = in_rag;
    in_bad.pair_root_idx = bad_roots.data();
    bool threw_oob = false;
    try {
        (void)sp.load_stage2_wave_ragged(0, in_bad, 256);
    } catch (const std::out_of_range&) {
        threw_oob = true;
    }
    if (!threw_oob) {
        std::fprintf(stderr, "FAIL[12]: OOB pair_root_idx did not throw std::out_of_range\n");
        return false;
    }
    Stage2WaveRaggedInput in_unlim = in_rag;
    in_unlim.pair_max_ply = nullptr;
    const int act_unlim = sp.load_stage2_wave_ragged(0, in_unlim, 256);
    if (act_unlim != act_rag0 || sp.count_steppable_active(0) != act_unlim) {
        std::fprintf(stderr, "FAIL[12]: unlimited pair_max_ply=nullptr init failed\n");
        return false;
    }
    for (int ply = 0; ply < 5; ++ply) {
        std::fill(rag_acts.begin(), rag_acts.end(), 0);
        const int a = sp.step_wave(0, rag_acts.data(), true);
        if (sp.count_steppable_active(0) != a) {
            std::fprintf(stderr, "FAIL[12]: unlimited max_ply=0 unexpectedly paused lanes\n");
            return false;
        }
    }

    std::printf(
        "[TEST 12] load_stage2_wave_ragged parity (m=2/3, max_ply=4/8, %d lanes) + Path C4 "
        "skip_hero_turn bypass (%d->0 non-Hero) OK\n",
        n_rag_lanes,
        nh_before
    );
    return true;
}

bool test_workpool_spin_wakeup_correctness() {
    WorkPool wp(8);

    // 200 back-to-back dispatches mixing inline (16), small capped (64), medium (256), large (2048)
    // plus a 2 ms idle gap midway to cover hot spin -> park -> futex wake -> hot spin transitions.
    const int sizes[4] = {16, 64, 256, 2048};
    for (int iter = 0; iter < 200; ++iter) {
        if (iter == 100) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        const int total = sizes[iter % 4];
        std::vector<std::uint8_t> visited(static_cast<std::size_t>(total), 0U);
        std::atomic<std::int64_t> sum{0};
        wp.parallel_for_dynamic(total, 16, [&](int lo, int hi) {
            std::int64_t loc = 0;
            for (int i = lo; i < hi; ++i) {
                visited[static_cast<std::size_t>(i)] += 1U;
                loc += i;
            }
            sum.fetch_add(loc, std::memory_order_relaxed);
        });
        const std::int64_t exp_sum =
            static_cast<std::int64_t>(total) * static_cast<std::int64_t>(total - 1) / 2;
        if (sum.load(std::memory_order_relaxed) != exp_sum) {
            std::fprintf(
                stderr,
                "FAIL[13]: iter=%d total=%d sum=%lld expected=%lld\n",
                iter,
                total,
                static_cast<long long>(sum.load()),
                static_cast<long long>(exp_sum)
            );
            return false;
        }
        for (int i = 0; i < total; ++i) {
            if (visited[static_cast<std::size_t>(i)] != 1U) {
                std::fprintf(
                    stderr,
                    "FAIL[13]: iter=%d total=%d idx=%d visited=%u\n",
                    iter,
                    total,
                    i,
                    static_cast<unsigned>(visited[static_cast<std::size_t>(i)])
                );
                return false;
            }
        }
    }

    // Verify preserved WorkPool::busy_ nested reentrancy on inline (16), capped (64), and large (2048).
    for (int total : {16, 64, 2048}) {
        std::atomic<int> threw{0};
        wp.parallel_for_dynamic(total, 16, [&](int lo, int) {
            if (lo == 0) {
                try {
                    wp.parallel_for_dynamic(16, 16, [&](int, int) {});
                } catch (const std::logic_error&) {
                    threw.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
        if (threw.load(std::memory_order_relaxed) != 1) {
            std::fprintf(
                stderr,
                "FAIL[13]: nested busy_ reentrancy guard failed for total=%d\n",
                total
            );
            return false;
        }
    }

    // Verify concurrent reentrancy from a second thread throws std::logic_error and recovers cleanly.
    std::atomic<bool> in_outer{false};
    std::atomic<bool> release_outer{false};
    std::thread outer_thr([&] {
        wp.parallel_for_dynamic(64, 8, [&](int lo, int) {
            if (lo == 0) {
                in_outer.store(true, std::memory_order_release);
                while (!release_outer.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            }
        });
    });
    while (!in_outer.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    bool conc_threw = false;
    try {
        wp.parallel_for_dynamic(32, 8, [&](int, int) {});
    } catch (const std::logic_error&) {
        conc_threw = true;
    }
    release_outer.store(true, std::memory_order_release);
    outer_thr.join();

    std::atomic<int> post_sum{0};
    wp.parallel_for_dynamic(64, 16, [&](int lo, int hi) {
        post_sum.fetch_add(hi - lo, std::memory_order_relaxed);
    });
    if (!conc_threw || post_sum.load(std::memory_order_relaxed) != 64) {
        std::fprintf(
            stderr,
            "FAIL[13]: concurrent busy_ guard/recovery failed (threw=%d post_sum=%d)\n",
            conc_threw ? 1 : 0,
            post_sum.load()
        );
        return false;
    }

    std::printf(
        "[TEST 13] WorkPool adaptive spin-then-park (200x 16/64/256/2048 + park/wake + busy_ "
        "guard) OK\n"
    );
    return true;
}

struct UnpackedWorldPhys {
    u64 can_win_34 = 0ULL;
    u64 legal_ron_34 = 0ULL;
    bool is_tenpai = false;
    bool is_furiten = false;
    bool has_ron_yaku = false;
    bool is_riichi = false;
    int shanten = 0;
    int wait_live = 0;
    int dora_plus_red = 0;
    u32 w3 = 0U;
};

UnpackedWorldPhys unpack_world_phys(const u32* w) noexcept {
    UnpackedWorldPhys p{};
    p.can_win_34 = static_cast<u64>(w[0]) | (static_cast<u64>(w[2] & 1U) << 32U) |
        (static_cast<u64>((w[2] >> 1U) & 1U) << 33U);
    p.legal_ron_34 = static_cast<u64>(w[1]) | (static_cast<u64>((w[2] >> 2U) & 1U) << 32U) |
        (static_cast<u64>((w[2] >> 3U) & 1U) << 33U);
    p.is_tenpai = ((w[2] >> 4U) & 1U) != 0U;
    p.is_furiten = ((w[2] >> 5U) & 1U) != 0U;
    p.has_ron_yaku = ((w[2] >> 6U) & 1U) != 0U;
    p.is_riichi = ((w[2] >> 7U) & 1U) != 0U;
    p.shanten = static_cast<int>((w[2] >> 8U) & 0xFFU);
    p.wait_live = static_cast<int>((w[2] >> 16U) & 0xFFU);
    p.dora_plus_red = static_cast<int>((w[2] >> 24U) & 0xFFU);
    p.w3 = w[3];
    return p;
}

bool test_compute_world_physics_batch(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);
    const RuleConfig& rules = sp.rules();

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
    syn.round.dora_indicators[0] = 2;  // 3m -> dora = 4m (face 3)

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

    // Real sampled worlds from sample_conserved_worlds_b1_b2_batch (G=12 >= 8 parallel path, K=16).
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 20261220ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(32, 0);
    for (int s = 0; s < 24; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            i32 pick = (lc > 0) ? aids[(s + g) % lc] : 0;
            for (int i = 0; i < lc && i < 32; ++i) {
                if (is_fused_riichi_action(aids[i])) {
                    pick = aids[i];
                    break;
                }
            }
            step_acts[static_cast<std::size_t>(g)] = pick;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    constexpr int G_real = 12;
    constexpr int K_real = 16;
    std::vector<State> roots(G_real);
    for (int g = 0; g < G_real; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
    }
    SampleWorldsBatchOpts opts{};
    opts.seed = 0x51A7BEEFULL;
    opts.defensive_count = 2;
    const SampleWorldsBatchResult sw = sample_conserved_worlds_b1_b2_batch(
        sp,
        roots.data(),
        G_real,
        nullptr,
        nullptr,
        K_real,
        opts
    );
    const WorldPhysicsBatchResult real_res = compute_world_physics_batch(
        sp,
        roots.data(),
        G_real,
        sw.worlds_4x37.ptr,
        K_real,
        sw.world_valid.ptr,
        rules
    );

    int checked_valid = 0;
    int checked_tenpai = 0;
    for (int g = 0; g < G_real; ++g) {
        const State& root = roots[static_cast<std::size_t>(g)];
        const int hero = root.current_player & 3;
        for (int k = 0; k < K_real; ++k) {
            const std::size_t idx = static_cast<std::size_t>(g) * static_cast<std::size_t>(K_real) +
                static_cast<std::size_t>(k);
            const u32* base_w = real_res.phys_u32.ptr + idx * 12U;
            if (sw.world_valid.ptr[idx] == 0U) {
                for (int i = 0; i < 12; ++i) {
                    if (base_w[i] != 0U) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real invalid world (%d,%d) non-zero word[%d]\n",
                            g,
                            k,
                            i
                        );
                        return false;
                    }
                }
                continue;
            }
            ++checked_valid;
            const u8* w4 = sw.worlds_4x37.ptr + idx * 148U;
            for (int o = 0; o < 3; ++o) {
                const int op = (hero + 1 + o) & 3;
                const UnpackedWorldPhys p =
                    unpack_world_phys(base_w + static_cast<std::size_t>(o) * 4U);
                if (p.legal_ron_34 == 0ULL) {
                    if (p.w3 != 0U) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) no-ron w3=0x%08x != 0\n",
                            g,
                            k,
                            o,
                            p.w3
                        );
                        return false;
                    }
                } else {
                    const u32 exp_nlr =
                        std::min<u32>(static_cast<u32>(std::popcount(p.legal_ron_34)), 15U);
                    const u32 max_t = unpack_world_phys_w3_max_tier(p.w3);
                    const u32 mean_t = unpack_world_phys_w3_mean_tier(p.w3);
                    const u32 max_bp10 = unpack_world_phys_w3_max_bp10(p.w3);
                    const u32 mean_bp10 = unpack_world_phys_w3_mean_bp10(p.w3);
                    if ((p.w3 >> 29U) != 0U || max_t < 1U || mean_t < 1U || mean_t > max_t ||
                        mean_bp10 > max_bp10 || unpack_world_phys_w3_n_lr_waits(p.w3) != exp_nlr) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) invalid w3=0x%08x lr=%llx\n",
                            g,
                            k,
                            o,
                            p.w3,
                            static_cast<unsigned long long>(p.legal_ron_34)
                        );
                        return false;
                    }
                }
                const u8* src = w4 + static_cast<std::size_t>(o) * 37U;
                i8 h37[kTileTypesWithRed];
                i8 h34[kTileTypes] = {};
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    h37[t] = static_cast<i8>(src[t]);
                }
                for (int f = 0; f < kTileTypes; ++f) {
                    const int rf = belief_detail::red_slot(f);
                    h34[f] = static_cast<i8>(
                        static_cast<int>(src[f]) + ((rf >= 0) ? static_cast<int>(src[rf]) : 0)
                    );
                }
                bool cw_ref[kTileTypes] = {};
                hand_can_win_all(sp.tables(), h37, cw_ref);
                u64 exp_cw = 0ULL;
                for (int f = 0; f < kTileTypes; ++f) {
                    if (cw_ref[f]) {
                        exp_cw |= 1ULL << static_cast<u32>(f);
                    }
                }
                const int exp_sh = std::clamp(
                    vr2_detail::shanten_counts34_fast(
                        sp.tables(),
                        h34,
                        static_cast<int>(root.players.meld_counts[op])
                    ),
                    0,
                    8
                );
                const bool exp_ten = (exp_cw != 0ULL);
                const bool exp_rii = root.players.riichi[op] || root.players.riichi_declared[op];
                if (p.can_win_34 != exp_cw || p.shanten != exp_sh || p.is_tenpai != exp_ten ||
                    p.is_riichi != exp_rii || ((p.legal_ron_34 & ~p.can_win_34) != 0ULL)) {
                    std::fprintf(
                        stderr,
                        "FAIL[14]: real (%d,%d,o=%d) invariant mismatch cw=(%llx vs %llx) "
                        "sh=(%d vs %d) ten=(%d vs %d) rii=(%d vs %d)\n",
                        g,
                        k,
                        o,
                        static_cast<unsigned long long>(p.can_win_34),
                        static_cast<unsigned long long>(exp_cw),
                        p.shanten,
                        exp_sh,
                        p.is_tenpai ? 1 : 0,
                        exp_ten ? 1 : 0,
                        p.is_riichi ? 1 : 0,
                        exp_rii ? 1 : 0
                    );
                    return false;
                }
                if (!p.is_tenpai) {
                    if (p.is_furiten || p.has_ron_yaku || p.legal_ron_34 != 0ULL ||
                        p.wait_live != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) non-tenpai dirty flags\n",
                            g,
                            k,
                            o
                        );
                        return false;
                    }
                } else {
                    ++checked_tenpai;
                    if (p.shanten != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) tenpai with shanten=%d\n",
                            g,
                            k,
                            o,
                            p.shanten
                        );
                        return false;
                    }
                    if (p.is_furiten && p.legal_ron_34 != 0ULL) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) furiten with non-zero legal_ron\n",
                            g,
                            k,
                            o
                        );
                        return false;
                    }
                    if (!p.is_furiten && ((p.legal_ron_34 != 0ULL) != p.has_ron_yaku)) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) non-furiten has_ron_yaku mismatch\n",
                            g,
                            k,
                            o
                        );
                        return false;
                    }
                    if (p.is_riichi) {
                        const u64 exp_lr = p.is_furiten ? 0ULL : p.can_win_34;
                        if (!p.has_ron_yaku || p.legal_ron_34 != exp_lr) {
                            std::fprintf(
                                stderr,
                                "FAIL[14]: real (%d,%d,o=%d) riichi legal_ron mismatch\n",
                                g,
                                k,
                                o
                            );
                            return false;
                        }
                    }
                }
            }
        }
    }
    if (checked_valid == 0) {
        std::fprintf(stderr, "FAIL[14]: no valid sampled worlds checked\n");
        return false;
    }

    std::printf(
        "[TEST 14] compute_world_physics_batch (synthetic Hatsu/Chun + furiten + kata-agari + "
        "yakuless + Houtei + riichi_declared + OOB clamp + invalid + %d real sampled worlds / "
        "%d tenpai) OK\n",
        checked_valid,
        checked_tenpai
    );
    return true;
}

bool test_configurable_num_slots_three_slot_isolation(const std::string& tables_dir) {
    // 1. Bounds checks on num_slots constructor parameter and default 2-slot behavior.
    bool threw_zero = false;
    try {
        BeliefSearchPool bad0(tables_dir, 64, 2, RuleConfig::tenhou_houou(), kWireVersionV72, 0);
        (void)bad0;
    } catch (const std::invalid_argument&) {
        threw_zero = true;
    }
    bool threw_over_max = false;
    try {
        BeliefSearchPool bad_max(
            tables_dir,
            64,
            2,
            RuleConfig::tenhou_houou(),
            kWireVersionV72,
            BeliefSearchPool::kMaxSlots + 1
        );
        (void)bad_max;
    } catch (const std::invalid_argument&) {
        threw_over_max = true;
    }
    if (!threw_zero || !threw_over_max) {
        std::fprintf(stderr, "FAIL[15]: invalid num_slots did not throw invalid_argument\n");
        return false;
    }

    BeliefSearchPool sp_def(tables_dir, 64, 2);
    if (sp_def.num_slots() != 2) {
        std::fprintf(stderr, "FAIL[15]: default num_slots=%d expected 2\n", sp_def.num_slots());
        return false;
    }
    bool threw_def_s2 = false;
    try {
        (void)sp_def.slot_bank(2);
    } catch (const std::out_of_range&) {
        threw_def_s2 = true;
    }
    if (!threw_def_s2) {
        std::fprintf(stderr, "FAIL[15]: default 2-slot pool did not reject slot=2\n");
        return false;
    }

    // 2. 3-slot pool: independent load/step/pack across slots 0, 1, 2 with zero cross-slot drift.
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 20261226ULL, 0, 16, true);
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

    BeliefSearchPool sp(tables_dir, 128, 4, RuleConfig::tenhou_houou(), kWireVersionV72, 3);
    sp.set_vgrp(make_test_vgrp());
    if (sp.num_slots() != 3) {
        std::fprintf(stderr, "FAIL[15]: 3-slot pool num_slots=%d expected 3\n", sp.num_slots());
        return false;
    }
    bool threw_neg = false;
    bool threw_s3 = false;
    try {
        (void)sp.slot_bank(-1);
    } catch (const std::out_of_range&) {
        threw_neg = true;
    }
    try {
        (void)sp.slot_bank(3);
    } catch (const std::out_of_range&) {
        threw_s3 = true;
    }
    if (!threw_neg || !threw_s3) {
        std::fprintf(stderr, "FAIL[15]: 3-slot pool failed bounds check on -1 or 3\n");
        return false;
    }

    constexpr int G = 2;
    constexpr int m = 2;
    constexpr int K = 16;
    constexpr int N = G * m * K;  // 64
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
            15000ULL + static_cast<u64>(g),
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

    Stage2WaveInput in0{};
    in0.root_states = roots.data();
    in0.G = G;
    in0.m = m;
    in0.K = K;
    in0.worlds_g_k_4x37 = worlds.data();
    in0.cand_actions_g_m = cand_acts.data();
    in0.world_valid_g_k = wvalid.data();
    in0.wave_seed = 0x1500ULL;

    Stage2WaveInput in1 = in0;
    in1.wave_seed = 0x1501ULL;
    Stage2WaveInput in2 = in0;
    in2.wave_seed = 0x1502ULL;

    const int n0 = sp.load_stage2_wave(0, in0, 64);
    const int n1 = sp.load_stage2_wave(1, in1, 128);
    const int n2 = sp.load_stage2_wave(2, in2, 64);
    if (n0 <= 0 || n1 <= 0 || n2 <= 0) {
        std::fprintf(
            stderr,
            "FAIL[15]: expected active lanes across all 3 slots (%d,%d,%d)\n",
            n0,
            n1,
            n2
        );
        return false;
    }

    const auto& bk0 = sp.slot_bank(0);
    const auto& bk1 = sp.slot_bank(1);
    const auto& bk2 = sp.slot_bank(2);
    if (bk0.active_pub_bucket != 64 || bk1.active_pub_bucket != 128 ||
        bk2.active_pub_bucket != 64) {
        std::fprintf(stderr, "FAIL[15]: unexpected per-slot active_pub_bucket\n");
        return false;
    }

    // Snapshot slot 0 before stepping slots 1 and 2.
    std::vector<u32> snap0_pub(
        bk0.flat_pub.flat_u32.ptr,
        bk0.flat_pub.flat_u32.ptr + bk0.flat_pub.layout.total_words
    );
    std::vector<u8> snap0_act(bk0.active.ptr, bk0.active.ptr + N);
    std::vector<float> snap0_util(bk0.leaf_util.ptr, bk0.leaf_util.ptr + N);

    // Step slot 1 four times and verify slot 0 is 100% untouched.
    std::vector<i32> acts(N, 0);
    for (int st = 0; st < 4; ++st) {
        for (int l = 0; l < N; ++l) {
            const int lc = bk1.legal_counts.ptr[l];
            acts[static_cast<std::size_t>(l)] = (lc > 0) ? ((st + l) % lc) : 0;
        }
        (void)sp.step_wave(1, acts.data(), true);
    }
    std::vector<u32> snap1_pub(
        bk1.flat_pub.flat_u32.ptr,
        bk1.flat_pub.flat_u32.ptr + bk1.flat_pub.layout.total_words
    );
    std::vector<u8> snap1_act(bk1.active.ptr, bk1.active.ptr + N);

    // Step slot 2 via fused step_wave_and_pack_pub and verify slots 0 and 1 are 100% untouched.
    const int buckets[3] = {16, 32, 64};
    for (int st = 0; st < 3; ++st) {
        for (int l = 0; l < N; ++l) {
            const int lc = bk2.legal_counts.ptr[l];
            acts[static_cast<std::size_t>(l)] = (lc > 0) ? ((st * 3 + l) % lc) : 0;
        }
        (void)sp.step_wave_and_pack_pub(2, acts.data(), N, true, buckets, 3);
    }

    if (std::memcmp(bk0.flat_pub.flat_u32.ptr, snap0_pub.data(), snap0_pub.size() * sizeof(u32)) !=
            0 ||
        std::memcmp(bk0.active.ptr, snap0_act.data(), static_cast<std::size_t>(N)) != 0 ||
        std::memcmp(
            bk0.leaf_util.ptr,
            snap0_util.data(),
            static_cast<std::size_t>(N) * sizeof(float)
        ) != 0) {
        std::fprintf(stderr, "FAIL[15]: slot 0 corrupted after stepping slots 1 and 2\n");
        return false;
    }
    if (std::memcmp(bk1.flat_pub.flat_u32.ptr, snap1_pub.data(), snap1_pub.size() * sizeof(u32)) !=
            0 ||
        std::memcmp(bk1.active.ptr, snap1_act.data(), static_cast<std::size_t>(N)) != 0) {
        std::fprintf(stderr, "FAIL[15]: slot 1 corrupted after stepping slot 2\n");
        return false;
    }

    std::printf(
        "[TEST 15] Configurable num_slots=3 independent load/step/pack isolation (n0=%d, n1=%d, "
        "n2=%d) OK\n",
        n0,
        n1,
        n2
    );
    return true;
}

bool test_dirty_lanes_tail_zeroing_indexed_pub(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 991516ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 14; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    constexpr int G = 4;
    constexpr int m = 2;
    constexpr int K = 16;
    constexpr int N = G * m * K;  // 128
    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> cand_acts(static_cast<std::size_t>(G * m), -1);
    const auto& bf = pool.buffers(0);
    {
        BeliefSearchPool sp_tmp(tables_dir, 128, 4);
        for (int g = 0; g < G; ++g) {
            roots[static_cast<std::size_t>(g)] = pool.state(0, g);
            const auto sw = sample_conserved_worlds_b1_b2(
                sp_tmp.tables(),
                roots[static_cast<std::size_t>(g)],
                nullptr,
                nullptr,
                K,
                16000ULL + static_cast<u64>(g),
                1.35F,
                2,
                sp_tmp.rules()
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
    }

    Stage2WaveInput in{};
    in.root_states = roots.data();
    in.G = G;
    in.m = m;
    in.K = K;
    in.worlds_g_k_4x37 = worlds.data();
    in.cand_actions_g_m = cand_acts.data();
    in.world_valid_g_k = wvalid.data();
    in.wave_seed = 0xD1A700ULL;

    for (const int wv : {kWireVersionV72, kWireVersionV73}) {
        BeliefSearchPool sp(tables_dir, 256, 4, RuleConfig::tenhou_houou(), wv);
        sp.set_vgrp(make_test_vgrp());
        (void)sp.load_stage2_wave(0, in, 256);

        // Verify exact bit-identical flat_u32 against a brand-new pool buffer across both
        // serial (bucket=64: 40 -> 15 -> 25 -> 5 -> 0 -> 30) and parallel (bucket=128: 100 -> 35
        // -> 75 -> 12) sequences, plus an interleaved pack_slot_flat_pub_u32(0, 64) dirtying pass.
        auto verify_seq = [&](int bucket, std::initializer_list<int> seq) -> bool {
            int step_idx = 0;
            for (const int n_sel : seq) {
                std::vector<i32> ids(static_cast<std::size_t>(n_sel));
                for (int i = 0; i < n_sel; ++i) {
                    ids[static_cast<std::size_t>(i)] = (i * 3 + step_idx * 5) % N;
                }
                const FlatPartBuffer& fb = sp.pack_slot_flat_pub_indexed_u32(
                    0,
                    n_sel > 0 ? ids.data() : nullptr,
                    n_sel,
                    bucket
                );
                if (fb.dirty_maj != n_sel) {
                    std::fprintf(
                        stderr,
                        "FAIL[16]: wv=%d bucket=%d n_sel=%d dirty_maj=%d expected %d\n",
                        wv,
                        bucket,
                        n_sel,
                        fb.dirty_maj,
                        n_sel
                    );
                    return false;
                }

                // Fresh zeroed reference pool with never-used cached buffer.
                BeliefSearchPool sp_ref(tables_dir, 256, 4, RuleConfig::tenhou_houou(), wv);
                sp_ref.set_vgrp(make_test_vgrp());
                (void)sp_ref.load_stage2_wave(0, in, 256);
                const FlatPartBuffer& ref = sp_ref.pack_slot_flat_pub_indexed_u32(
                    0,
                    n_sel > 0 ? ids.data() : nullptr,
                    n_sel,
                    bucket
                );
                if (fb.layout.total_words != ref.layout.total_words ||
                    std::memcmp(
                        fb.flat_u32.ptr,
                        ref.flat_u32.ptr,
                        fb.layout.total_words * sizeof(u32)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[16]: wv=%d bucket=%d step=%d n_sel=%d flat_u32 mismatch vs fresh\n",
                        wv,
                        bucket,
                        step_idx,
                        n_sel
                    );
                    return false;
                }

                // Explicitly verify padded lanes [n_sel..bucket) have lc == 1 and el == 0.
                const auto* el_p =
                    reinterpret_cast<const i32*>(fb.flat_u32.ptr + fb.layout.meta_i32.start);
                const auto* lc_p = reinterpret_cast<const i32*>(
                    fb.flat_u32.ptr + fb.layout.meta_i32.start + static_cast<std::size_t>(bucket)
                );
                for (int i = n_sel; i < bucket; ++i) {
                    if (el_p[i] != 0 || lc_p[i] != 1) {
                        std::fprintf(
                            stderr,
                            "FAIL[16]: wv=%d bucket=%d n_sel=%d pad lane %d el=%d lc=%d\n",
                            wv,
                            bucket,
                            n_sel,
                            i,
                            el_p[i],
                            lc_p[i]
                        );
                        return false;
                    }
                }
                ++step_idx;
            }
            return true;
        };

        if (!verify_seq(64, {40, 15, 25, 5, 0, 30})) {
            return false;
        }
        // Interleave pack_slot_flat_pub_u32(0, 64) to dirty all 64 lanes, then shrink to 5.
        const FlatPartBuffer& full64 = sp.pack_slot_flat_pub_u32(0, 64);
        if (full64.dirty_maj != 64) {
            std::fprintf(
                stderr,
                "FAIL[16]: wv=%d pack_slot_flat_pub_u32 dirty_maj=%d expected 64\n",
                wv,
                full64.dirty_maj
            );
            return false;
        }
        if (!verify_seq(64, {5, 19, 3})) {
            return false;
        }
        if (!verify_seq(128, {100, 35, 75, 12})) {
            return false;
        }
    }

    std::printf(
        "[TEST 16] dirty_maj tail zeroing in pack_slot_flat_pub_indexed_u32 (v7.2 + v7.3, "
        "bucket=64 40->15->25->5->0->30 + pub_u32 interleave + bucket=128 parallel) OK\n"
    );
    return true;
}

bool test_auto_step_forced_and_fused_step_pack_parity(const std::string& tables_dir) {
    // Advance real games preferring fused Riichi so rollouts hit abundant forced 1-legal turns.
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 20261717ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 22; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            i32 pick = (lc > 0) ? aids[(s + g) % lc] : 0;
            for (int i = 0; i < lc && i < 32; ++i) {
                if (is_fused_riichi_action(aids[i])) {
                    pick = aids[i];
                    break;
                }
            }
            step_acts[static_cast<std::size_t>(g)] = pick;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    constexpr int G = 4;
    constexpr int K = 16;
    std::vector<int> chosen_g;
    const auto& bf = pool.buffers(0);
    // Prefer active mid-kyoku games with at least one seat already in Riichi and lc >= 2.
    for (int pass = 0; pass < 2 && static_cast<int>(chosen_g.size()) < G; ++pass) {
        for (int g = 0; g < 16 && static_cast<int>(chosen_g.size()) < G; ++g) {
            if (std::find(chosen_g.begin(), chosen_g.end(), g) != chosen_g.end()) {
                continue;
            }
            const State& st = pool.state(0, g);
            if (st.terminated != 0 || bf.legal_counts.ptr[g] < 2) {
                continue;
            }
            const bool any_riichi = st.players.riichi[0] || st.players.riichi[1] ||
                st.players.riichi[2] || st.players.riichi[3];
            if (pass == 0 && !any_riichi) {
                continue;
            }
            chosen_g.push_back(g);
        }
    }
    if (static_cast<int>(chosen_g.size()) < G) {
        for (int g = 0; g < 16 && static_cast<int>(chosen_g.size()) < G; ++g) {
            if (std::find(chosen_g.begin(), chosen_g.end(), g) == chosen_g.end()) {
                chosen_g.push_back(g);
            }
        }
    }
    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> pair_root_idx;
    std::vector<i32> pair_cand_actions;
    {
        BeliefSearchPool sp_tmp(tables_dir, 256, 4);
        for (int g = 0; g < G; ++g) {
            const int pg = chosen_g[static_cast<std::size_t>(g)];
            roots[static_cast<std::size_t>(g)] = pool.state(0, pg);
            const auto sw = sample_conserved_worlds_b1_b2(
                sp_tmp.tables(),
                roots[static_cast<std::size_t>(g)],
                nullptr,
                nullptr,
                K,
                17000ULL + static_cast<u64>(g),
                1.35F,
                2,
                sp_tmp.rules()
            );
            std::memcpy(
                worlds.data() + static_cast<std::size_t>(g * K) * 148U,
                sw.worlds_4x37.data(),
                static_cast<std::size_t>(K) * 148U
            );
            std::memcpy(wvalid.data() + static_cast<std::size_t>(g * K), sw.world_valid.data(), K);
            const int lc = bf.legal_counts.ptr[pg];
            for (int a = 0; a < 2; ++a) {
                pair_root_idx.push_back(g);
                pair_cand_actions.push_back(
                    (lc > 0) ? bf.cand_action_id_bk.ptr[pg * 32 + (a % lc)] : 0
                );
            }
        }
    }
    const int n_pairs = static_cast<int>(pair_root_idx.size());
    const int N = n_pairs * K;  // <= 128

    Stage2WaveRaggedInput in_rag{};
    in_rag.root_states = roots.data();
    in_rag.G = G;
    in_rag.K = K;
    in_rag.n_pairs = n_pairs;
    in_rag.worlds_g_k_4x37 = worlds.data();
    in_rag.pair_root_idx = pair_root_idx.data();
    in_rag.pair_cand_actions = pair_cand_actions.data();
    in_rag.world_valid_g_k = wvalid.data();
    in_rag.wave_seed = 0xF0ACED17ULL;

    // Pure state-dependent deterministic policy (invariant to outer wave index; lc==1 always -> 0).
    auto fill_policy_acts = [](const SearchSlotBank& bk, int total, std::vector<i32>& out) {
        out.assign(static_cast<std::size_t>(total), 0);
        for (int l = 0; l < total; ++l) {
            if (bk.active.ptr[l] == 0U) {
                continue;
            }
            const int lc = bk.legal_counts.ptr[l];
            if (lc <= 1) {
                out[static_cast<std::size_t>(l)] = 0;
                continue;
            }
            const i32* aids = bk.cand_action_id_bk.ptr + static_cast<std::size_t>(l) * 32U;
            int pick = -1;
            for (int i = 0; i < lc && i < 32; ++i) {
                if (aids[i] == kActionTsumo || aids[i] == kActionRon) {
                    pick = i;
                    break;
                }
            }
            if (pick < 0) {
                for (int i = 0; i < lc && i < 32; ++i) {
                    if (is_fused_riichi_action(aids[i])) {
                        pick = i;
                        break;
                    }
                }
            }
            if (pick < 0) {
                const State& st = bk.states[static_cast<std::size_t>(l)];
                pick = static_cast<int>(
                    (static_cast<u32>(st.step_count) * 13U +
                     static_cast<u32>(st.current_player) * 7U + static_cast<u32>(l)) %
                    static_cast<u32>(lc)
                );
            }
            out[static_cast<std::size_t>(l)] = pick;
        }
    };

    // Part A: Full-kyoku auto_step_forced=true vs false bit-exact parity.
    BeliefSearchPool sp_base(tables_dir, 256, 4);
    BeliefSearchPool sp_fast(tables_dir, 256, 4);
    const H3Grp2Mlp vgrp = make_test_vgrp();
    sp_base.set_vgrp(vgrp);
    sp_fast.set_vgrp(vgrp);

    int act_base = sp_base.load_stage2_wave_ragged(0, in_rag, 128, false);
    int act_fast = sp_fast.load_stage2_wave_ragged(0, in_rag, 128, true);
    int base_waves = 0;
    int fast_waves = 0;
    int base_lane_evals = 0;
    int fast_lane_evals = 0;
    std::vector<i32> acts;
    while (act_base > 0 && base_waves < 512) {
        base_lane_evals += act_base;
        fill_policy_acts(sp_base.slot_bank(0), N, acts);
        act_base = sp_base.step_wave(0, acts.data(), true, kDefaultPayoffPl120, false, false);
        ++base_waves;
    }
    while (act_fast > 0 && fast_waves < 512) {
        fast_lane_evals += act_fast;
        fill_policy_acts(sp_fast.slot_bank(0), N, acts);
        act_fast = sp_fast.step_wave(0, acts.data(), true, kDefaultPayoffPl120, false, true);
        ++fast_waves;
    }
    if (act_base != 0 || act_fast != 0) {
        std::fprintf(
            stderr,
            "FAIL[17]: rollouts did not finish act_base=%d act_fast=%d\n",
            act_base,
            act_fast
        );
        return false;
    }
    if (fast_waves > base_waves || fast_lane_evals >= base_lane_evals) {
        std::fprintf(
            stderr,
            "FAIL[17]: expected fast_waves <= base_waves and strictly fewer lane evals with "
            "auto_step_forced (fast=%d/%d vs base=%d/%d)\n",
            fast_waves,
            fast_lane_evals,
            base_waves,
            base_lane_evals
        );
        return false;
    }
    const auto& bkb = sp_base.slot_bank(0);
    const auto& bkf = sp_fast.slot_bank(0);
    for (int l = 0; l < N; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        if (bkf.latched.ptr[lu] != bkb.latched.ptr[lu] ||
            bkf.latched_term.ptr[lu] != bkb.latched_term.ptr[lu] ||
            std::memcmp(&bkf.leaf_util.ptr[lu], &bkb.leaf_util.ptr[lu], sizeof(float)) != 0 ||
            std::memcmp(
                bkf.leaf_rank4.ptr + lu * 4U,
                bkb.leaf_rank4.ptr + lu * 4U,
                4U * sizeof(float)
            ) != 0 ||
            std::memcmp(
                bkf.states[lu].round.score,
                bkb.states[lu].round.score,
                sizeof(bkb.states[lu].round.score)
            ) != 0 ||
            bkf.states[lu].step_count != bkb.states[lu].step_count) {
            std::fprintf(
                stderr,
                "FAIL[17]: bit-exact parity mismatch at lane=%d util=(%.8f vs %.8f) "
                "latched=(%u vs %u) step_cnt=(%d vs %d)\n",
                l,
                bkf.leaf_util.ptr[lu],
                bkb.leaf_util.ptr[lu],
                static_cast<unsigned>(bkf.latched.ptr[lu]),
                static_cast<unsigned>(bkb.latched.ptr[lu]),
                bkf.states[lu].step_count,
                bkb.states[lu].step_count
            );
            return false;
        }
    }

    // Verify fixed-ply (pair_max_ply > 0) is 100% unaffected by auto_step_forced=true.
    std::vector<i32> fixed_mp(static_cast<std::size_t>(n_pairs), 4);
    Stage2WaveRaggedInput in_fixed = in_rag;
    in_fixed.pair_max_ply = fixed_mp.data();
    const int fa_b = sp_base.load_stage2_wave_ragged(1, in_fixed, 128, false);
    const int fa_f = sp_fast.load_stage2_wave_ragged(1, in_fixed, 128, true);
    if (fa_b != fa_f) {
        std::fprintf(stderr, "FAIL[17]: fixed-ply load active mismatch %d vs %d\n", fa_f, fa_b);
        return false;
    }
    for (int st = 0; st < 4; ++st) {
        fill_policy_acts(sp_base.slot_bank(1), N, acts);
        const int ab = sp_base.step_wave(1, acts.data(), true, kDefaultPayoffPl120, false, false);
        const int af = sp_fast.step_wave(1, acts.data(), true, kDefaultPayoffPl120, false, true);
        if (ab != af) {
            std::fprintf(
                stderr,
                "FAIL[17]: fixed-ply step %d active mismatch %d vs %d\n",
                st,
                af,
                ab
            );
            return false;
        }
    }
    for (int l = 0; l < N; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        if (sp_fast.slot_bank(1).states[lu].step_count !=
            sp_base.slot_bank(1).states[lu].step_count) {
            std::fprintf(stderr, "FAIL[17]: fixed-ply step_count drifted at lane=%d\n", l);
            return false;
        }
    }

    // Part B: Fused step_wave_and_pack_pub exact parity against separate step_wave + pack_pub_*.
    BeliefSearchPool sp_cmp(tables_dir, 256, 4);
    sp_cmp.set_vgrp(vgrp);
    int n_sep = sp_cmp.load_stage2_wave_ragged(0, in_rag, 128, true);
    int n_fus = sp_cmp.load_stage2_wave_ragged(1, in_rag, 128, true);
    if (n_sep != n_fus || n_sep <= 0) {
        std::fprintf(stderr, "FAIL[17]: Part B load mismatch %d vs %d\n", n_sep, n_fus);
        return false;
    }

    // Error checks on step_wave_and_pack_pub must throw without mutating slot state.
    const int buckets[4] = {16, 32, 64, 128};
    const int bad_buckets[1] = {0};
    std::vector<i32> short_acts(static_cast<std::size_t>(std::max(0, N - 1)), 0);
    bool threw_short = false;
    bool threw_empty_b = false;
    bool threw_bad_b = false;
    try {
        (void)sp_cmp.step_wave_and_pack_pub(
            1,
            short_acts.data(),
            static_cast<int>(short_acts.size()),
            true,
            buckets,
            4
        );
    } catch (const std::invalid_argument&) {
        threw_short = true;
    }
    try {
        fill_policy_acts(sp_cmp.slot_bank(1), N, acts);
        (void)sp_cmp.step_wave_and_pack_pub(1, acts.data(), N, true, nullptr, 0);
    } catch (const std::invalid_argument&) {
        threw_empty_b = true;
    }
    try {
        (void)sp_cmp.step_wave_and_pack_pub(1, acts.data(), N, true, bad_buckets, 1);
    } catch (const std::invalid_argument&) {
        threw_bad_b = true;
    }
    if (!threw_short || !threw_empty_b || !threw_bad_b || sp_cmp.slot_bank(1).n_active != n_fus) {
        std::fprintf(stderr, "FAIL[17]: step_wave_and_pack_pub error validation failed\n");
        return false;
    }

    bool saw_zero_copy_same_bucket = false;
    bool saw_bucket_drop_swap = false;
    bool saw_compact_fast_path = false;
    int cmp_waves = 0;
    int prev_b = sp_cmp.slot_bank(1).active_pub_bucket;
    const FlatPartBuffer* prev_fb = sp_cmp.slot_bank(1).cur_pub_buf;
    std::vector<i32> acts0, acts1, sep_ids;

    auto fill_compact_policy_acts = [](const SearchSlotBank& bk, std::vector<i32>& out) {
        const int b_cur = bk.active_pub_bucket;
        const int n_comp = bk.n_compacted;
        // Mimic search_v8_tpu.py: TPU returns arr[0..b_cur) and Python slices arr[:n_lanes].
        const int out_len = std::min(bk.n_lanes, b_cur);
        out.assign(static_cast<std::size_t>(std::max(out_len, n_comp)), 0);
        const FlatPartBuffer& fb = *(bk.cur_pub_buf != nullptr ? bk.cur_pub_buf : &bk.flat_pub);
        const auto* lc_d = reinterpret_cast<const i32*>(
            fb.flat_u32.ptr + fb.layout.meta_i32.start + static_cast<std::size_t>(fb.layout.b_maj)
        );
        for (int i = 0; i < n_comp; ++i) {
            const int orig = bk.compact_mode ? bk.active_orig_idx.ptr[i] : i;
            if (bk.active.ptr[orig] == 0U) {
                continue;
            }
            const int lc = lc_d[static_cast<std::size_t>(i)];
            if (lc <= 1) {
                out[static_cast<std::size_t>(i)] = 0;
                continue;
            }
            const i32* aids = bk.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U;
            int pick = -1;
            for (int c = 0; c < lc && c < 32; ++c) {
                if (aids[c] == kActionTsumo || aids[c] == kActionRon) {
                    pick = c;
                    break;
                }
            }
            if (pick < 0) {
                for (int c = 0; c < lc && c < 32; ++c) {
                    if (is_fused_riichi_action(aids[c])) {
                        pick = c;
                        break;
                    }
                }
            }
            if (pick < 0) {
                const State& st = bk.states[static_cast<std::size_t>(orig)];
                pick = static_cast<int>(
                    (static_cast<u32>(st.step_count) * 13U +
                     static_cast<u32>(st.current_player) * 7U + static_cast<u32>(orig)) %
                    static_cast<u32>(lc)
                );
            }
            out[static_cast<std::size_t>(i)] = pick;
        }
    };

    while (n_sep > 0 && cmp_waves < 512) {
        fill_policy_acts(sp_cmp.slot_bank(0), N, acts0);
        fill_compact_policy_acts(sp_cmp.slot_bank(1), acts1);
        n_sep = sp_cmp.step_wave(0, acts0.data(), true, kDefaultPayoffPl120, false, true);
        const StepAndPackResult r = sp_cmp.step_wave_and_pack_pub(
            1,
            acts1.data(),
            static_cast<int>(acts1.size()),
            true,
            buckets,
            4,
            kDefaultPayoffPl120,
            true
        );
        if (r.n_active != n_sep) {
            std::fprintf(
                stderr,
                "FAIL[17]: Part B wave=%d n_active mismatch %d vs %d\n",
                cmp_waves,
                r.n_active,
                n_sep
            );
            return false;
        }
        if (n_sep == 0) {
            if (r.bucket != 0 || r.is_indexed || r.flat_buf != nullptr || r.act_ids != nullptr) {
                std::fprintf(stderr, "FAIL[17]: Part B terminal result not empty\n");
                return false;
            }
            break;
        }
        int b_exp = buckets[3];
        for (int bi : buckets) {
            if (bi >= n_sep) {
                b_exp = bi;
                break;
            }
        }
        const auto& bk0 = sp_cmp.slot_bank(0);
        const auto& bk1 = sp_cmp.slot_bank(1);
        if (r.bucket != b_exp || r.is_indexed || r.act_ids != nullptr || r.flat_buf == nullptr ||
            r.flat_buf != bk1.cur_pub_buf) {
            std::fprintf(
                stderr,
                "FAIL[17]: Part B wave=%d compact contract violated b=%d exp=%d idx=%d\n",
                cmp_waves,
                r.bucket,
                b_exp,
                r.is_indexed ? 1 : 0
            );
            return false;
        }
        if (b_exp == prev_b) {
            saw_zero_copy_same_bucket = true;
            if (bk1.compact_mode) {
                saw_compact_fast_path = true;
            }
            if (r.flat_buf != prev_fb) {
                std::fprintf(
                    stderr,
                    "FAIL[17]: Part B wave=%d same-bucket path was not zero-copy\n",
                    cmp_waves
                );
                return false;
            }
            if (!bk1.compact_mode) {
                const FlatPartBuffer& ref_fb = sp_cmp.pack_slot_flat_pub_u32(0, b_exp);
                if (r.flat_buf->layout.total_words != ref_fb.layout.total_words ||
                    std::memcmp(
                        r.flat_buf->flat_u32.ptr,
                        ref_fb.flat_u32.ptr,
                        ref_fb.layout.total_words * sizeof(u32)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[17]: Part B wave=%d pre-compact zero-copy mismatch\n",
                        cmp_waves
                    );
                    return false;
                }
            }
        } else {
            saw_bucket_drop_swap = true;
            sep_ids.clear();
            for (int l = 0; l < bk0.n_lanes; ++l) {
                if (bk0.active.ptr[l] != 0U) {
                    sep_ids.push_back(l);
                }
            }
            const FlatPartBuffer& ref_fb = sp_cmp.pack_slot_flat_pub_indexed_u32(
                0,
                sep_ids.data(),
                static_cast<int>(sep_ids.size()),
                b_exp
            );
            if (!bk1.compact_mode || bk1.n_compacted != n_sep || r.flat_buf == prev_fb ||
                static_cast<int>(sep_ids.size()) != n_sep ||
                std::memcmp(
                    bk1.active_orig_idx.ptr,
                    sep_ids.data(),
                    static_cast<std::size_t>(n_sep) * sizeof(i32)
                ) != 0 ||
                r.flat_buf->layout.total_words != ref_fb.layout.total_words ||
                std::memcmp(
                    r.flat_buf->flat_u32.ptr,
                    ref_fb.flat_u32.ptr,
                    ref_fb.layout.total_words * sizeof(u32)
                ) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[17]: Part B wave=%d bucket-drop swap mismatch (%d->%d)\n",
                    cmp_waves,
                    prev_b,
                    b_exp
                );
                return false;
            }
        }
        prev_b = b_exp;
        prev_fb = r.flat_buf;
        ++cmp_waves;
    }
    if (!saw_zero_copy_same_bucket || !saw_bucket_drop_swap || !saw_compact_fast_path) {
        std::fprintf(
            stderr,
            "FAIL[17]: Part B coverage gap zc=%d drop=%d compact_fast=%d\n",
            saw_zero_copy_same_bucket ? 1 : 0,
            saw_bucket_drop_swap ? 1 : 0,
            saw_compact_fast_path ? 1 : 0
        );
        return false;
    }
    for (int l = 0; l < N; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& bk0 = sp_cmp.slot_bank(0);
        const auto& bk1 = sp_cmp.slot_bank(1);
        if (bk1.latched.ptr[lu] != bk0.latched.ptr[lu] ||
            bk1.latched_term.ptr[lu] != bk0.latched_term.ptr[lu] ||
            std::memcmp(&bk1.leaf_util.ptr[lu], &bk0.leaf_util.ptr[lu], sizeof(float)) != 0 ||
            std::memcmp(
                bk1.leaf_rank4.ptr + lu * 4U,
                bk0.leaf_rank4.ptr + lu * 4U,
                4U * sizeof(float)
            ) != 0 ||
            std::memcmp(
                bk1.states[lu].round.score,
                bk0.states[lu].round.score,
                sizeof(bk0.states[lu].round.score)
            ) != 0 ||
            bk1.states[lu].step_count != bk0.states[lu].step_count) {
            std::fprintf(stderr, "FAIL[17]: Part B final bit-exact mismatch at lane=%d\n", l);
            return false;
        }
    }

    std::printf(
        "[TEST 17] auto_step_forced bit-exact full-kyoku parity (waves %d->%d, lane_evals "
        "%d->%d) + fixed-ply guard + compact-swap step_wave_and_pack_pub parity (%d waves) OK\n",
        base_waves,
        fast_waves,
        base_lane_evals,
        fast_lane_evals,
        cmp_waves
    );
    return true;
}

bool test_compact_swap_multi_bucket_drop_v72_v73_parity(const std::string& tables_dir) {
    // Advance real games preferring fused Riichi so rollouts traverse 128 -> 64 -> 32 -> 16 -> 0.
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 20261818ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 16; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            i32 pick = (lc > 0) ? aids[(s * 3 + g) % lc] : 0;
            for (int i = 0; i < lc && i < 32; ++i) {
                if (is_fused_riichi_action(aids[i])) {
                    pick = aids[i];
                    break;
                }
            }
            step_acts[static_cast<std::size_t>(g)] = pick;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    constexpr int G = 4;
    constexpr int K = 16;
    constexpr int N = G * 2 * K;  // 128
    std::vector<int> chosen_g;
    const auto& bf = pool.buffers(0);
    for (int g = 0; g < 16 && static_cast<int>(chosen_g.size()) < G; ++g) {
        if (pool.state(0, g).terminated == 0 && bf.legal_counts.ptr[g] >= 2) {
            chosen_g.push_back(g);
        }
    }
    for (int g = 0; g < 16 && static_cast<int>(chosen_g.size()) < G; ++g) {
        if (std::find(chosen_g.begin(), chosen_g.end(), g) == chosen_g.end()) {
            chosen_g.push_back(g);
        }
    }
    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> pair_root_idx;
    std::vector<i32> pair_cand_actions;
    {
        BeliefSearchPool sp_tmp(tables_dir, 256, 4);
        for (int g = 0; g < G; ++g) {
            const int pg = chosen_g[static_cast<std::size_t>(g)];
            roots[static_cast<std::size_t>(g)] = pool.state(0, pg);
            const auto sw = sample_conserved_worlds_b1_b2(
                sp_tmp.tables(),
                roots[static_cast<std::size_t>(g)],
                nullptr,
                nullptr,
                K,
                18000ULL + static_cast<u64>(g),
                1.35F,
                2,
                sp_tmp.rules()
            );
            std::memcpy(
                worlds.data() + static_cast<std::size_t>(g * K) * 148U,
                sw.worlds_4x37.data(),
                static_cast<std::size_t>(K) * 148U
            );
            std::memcpy(wvalid.data() + static_cast<std::size_t>(g * K), sw.world_valid.data(), K);
            const int lc = bf.legal_counts.ptr[pg];
            for (int a = 0; a < 2; ++a) {
                pair_root_idx.push_back(g);
                pair_cand_actions.push_back(
                    (lc > 0) ? bf.cand_action_id_bk.ptr[pg * 32 + (a % lc)] : 0
                );
            }
        }
    }

    auto pick_state_cand = [](const State& st, const i32* aids, int lc, int orig) -> int {
        if (lc <= 1) {
            return 0;
        }
        for (int c = 0; c < lc && c < 32; ++c) {
            if (aids[c] == kActionTsumo || aids[c] == kActionRon) {
                return c;
            }
        }
        for (int c = 0; c < lc && c < 32; ++c) {
            if (is_fused_riichi_action(aids[c])) {
                return c;
            }
        }
        return static_cast<int>(
            (static_cast<u32>(st.step_count) * 17U + static_cast<u32>(st.current_player) * 5U +
             static_cast<u32>(orig)) %
            static_cast<u32>(lc)
        );
    };

    const H3Grp2Mlp vgrp = make_test_vgrp();
    const int buckets[4] = {16, 32, 64, 128};
    int total_drops_all = 0;
    int total_fast_all = 0;

    for (const int wv : {kWireVersionV72, kWireVersionV73}) {
        BeliefSearchPool sp(tables_dir, 256, 4, RuleConfig::tenhou_houou(), wv);
        sp.set_vgrp(vgrp);
        const bool is_v73 = (wv >= kWireVersionV73);
        const auto evu = static_cast<std::size_t>(sp.max_events());

        // Run 2 consecutive waves on the SAME slots (wave 2 exercises dirty_maj reuse on cached
        // bucket buffers after wave 1 left compact_mode == true).
        for (int wave_idx = 0; wave_idx < 2; ++wave_idx) {
            Stage2WaveRaggedInput in{};
            in.root_states = roots.data();
            in.G = G;
            in.K = K;
            in.n_pairs = static_cast<int>(pair_root_idx.size());
            in.worlds_g_k_4x37 = worlds.data();
            in.pair_root_idx = pair_root_idx.data();
            in.pair_cand_actions = pair_cand_actions.data();
            in.world_valid_g_k = wvalid.data();
            in.wave_seed = 0x18C0A100ULL + static_cast<u64>(wave_idx) * 0x9E37U;

            int n_sep = sp.load_stage2_wave_ragged(0, in, 128, true);
            const int n_fus = sp.load_stage2_wave_ragged(1, in, 128, true);
            const auto& bk0 = sp.slot_bank(0);
            const auto& bk1 = sp.slot_bank(1);
            if (n_sep != n_fus || n_sep <= 0 || bk1.compact_mode ||
                bk1.cur_pub_buf != &bk1.flat_pub || bk1.active_pub_bucket != 128 ||
                bk1.n_compacted != N) {
                std::fprintf(
                    stderr,
                    "FAIL[18]: wv=%d wave=%d load reset invariant violated\n",
                    wv,
                    wave_idx
                );
                return false;
            }

            int prev_b = 128;
            const FlatPartBuffer* prev_fb = bk1.cur_pub_buf;
            int drops = 0;
            int compact_fast = 0;
            int ply = 0;
            std::vector<i32> acts0(N, 0), acts1, sep_ids;
            while (n_sep > 0 && ply < 512) {
                // Legacy slot 0 actions (orig-indexed).
                for (int l = 0; l < N; ++l) {
                    if (bk0.active.ptr[l] == 0U) {
                        acts0[static_cast<std::size_t>(l)] = 0;
                        continue;
                    }
                    acts0[static_cast<std::size_t>(l)] = pick_state_cand(
                        bk0.states[static_cast<std::size_t>(l)],
                        bk0.cand_action_id_bk.ptr + static_cast<std::size_t>(l) * 32U,
                        bk0.legal_counts.ptr[l],
                        l
                    );
                }
                // Compact slot 1 actions (compact-slot indexed, length min(N, active_pub_bucket)).
                const int n_comp = bk1.n_compacted;
                acts1.assign(
                    static_cast<std::size_t>(std::max(std::min(N, bk1.active_pub_bucket), n_comp)),
                    0
                );
                const FlatPartBuffer& cur_fb = *bk1.cur_pub_buf;
                const auto* lc1 = reinterpret_cast<const i32*>(
                    cur_fb.flat_u32.ptr + cur_fb.layout.meta_i32.start +
                    static_cast<std::size_t>(cur_fb.layout.b_maj)
                );
                for (int i = 0; i < n_comp; ++i) {
                    const int orig = bk1.compact_mode ? bk1.active_orig_idx.ptr[i] : i;
                    if (bk1.active.ptr[orig] == 0U) {
                        continue;
                    }
                    acts1[static_cast<std::size_t>(i)] = pick_state_cand(
                        bk1.states[static_cast<std::size_t>(orig)],
                        bk1.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U,
                        lc1[static_cast<std::size_t>(i)],
                        orig
                    );
                }

                n_sep = sp.step_wave(0, acts0.data(), true, kDefaultPayoffPl120, false, true);
                const StepAndPackResult r = sp.step_wave_and_pack_pub(
                    1,
                    acts1.data(),
                    static_cast<int>(acts1.size()),
                    true,
                    buckets,
                    4,
                    kDefaultPayoffPl120,
                    true
                );
                if (r.n_active != n_sep) {
                    std::fprintf(
                        stderr,
                        "FAIL[18]: wv=%d wave=%d ply=%d n_act %d vs %d\n",
                        wv,
                        wave_idx,
                        ply,
                        r.n_active,
                        n_sep
                    );
                    return false;
                }
                if (n_sep == 0) {
                    if (r.bucket != 0 || r.is_indexed || r.flat_buf != nullptr ||
                        r.act_ids != nullptr) {
                        std::fprintf(stderr, "FAIL[18]: wv=%d terminal result dirty\n", wv);
                        return false;
                    }
                    break;
                }

                int b_exp = buckets[3];
                for (int bi : buckets) {
                    if (bi >= n_sep) {
                        b_exp = bi;
                        break;
                    }
                }
                if (r.bucket != b_exp || r.is_indexed || r.act_ids != nullptr ||
                    r.flat_buf == nullptr || r.flat_buf != bk1.cur_pub_buf) {
                    std::fprintf(
                        stderr,
                        "FAIL[18]: wv=%d wave=%d ply=%d result metadata mismatch\n",
                        wv,
                        wave_idx,
                        ply
                    );
                    return false;
                }

                if (b_exp < prev_b) {
                    ++drops;
                    sep_ids.clear();
                    for (int l = 0; l < N; ++l) {
                        if (bk0.active.ptr[l] != 0U) {
                            sep_ids.push_back(l);
                        }
                    }
                    const FlatPartBuffer& ref_fb = sp.pack_slot_flat_pub_indexed_u32(
                        0,
                        sep_ids.data(),
                        static_cast<int>(sep_ids.size()),
                        b_exp
                    );
                    if (r.flat_buf == prev_fb || !bk1.compact_mode || bk1.n_compacted != n_sep ||
                        r.flat_buf->dirty_maj != n_sep ||
                        r.flat_buf->layout.total_words != ref_fb.layout.total_words ||
                        std::memcmp(
                            r.flat_buf->flat_u32.ptr,
                            ref_fb.flat_u32.ptr,
                            ref_fb.layout.total_words * sizeof(u32)
                        ) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[18]: wv=%d wave=%d ply=%d drop %d->%d flat_u32 mismatch\n",
                            wv,
                            wave_idx,
                            ply,
                            prev_b,
                            b_exp
                        );
                        return false;
                    }
                } else {
                    if (r.flat_buf != prev_fb) {
                        std::fprintf(
                            stderr,
                            "FAIL[18]: wv=%d wave=%d ply=%d same-bucket copied unexpectedly\n",
                            wv,
                            wave_idx,
                            ply
                        );
                        return false;
                    }
                    if (bk1.compact_mode) {
                        ++compact_fast;
                    }
                    // Verify every compact slot [0..bk1.n_compacted) and padded tail [n_comp..b_exp)
                    // matches slot 0 bit-for-bit (including v7.3 tok_ext/cand_feat and cleared lc=1).
                    const auto& DL = r.flat_buf->layout;
                    const u32* base = r.flat_buf->flat_u32.ptr;
                    const auto bu = static_cast<std::size_t>(b_exp);
                    const auto* tok_p = reinterpret_cast<const u16*>(base + DL.maj_tok_u16.start);
                    const auto* ext_p = is_v73
                        ? reinterpret_cast<const u16*>(base + DL.maj_tok_ext_u16.start)
                        : nullptr;
                    const auto* cf_p = is_v73
                        ? reinterpret_cast<const u16*>(base + DL.maj_cand_feat_u16.start)
                        : nullptr;
                    const u32* ev_p = base + DL.maj_ev_u32.start;
                    const auto* db_p = reinterpret_cast<const i8*>(base + DL.maj_desc_bk_i8.start);
                    const auto* el_p = reinterpret_cast<const i32*>(base + DL.meta_i32.start);
                    const auto* lc_p = reinterpret_cast<const i32*>(base + DL.meta_i32.start + bu);
                    for (int i = 0; i < b_exp; ++i) {
                        const auto iu = static_cast<std::size_t>(i);
                        const int orig = (i < bk1.n_compacted)
                            ? (bk1.compact_mode ? bk1.active_orig_idx.ptr[i] : i)
                            : -1;
                        if (orig >= 0 && bk1.active.ptr[orig] != 0U) {
                            const auto ou = static_cast<std::size_t>(orig);
                            const bool ok_base = std::memcmp(
                                                     tok_p + iu * 39U * 128U,
                                                     bk0.tok_pub_u16.ptr + ou * 39U * 128U,
                                                     39U * 128U * sizeof(u16)
                                                 ) == 0 &&
                                std::memcmp(
                                    ev_p + iu * evu,
                                    bk0.events_u32.ptr + ou * evu,
                                    evu * sizeof(u32)
                                ) == 0 &&
                                std::memcmp(
                                    db_p + iu * 32U * 16U,
                                    bk0.desc_bk.ptr + ou * 32U * 16U,
                                    32U * 16U
                                ) == 0 &&
                                el_p[iu] == bk0.event_lens.ptr[ou] &&
                                lc_p[iu] == bk0.legal_counts.ptr[ou];
                            const bool ok_v73 = !is_v73 ||
                                (std::memcmp(
                                     ext_p + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                     bk0.tok_ext_u16.ptr +
                                         ou * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                     static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                                 ) == 0 &&
                                 std::memcmp(
                                     cf_p + iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                     bk0.cand_feat_u16.ptr +
                                         ou * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                     static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                                 ) == 0);
                            if (!ok_base || !ok_v73) {
                                std::fprintf(
                                    stderr,
                                    "FAIL[18]: wv=%d wave=%d ply=%d active slot i=%d orig=%d "
                                    "mismatch\n",
                                    wv,
                                    wave_idx,
                                    ply,
                                    i,
                                    orig
                                );
                                return false;
                            }
                        } else {
                            if (el_p[iu] != 0 || lc_p[iu] != 1) {
                                std::fprintf(
                                    stderr,
                                    "FAIL[18]: wv=%d wave=%d ply=%d inactive/pad slot i=%d "
                                    "el=%d lc=%d\n",
                                    wv,
                                    wave_idx,
                                    ply,
                                    i,
                                    el_p[iu],
                                    lc_p[iu]
                                );
                                return false;
                            }
                        }
                    }
                }
                prev_b = b_exp;
                prev_fb = r.flat_buf;
                ++ply;
            }

            if (n_sep != 0 || drops < 3 || compact_fast < 2) {
                std::fprintf(
                    stderr,
                    "FAIL[18]: wv=%d wave=%d insufficient bucket drops/fast plies (n_sep=%d "
                    "drops=%d compact_fast=%d)\n",
                    wv,
                    wave_idx,
                    n_sep,
                    drops,
                    compact_fast
                );
                return false;
            }
            for (int l = 0; l < N; ++l) {
                const auto lu = static_cast<std::size_t>(l);
                if (bk1.latched.ptr[lu] != bk0.latched.ptr[lu] ||
                    bk1.latched_term.ptr[lu] != bk0.latched_term.ptr[lu] ||
                    std::memcmp(&bk1.leaf_util.ptr[lu], &bk0.leaf_util.ptr[lu], sizeof(float)) !=
                        0 ||
                    std::memcmp(
                        bk1.leaf_rank4.ptr + lu * 4U,
                        bk0.leaf_rank4.ptr + lu * 4U,
                        4U * sizeof(float)
                    ) != 0 ||
                    std::memcmp(
                        bk1.states[lu].round.score,
                        bk0.states[lu].round.score,
                        sizeof(bk0.states[lu].round.score)
                    ) != 0 ||
                    bk1.states[lu].step_count != bk0.states[lu].step_count) {
                    std::fprintf(
                        stderr,
                        "FAIL[18]: wv=%d wave=%d final bit-exact mismatch at lane=%d\n",
                        wv,
                        wave_idx,
                        l
                    );
                    return false;
                }
            }
            total_drops_all += drops;
            total_fast_all += compact_fast;
        }
    }

    std::printf(
        "[TEST 18] compact-swap multi-bucket-drop 128->64->32->16->0 parity (v7.2 + v7.3, 2 "
        "consecutive waves/wire, total_drops=%d, compact_fast_plies=%d) OK\n",
        total_drops_all,
        total_fast_all
    );
    return true;
}

bool test_pass4_avx512_vgrp_and_fast_kyoku_latch_parity(const std::string& tables_dir) {
    // Part A: Transposed AVX-512 H3Grp2Mlp::eval_mlp_only vs reference scalar dot-product
    // (0-byte memcmp identity across 256 diverse states + copy/load_bytes round-trip).
    const H3Grp2Mlp vgrp = make_test_vgrp();
    const std::vector<u8> raw_bytes = vgrp.save_bytes();
    H3Grp2Mlp vgrp_copy = vgrp;
    H3Grp2Mlp vgrp_reloaded;
    vgrp_reloaded.load_bytes(raw_bytes.data(), raw_bytes.size());

    std::array<float, kH3Grp2PayloadFloats> w_ref{};
    std::memcpy(w_ref.data(), raw_bytes.data() + kH3Grp2HeaderBytes, kH3Grp2PayloadFloats * 4U);

    auto ref_eval_mlp = [&](const i32 sc_pts[4],
                            const u8 init_wind[4],
                            int gk,
                            int honba,
                            int kyo,
                            const float payoff[4],
                            const AgariCertRuleParams& r) -> GrpEvalResult {
        GrpEvalResult res{};
        u8 iw[4];
        H3Grp2Mlp::sanitize_iw(init_wind, iw);
        float x[25], h1[128], h2[128], lg[24];
        H3Grp2Mlp::encode_features(sc_pts, iw, gk, honba, kyo, r, x);
        auto lin_ref = [](const float* in,
                          const float* w,
                          const float* b,
                          float* o,
                          int ni,
                          int no,
                          bool act) {
            for (int j = 0; j < no; ++j) {
                float s = b[j];
                const float* row = w + static_cast<std::size_t>(j) * static_cast<std::size_t>(ni);
                for (int i = 0; i < ni; ++i) {
                    s += row[i] * in[i];
                }
                o[j] = act ? (s / (1.0F + std::exp(-s))) : s;
            }
        };
        lin_ref(
            x,
            w_ref.data() + H3Grp2Mlp::kOffW1,
            w_ref.data() + H3Grp2Mlp::kOffB1,
            h1,
            25,
            128,
            true
        );
        lin_ref(
            h1,
            w_ref.data() + H3Grp2Mlp::kOffW2,
            w_ref.data() + H3Grp2Mlp::kOffB2,
            h2,
            128,
            128,
            true
        );
        lin_ref(
            h2,
            w_ref.data() + H3Grp2Mlp::kOffW3,
            w_ref.data() + H3Grp2Mlp::kOffB3,
            lg,
            128,
            24,
            false
        );
        const float mx = *std::max_element(lg, lg + 24);
        float p24[24];
        float sum = 0.0F;
        for (int o = 0; o < 24; ++o) {
            p24[o] = std::exp(lg[o] - mx);
            sum += p24[o];
        }
        const float inv = (sum > 0.0F) ? (1.0F / sum) : (1.0F / 24.0F);
        for (int o = 0; o < 24; ++o) {
            p24[o] *= inv;
        }
        float miw[4][4] = {};
        for (int p = 0; p < 24; ++p) {
            for (int rk = 0; rk < 4; ++rk) {
                miw[kPerms24[p][rk]][rk] += p24[p];
            }
        }
        for (int ph = 0; ph < 4; ++ph) {
            for (int rk = 0; rk < 4; ++rk) {
                res.probs[ph][rk] = miw[iw[ph]][rk];
                res.util[ph] += res.probs[ph][rk] * payoff[rk];
            }
        }
        return res;
    };

    for (int tc = 0; tc < 256; ++tc) {
        const u64 h0 = splitmix64(0x19A0100ULL + static_cast<u64>(tc));
        i32 sc[4];
        i32 rem = 100000;
        for (int p = 0; p < 3; ++p) {
            const int delta =
                static_cast<int>((h0 >> static_cast<u32>(p * 16)) & 0xFFU) * 200 - 25000;
            sc[p] = 25000 + delta;
            rem -= sc[p];
        }
        sc[3] = rem;
        const u8* iw = kPerms24[tc % 24];
        const int gk = tc % 12;
        const int honba = (tc / 12) % 9;
        const int kyo = (tc / 37) % 5;
        AgariCertRuleParams cr{};
        cr.west_round_enabled = ((tc & 1) == 0);
        cr.round_limit = ((tc & 2) == 0) ? 7 : 3;

        const GrpEvalResult ref = ref_eval_mlp(sc, iw, gk, honba, kyo, kDefaultPayoffPl120, cr);
        const GrpEvalResult got =
            vgrp.eval_mlp_only(sc, iw, gk, honba, kyo, kDefaultPayoffPl120, cr);
        const GrpEvalResult got_c =
            vgrp_copy.eval_mlp_only(sc, iw, gk, honba, kyo, kDefaultPayoffPl120, cr);
        const GrpEvalResult got_r =
            vgrp_reloaded.eval_mlp_only(sc, iw, gk, honba, kyo, kDefaultPayoffPl120, cr);
        if (std::memcmp(&got_c.probs, &got.probs, sizeof(got.probs)) != 0 ||
            std::memcmp(&got_c.util, &got.util, sizeof(got.util)) != 0 ||
            std::memcmp(&got_r.probs, &got.probs, sizeof(got.probs)) != 0 ||
            std::memcmp(&got_r.util, &got.util, sizeof(got.util)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[19]: transposed H3Grp2Mlp copy/reload bit mismatch at tc=%d\n",
                tc
            );
            return false;
        }
        float max_p_err = 0.0F;
        float max_u_err = 0.0F;
        for (int ph = 0; ph < 4; ++ph) {
            max_u_err = std::max(max_u_err, std::fabs(got.util[ph] - ref.util[ph]));
            for (int rk = 0; rk < 4; ++rk) {
                max_p_err = std::max(max_p_err, std::fabs(got.probs[ph][rk] - ref.probs[ph][rk]));
            }
        }
        if (max_p_err > 1.0e-6F || max_u_err > 1.0e-6F) {
            std::fprintf(
                stderr,
                "FAIL[19]: transposed H3Grp2Mlp error > 1e-6 at tc=%d p_err=%.3e u_err=%.3e\n",
                tc,
                max_p_err,
                max_u_err
            );
            return false;
        }
    }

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
    constexpr int Np = Gp * 2 * Kp;  // 64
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

bool test_south4_west_exact_playout(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);
    const H3Grp2Mlp vgrp = make_test_vgrp();
    sp.set_vgrp(vgrp);
    const Tables& tables = sp.tables();
    const RuleConfig rules = sp.rules();

    auto make_midround_tsumo_root =
        [&](int round_num, int dealer, const i32 sc100[4], int honba, int kyotaku, u64 seed)
        -> State {
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = rules;
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(tables, rules, seed, 1U, wslot);
        State st{};
        reset_with_dealer(tables, st, 0, wslot.round, ecfg_lin);
        st.current_player = 0;
        st.round.dealer = static_cast<i8>(dealer);
        for (int p = 0; p < kPlayers; ++p) {
            st.round.seat_wind[p] = static_cast<i8>((p - dealer + kPlayers) % kPlayers);
            st.round.score[p] = sc100[p];
        }
        st.round.round = static_cast<i8>(round_num);
        st.round.round_limit = 7;
        st.round.honba = honba;
        st.round.kyotaku = static_cast<i8>(kyotaku);
        // 4 non-claimed discards + 5 live draws (next_deck_ix=78) => not first turn (no Tenhou).
        const int disc4[4] = {0, 8, 9, 17};
        for (int p = 0; p < kPlayers; ++p) {
            st.players.river[p][0] = river_pack_discard(disc4[p], false, false);
            st.players.discard_counts[p] = 1;
        }
        st.round.next_deck_ix = kFirstDrawIndex - 5;
        st.round.dora_indicators[0] = 27;  // East -> dora South (not in Tanyao hand)
        st.round.deck[kFirstDoraIndicatorIndex] = 27;
        // Clean closed Tanyao Tsumo (2 han 30 fu: 500/1000 non-dealer or 1000-all dealer).
        i8 h37[kTileTypesWithRed] = {};
        const int tiles14[14] = {1, 2, 3, 4, 5, 6, 10, 11, 12, 23, 24, 25, 16, 16};
        for (int t : tiles14) {
            ++h37[t];
        }
        set_player_hand(st.players, 0, h37);
        st.round.last_draw = 16;
        st.players.riichi[0] = false;
        st.players.is_hand_concealed[0] = true;
        clear_mask(st.legal_action_mask);
        clear_mask(st.players.legal_action_mask[0]);
        st.legal_action_mask[kActionTsumo] = 1U;
        st.players.legal_action_mask[0][kActionTsumo] = 1U;
        return st;
    };

    auto verify_exact_terminal_ranks = [&](const SearchSlotBank& bk, int K, const char* tag) {
        for (int l = 0; l < K; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const State& s = bk.states[lu];
            if (bk.active.ptr[lu] != 0U || bk.latched.ptr[lu] == 0U ||
                bk.latched_term.ptr[lu] == 0U || !s.terminated) {
                std::fprintf(
                    stderr,
                    "FAIL[20-%s]: lane=%d did not terminate cleanly (act=%u lat=%u term=%u)\n",
                    tag,
                    l,
                    static_cast<unsigned>(bk.active.ptr[lu]),
                    static_cast<unsigned>(bk.latched.ptr[lu]),
                    static_cast<unsigned>(bk.latched_term.ptr[lu])
                );
                return false;
            }
            const int hero = bk.root_seat.ptr[lu] & 3;
            u8 iw[4];
            i32 sc_pts[4];
            for (int p = 0; p < kPlayers; ++p) {
                iw[p] = static_cast<u8>(s.round.init_wind[p] & 3);
                sc_pts[p] = s.round.score[p] * 100;
            }
            const int exp_rk = agari_compute_rank(
                sc_pts[0],
                sc_pts[1],
                sc_pts[2],
                sc_pts[3],
                agari_pack_init_wind(iw),
                hero
            );
            if (!approx(bk.leaf_util.ptr[lu], kDefaultPayoffPl120[exp_rk], 1.0e-7F)) {
                std::fprintf(
                    stderr,
                    "FAIL[20-%s]: lane=%d terminal util=%.6f expected %.6f (rk=%d)\n",
                    tag,
                    l,
                    bk.leaf_util.ptr[lu],
                    kDefaultPayoffPl120[exp_rk],
                    exp_rk
                );
                return false;
            }
            for (int r = 0; r < 4; ++r) {
                const float want = (r == exp_rk) ? 1.0F : 0.0F;
                if (!approx(
                        bk.leaf_rank4.ptr[lu * 4U + static_cast<std::size_t>(r)],
                        want,
                        1e-7F
                    )) {
                    std::fprintf(
                        stderr,
                        "FAIL[20-%s]: lane=%d terminal rank4[%d] not exact 1-hot\n",
                        tag,
                        l,
                        r
                    );
                    return false;
                }
            }
        }
        return true;
    };

    auto pick_fast_finish = [](const i32* aids, int lc) -> int {
        for (int c = 0; c < lc && c < 32; ++c) {
            if (aids[c] == kActionTsumo || aids[c] == kActionRon) {
                return c;
            }
        }
        for (int c = 0; c < lc && c < 32; ++c) {
            if (aids[c] == kActionPass) {
                return c;
            }
        }
        for (int c = 0; c < lc && c < 32; ++c) {
            if (aids[c] == kActionTsumogiri) {
                return c;
            }
        }
        return 0;
    };

    constexpr int K = 8;

    // 20a: South-4 dealer renchan Tsumo (dealer not 1st, <30k) MUST continue playing South-4
    // honba 1 instead of latching, and play all the way to exact s.terminated == true.
    {
        const i32 sc_s4_ren[4] = {200, 290, 260, 250};
        const State root = make_midround_tsumo_root(7, 0, sc_s4_ren, 0, 0, 0x20A001ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            K,
            0x20A100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = K;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_tsumo;
        in.world_valid_g_k = sw.world_valid.data();
        in.wave_seed = 0x20A200ULL;

        const int act0 = sp.load_stage2_wave(0, in, K);
        const int act1 = sp.load_stage2_wave(1, in, K);
        const auto& bk0 = sp.slot_bank(0);
        const auto& bk1 = sp.slot_bank(1);
        if (act0 != K || act1 != K) {
            std::fprintf(stderr, "FAIL[20a]: South-4 renchan latched early (act=%d)\n", act0);
            return false;
        }
        for (int l = 0; l < K; ++l) {
            const State& s = bk0.states[static_cast<std::size_t>(l)];
            if (bk0.active.ptr[l] != 1U || bk0.latched.ptr[l] != 0U || s.terminated ||
                s.round.round != 7 || s.round.honba != 1 || s.round.dealer != 0 ||
                vr2_detail::compute_live_wall(s) != 69) {
                std::fprintf(
                    stderr,
                    "FAIL[20a]: lane=%d bad post-renchan state (rnd=%d hb=%d dlr=%d lw=%d)\n",
                    l,
                    static_cast<int>(s.round.round),
                    s.round.honba,
                    static_cast<int>(s.round.dealer),
                    vr2_detail::compute_live_wall(s)
                );
                return false;
            }
        }

        // Roll both Slot 0 (step_wave) and Slot 1 (step_wave_and_pack_pub) to exact termination.
        const int buckets[2] = {4, 8};
        int n0 = act0;
        int n1 = act1;
        std::vector<i32> a0(K, 0);
        std::vector<i32> a1;
        int waves = 0;
        while (n0 > 0 && waves < 1500) {
            for (int l = 0; l < K; ++l) {
                if (bk0.active.ptr[l] != 0U) {
                    a0[static_cast<std::size_t>(l)] = pick_fast_finish(
                        bk0.cand_action_id_bk.ptr + static_cast<std::size_t>(l) * 32U,
                        bk0.legal_counts.ptr[l]
                    );
                } else {
                    a0[static_cast<std::size_t>(l)] = 0;
                }
            }
            const int nc = bk1.n_compacted;
            a1.assign(static_cast<std::size_t>(std::max(bk1.active_pub_bucket, nc)), 0);
            const FlatPartBuffer& fb1 = *bk1.cur_pub_buf;
            const auto* lc1 = reinterpret_cast<const i32*>(
                fb1.flat_u32.ptr + fb1.layout.meta_i32.start +
                static_cast<std::size_t>(fb1.layout.b_maj)
            );
            for (int i = 0; i < nc; ++i) {
                const int orig = bk1.compact_mode ? bk1.active_orig_idx.ptr[i] : i;
                if (bk1.active.ptr[orig] != 0U) {
                    a1[static_cast<std::size_t>(i)] = pick_fast_finish(
                        bk1.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U,
                        lc1[static_cast<std::size_t>(i)]
                    );
                }
            }
            n0 = sp.step_wave(0, a0.data(), true);
            n1 = sp.step_wave_and_pack_pub(
                       1,
                       a1.data(),
                       static_cast<int>(a1.size()),
                       true,
                       buckets,
                       2
            )
                     .n_active;
            if (n0 != n1) {
                std::fprintf(stderr, "FAIL[20a]: wave=%d step_wave vs fused mismatch\n", waves);
                return false;
            }
            ++waves;
        }
        if (n0 != 0 || !verify_exact_terminal_ranks(bk0, K, "20a-s0") ||
            !verify_exact_terminal_ranks(bk1, K, "20a-s1")) {
            return false;
        }
        for (int l = 0; l < K; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            if (std::memcmp(&bk0.leaf_util.ptr[lu], &bk1.leaf_util.ptr[lu], sizeof(float)) != 0 ||
                std::memcmp(
                    bk0.leaf_rank4.ptr + lu * 4U,
                    bk1.leaf_rank4.ptr + lu * 4U,
                    4U * sizeof(float)
                ) != 0) {
                std::fprintf(stderr, "FAIL[20a]: Slot 0 vs Slot 1 mismatch lane=%d\n", l);
                return false;
            }
        }
    }

    // 20b: South-4 legal kActionKyuushu MUST continue South-4 with honba+1 (NOT latch).
    {
        const i32 sc_ky[4] = {240, 260, 250, 250};
        State root = make_midround_tsumo_root(7, 0, sc_ky, 2, 1, 0x20B001ULL);
        trigger_special_abortive_draw(root);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            4,
            0x20B100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_ky[1] = {kActionKyuushu};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = 4;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_ky;
        in.world_valid_g_k = sw.world_valid.data();
        in.wave_seed = 0x20B200ULL;

        const int act = sp.load_stage2_wave(0, in, 4);
        const auto& bk = sp.slot_bank(0);
        if (act != 4) {
            std::fprintf(stderr, "FAIL[20b]: South-4 Kyuushu latched early (act=%d)\n", act);
            return false;
        }
        for (int l = 0; l < 4; ++l) {
            const State& s = bk.states[static_cast<std::size_t>(l)];
            if (bk.active.ptr[l] != 1U || bk.latched.ptr[l] != 0U || s.terminated ||
                s.round.round != 7 || s.round.honba != 3 || s.round.kyotaku != 1 ||
                vr2_detail::compute_live_wall(s) != 69) {
                std::fprintf(stderr, "FAIL[20b]: South-4 Kyuushu state mismatch lane=%d\n", l);
                return false;
            }
        }
    }

    // 20c: South-4 non-dealer Tsumo with all scores < 30,000 enters West-1 (round==8) and plays
    // out to exact hanchan termination (s.terminated == true, exact 1-hot ranks).
    {
        const i32 sc_west[4] = {220, 260, 260, 260};
        const State root = make_midround_tsumo_root(7, 1, sc_west, 0, 0, 0x20C001ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            K,
            0x20C100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = K;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_tsumo;
        in.world_valid_g_k = sw.world_valid.data();
        in.wave_seed = 0x20C200ULL;

        int n_act = sp.load_stage2_wave(0, in, K);
        const auto& bk = sp.slot_bank(0);
        if (n_act != K) {
            std::fprintf(stderr, "FAIL[20c]: South-4 -> West-1 latched early (act=%d)\n", n_act);
            return false;
        }
        for (int l = 0; l < K; ++l) {
            const State& s = bk.states[static_cast<std::size_t>(l)];
            if (bk.active.ptr[l] != 1U || bk.latched.ptr[l] != 0U || s.terminated ||
                s.round.round != 8 || s.round.dealer != 2 || s.round.honba != 0 ||
                vr2_detail::compute_live_wall(s) != 69) {
                std::fprintf(
                    stderr,
                    "FAIL[20c]: lane=%d did not enter West-1 cleanly (rnd=%d dlr=%d hb=%d lw=%d)\n",
                    l,
                    static_cast<int>(s.round.round),
                    static_cast<int>(s.round.dealer),
                    s.round.honba,
                    vr2_detail::compute_live_wall(s)
                );
                return false;
            }
        }
        std::vector<i32> acts(K, 0);
        int waves = 0;
        while (n_act > 0 && waves < 1500) {
            for (int l = 0; l < K; ++l) {
                acts[static_cast<std::size_t>(l)] = (bk.active.ptr[l] != 0U)
                    ? pick_fast_finish(
                          bk.cand_action_id_bk.ptr + static_cast<std::size_t>(l) * 32U,
                          bk.legal_counts.ptr[l]
                      )
                    : 0;
            }
            n_act = sp.step_wave(0, acts.data(), true);
            ++waves;
        }
        if (n_act != 0 || !verify_exact_terminal_ranks(bk, K, "20c-west")) {
            return false;
        }
    }

    // 20d: Control — South-3 (round == 6 < round_limit == 7) dealer renchan & Kyuushu MUST still
    // latch immediately at kyoku end without dealing a next wall.
    {
        const i32 sc_s3[4] = {200, 290, 260, 250};
        const State r_ren = make_midround_tsumo_root(6, 0, sc_s3, 0, 0, 0x20D001ULL);
        const auto sw_ren = sample_conserved_worlds_b1_b2(
            tables,
            r_ren,
            nullptr,
            nullptr,
            4,
            0x20D100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in_ren{};
        in_ren.root_states = &r_ren;
        in_ren.G = 1;
        in_ren.m = 1;
        in_ren.K = 4;
        in_ren.worlds_g_k_4x37 = sw_ren.worlds_4x37.data();
        in_ren.cand_actions_g_m = cand_tsumo;
        in_ren.world_valid_g_k = sw_ren.world_valid.data();
        in_ren.wave_seed = 0x20D200ULL;
        const int act_ren = sp.load_stage2_wave(0, in_ren, 4);
        const auto& bk0 = sp.slot_bank(0);
        if (act_ren != 0) {
            std::fprintf(stderr, "FAIL[20d]: South-3 renchan did not latch (act=%d)\n", act_ren);
            return false;
        }
        for (int l = 0; l < 4; ++l) {
            const State& s = bk0.states[static_cast<std::size_t>(l)];
            if (bk0.latched.ptr[l] != 1U || bk0.latched_term.ptr[l] != 0U || s.terminated ||
                s.round.round != 6 || s.round.honba != 1) {
                std::fprintf(stderr, "FAIL[20d]: South-3 renchan latch metadata mismatch\n");
                return false;
            }
        }

        State r_ky = make_midround_tsumo_root(6, 0, sc_s3, 1, 2, 0x20D301ULL);
        trigger_special_abortive_draw(r_ky);
        const auto sw_ky = sample_conserved_worlds_b1_b2(
            tables,
            r_ky,
            nullptr,
            nullptr,
            4,
            0x20D400ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_ky[1] = {kActionKyuushu};
        Stage2WaveInput in_ky{};
        in_ky.root_states = &r_ky;
        in_ky.G = 1;
        in_ky.m = 1;
        in_ky.K = 4;
        in_ky.worlds_g_k_4x37 = sw_ky.worlds_4x37.data();
        in_ky.cand_actions_g_m = cand_ky;
        in_ky.world_valid_g_k = sw_ky.world_valid.data();
        in_ky.wave_seed = 0x20D500ULL;
        const int act_ky = sp.load_stage2_wave(0, in_ky, 4);
        if (act_ky != 0) {
            std::fprintf(stderr, "FAIL[20d]: South-3 Kyuushu did not latch (act=%d)\n", act_ky);
            return false;
        }
        for (int l = 0; l < 4; ++l) {
            const State& s = bk0.states[static_cast<std::size_t>(l)];
            if (bk0.latched.ptr[l] != 1U || bk0.latched_term.ptr[l] != 0U || s.terminated ||
                s.round.round != 6 || s.round.honba != 2 || s.round.kyotaku != 2) {
                std::fprintf(stderr, "FAIL[20d]: South-3 Kyuushu latch metadata mismatch\n");
                return false;
            }
        }
    }

    // 20e: South-4 immediate termination (non-dealer win pushing top >= 30,000) latches at ply 0
    // with exact 1-hot terminal rank payoff.
    {
        const i32 sc_end[4] = {290, 260, 230, 220};
        const State root = make_midround_tsumo_root(7, 1, sc_end, 0, 0, 0x20E001ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            4,
            0x20E100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = 4;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_tsumo;
        in.world_valid_g_k = sw.world_valid.data();
        in.wave_seed = 0x20E200ULL;
        const int act = sp.load_stage2_wave(0, in, 4);
        if (act != 0 || !verify_exact_terminal_ranks(sp.slot_bank(0), 4, "20e-s4end")) {
            return false;
        }
    }

    std::printf(
        "[TEST 20] Exact South-4 renchan, South-4 Kyuushu, West-1 sudden-death play-out to "
        "s.terminated (exact 1-hot ranks) + South-3 kyoku-latch control OK\n"
    );
    return true;
}

bool test_compact_mode_guards_and_analytical_rb_ura(const std::string& tables_dir) {
    H3Grp2Mlp vgrp{};
    {
        std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
        for (std::size_t i = 0U; i < flat.size(); ++i) {
            const u64 h = splitmix64(0x483347525032ULL + static_cast<u64>(i));
            const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
            flat[i] = u * 0.65F;
        }
        vgrp.set_flat_weights(flat.data(), flat.size());
    }

    // Part A: Fail-closed std::logic_error guards on all 5 uncompacted paths once compact_mode==true.
    {
        MahCuTpuPool pool(tables_dir, 8, 1, 4, 20262101ULL, 0, 16, true);
        pool.reset_cohort(0, false, true);
        std::vector<i32> step_acts(8, 0);
        for (int s = 0; s < 16; ++s) {
            const auto& bf = pool.buffers(0);
            for (int g = 0; g < 8; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
                i32 pick = (lc > 0) ? aids[(s * 3 + g) % lc] : 0;
                for (int c = 0; c < lc && c < 32; ++c) {
                    if (is_fused_riichi_action(aids[c])) {
                        pick = aids[c];
                        break;
                    }
                }
                step_acts[static_cast<std::size_t>(g)] = pick;
            }
            pool.step_and_encode(0, step_acts.data(), false, true, true);
        }

        BeliefSearchPool sp(tables_dir, 128, 4);
        sp.set_vgrp(vgrp);
        constexpr int G = 2;
        constexpr int m = 2;
        constexpr int K = 16;
        constexpr int N = G * m * K;  // 64
        std::vector<State> roots(G);
        std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
        std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
        std::vector<i32> cand_acts(static_cast<std::size_t>(G * m), 0);
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < G; ++g) {
            roots[static_cast<std::size_t>(g)] = pool.state(0, g);
            const auto sw = sample_conserved_worlds_b1_b2(
                sp.tables(),
                roots[static_cast<std::size_t>(g)],
                nullptr,
                nullptr,
                K,
                21000ULL + static_cast<u64>(g),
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
        in.wave_seed = 0x21A000ULL;

        int n_act = sp.load_stage2_wave(0, in, N, true);
        const int buckets[3] = {16, 32, 64};
        std::vector<i32> f_acts;
        int guard_waves = 0;
        while (n_act > 0 && !sp.slot_bank(0).compact_mode && guard_waves < 512) {
            const auto& bk = sp.slot_bank(0);
            f_acts.assign(
                static_cast<std::size_t>(std::max(bk.active_pub_bucket, bk.n_compacted)),
                0
            );
            const StepAndPackResult r = sp.step_wave_and_pack_pub(
                0,
                f_acts.data(),
                static_cast<int>(f_acts.size()),
                true,
                buckets,
                3,
                kDefaultPayoffPl120,
                true
            );
            n_act = r.n_active;
            ++guard_waves;
        }
        const auto& bk = sp.slot_bank(0);
        if (!bk.compact_mode || bk.active_pub_bucket >= N) {
            std::fprintf(
                stderr,
                "FAIL[21a]: did not trigger compact_mode bucket drop (compact=%d b=%d)\n",
                bk.compact_mode ? 1 : 0,
                bk.active_pub_bucket
            );
            return false;
        }
        // Zero-copy active bucket pack MUST still succeed in compact_mode.
        const FlatPartBuffer& cur_ok = sp.pack_slot_flat_pub_u32(0, bk.active_pub_bucket);
        if (&cur_ok != bk.cur_pub_buf) {
            std::fprintf(
                stderr,
                "FAIL[21a]: active-bucket zero-copy pack failed in compact_mode\n"
            );
            return false;
        }

        const i32 lane0[1] = {0};
        std::vector<i32> dummy_acts(N, 0);
        auto expect_logic_err = [](auto&& fn, const char* name) -> bool {
            try {
                fn();
            } catch (const std::logic_error&) {
                return true;
            } catch (...) {
                std::fprintf(stderr, "FAIL[21a]: %s threw wrong exception type\n", name);
                return false;
            }
            std::fprintf(stderr, "FAIL[21a]: %s did NOT throw std::logic_error\n", name);
            return false;
        };
        if (!expect_logic_err(
                [&]() {
                    (void)sp.step_wave(0, dummy_acts.data(), true);
                },
                "step_wave"
            ) ||
            !expect_logic_err(
                [&]() {
                    (void)sp.pack_slot_flat_pub_u32(0, N);
                },
                "pack_slot_flat_pub_u32(fallback)"
            ) ||
            !expect_logic_err(
                [&]() {
                    (void)sp.pack_slot_flat_pub_indexed_u32(0, lane0, 1, bk.active_pub_bucket);
                },
                "pack_slot_flat_pub_indexed_u32"
            ) ||
            !expect_logic_err(
                [&]() {
                    (void)sp.pack_slot_flat_boot_u32(0, bk.active_pub_bucket);
                },
                "pack_slot_flat_boot_u32"
            ) ||
            !expect_logic_err(
                [&]() {
                    (void)sp.pack_slot_flat_boot_indexed_u32(0, lane0, 1, bk.active_pub_bucket);
                },
                "pack_slot_flat_boot_indexed_u32"
            )) {
            return false;
        }

        // Reloading the slot clears compact_mode and restores all 5 methods.
        (void)sp.load_stage2_wave(0, in, N, false);
        if (sp.slot_bank(0).compact_mode) {
            std::fprintf(stderr, "FAIL[21a]: reload did not clear compact_mode\n");
            return false;
        }
        (void)sp.pack_slot_flat_pub_u32(0, 32);
        (void)sp.pack_slot_flat_pub_indexed_u32(0, lane0, 1, 32);
        (void)sp.pack_slot_flat_boot_u32(0, 32);
        (void)sp.pack_slot_flat_boot_indexed_u32(0, lane0, 1, 32);
        (void)sp.step_wave(0, dummy_acts.data(), true);
    }

    // Part B: Exact Analytical RB-Ura vs exhaustive brute-force enumeration over EVERY unseen tile
    // in s.round.deck on Riichi Tsumo, Riichi Ron (direct & pending-Ron Pass), tobi-crossing,
    // kiriage mangan, and multi-kan (n_ind == 2) fallback.
    auto verify_rb_ura_case = [&](BeliefSearchPool& sp_case,
                                  const State& root,
                                  const u8 world_4x37[148],
                                  int act,
                                  const char* tag) -> bool {
        const Tables& tb = sp_case.tables();
        const RuleConfig rules = sp_case.rules();
        const int hero = root.current_player & 3;
        const int winner = hero;
        const bool is_tsumo = (act == kActionTsumo);
        EngineConfig ecfg_ref{};
        ecfg_ref.rules = rules;
        ecfg_ref.fused_riichi = ecfg_ref.crn_round_wall_key = ecfg_ref.per_seat_draw_queues = true;
        ecfg_ref.auto_round_end = true;

        // Build brute-force expectation over EVERY unseen deck slot using canonical MahCu steps.
        const u64 ref_wave_seed = 0x21B00001ULL;
        const u64 ref_salt = 0ULL;
        const u64 ref_wseed = splitmix64(ref_wave_seed ^ splitmix64(ref_salt ^ 0x574F524C44ULL));
        const u64 ref_cseed = splitmix64(ref_wave_seed ^ splitmix64(ref_salt ^ 0xC0271E5EEDULL));
        State s_inj = root;
        if (!inject_world_into_state_cpu(tb, rules, s_inj, hero, world_4x37, ref_wseed, true)) {
            std::fprintf(stderr, "FAIL[21b-%s]: inject_world_into_state_cpu failed\n", tag);
            return false;
        }
        int tot_kan = 0;
        for (int p = 0; p < kPlayers; ++p) {
            tot_kan += static_cast<int>(s_inj.players.n_kan[p]);
        }
        double bf_u_sum = 0.0;
        double bf_r4_sum[4] = {};
        double raw_min_u = 1.0e30;
        double raw_max_u = -1.0e30;
        int n_unseen = 0;
        const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(root.round.round_limit),
            kTargetScore * 100
        );
        for (int ix = 0; ix <= kFirstDrawIndex; ++ix) {
            const bool drn =
                ix >= kDeadWallTiles && static_cast<u8>(s_inj.round.deck[ix]) == kDrawnDeckSentinel;
            if (drn ||
                !deck_slot_is_unseen(
                    ix,
                    kFirstDrawIndex,
                    static_cast<int>(s_inj.round.n_kan_doras),
                    tot_kan,
                    rules.enable_kan_dora
                )) {
                continue;
            }
            const i8 u_tile = s_inj.round.deck[ix];
            State s_bf = s_inj;
            s_bf.round.ura_dora_indicators[0] = u_tile;
            s_bf.round.deck[kFirstDoraIndicatorIndex - 1] = u_tile;
            i8 ind[kMaxDoraIndicators];
            i8 ura[kMaxDoraIndicators];
            i8 drows[2][kTileTypes] = {};
            dora_indicators_for_state(s_bf, ind, ura);
            dora_rows(rules, ind, ura, drows);
            i8 dora[kTileTypes];
            select_dora(drows, s_bf.players.riichi[winner], dora);
            i8 h37[kTileTypesWithRed];
            std::memcpy(h37, s_bf.players.hand_with_red[winner], kTileTypesWithRed);
            const int win_t = is_tsumo ? static_cast<int>(s_bf.round.last_draw)
                                       : static_cast<int>(s_bf.round.target);
            if (is_tsumo && win_t >= 0 && win_t < kTileTypesWithRed && h37[win_t] > 0) {
                --h37[win_t];
            }
            const YakuValue yv =
                belief_detail::eval_seat_yaku(tb, rules, s_bf, winner, h37, win_t, !is_tsumo, dora);
            s_bf.players.has_yaku[winner][kWinCurrentTile] = yv.has_yaku;
            s_bf.players.fan[winner][kWinCurrentTile] = yv.fan;
            s_bf.players.fu[winner][kWinCurrentTile] = yv.fu;
            u32 deal = 1U;
            step_with_seed(tb, s_bf, act, ref_cseed, deal, ecfg_ref);
            const GrpEvalResult ev = vgrp.eval_state(s_bf, kDefaultPayoffPl120, lane_cr);
            bf_u_sum += static_cast<double>(ev.util[hero]);
            for (int r = 0; r < 4; ++r) {
                bf_r4_sum[r] += static_cast<double>(ev.probs[hero][r]);
            }
            raw_min_u = std::min(raw_min_u, static_cast<double>(ev.util[hero]));
            raw_max_u = std::max(raw_max_u, static_cast<double>(ev.util[hero]));
            ++n_unseen;
        }
        if (n_unseen <= 0 || (raw_max_u - raw_min_u) < 1.0e-3) {
            std::fprintf(
                stderr,
                "FAIL[21b-%s]: degenerate test case n_unseen=%d raw_spread=%.6f\n",
                tag,
                n_unseen,
                raw_max_u - raw_min_u
            );
            return false;
        }
        const float bf_u = static_cast<float>(bf_u_sum / static_cast<double>(n_unseen));
        float bf_r4[4];
        for (int r = 0; r < 4; ++r) {
            bf_r4[r] = static_cast<float>(bf_r4_sum[r] / static_cast<double>(n_unseen));
        }

        // Verify BeliefSearchPool matches brute-force to <= 1e-5 across 16 distinct wave seeds
        // (covering different sampled ura-dora hits including tobi & non-tobi draws!).
        const u8 v1[1] = {1U};
        const i32 cand_a[1] = {act};
        float min_rb_u = 1.0e30F;
        float max_rb_u = -1.0e30F;
        for (int sidx = 0; sidx < 16; ++sidx) {
            Stage2WaveInput in{};
            in.root_states = &root;
            in.G = 1;
            in.m = 1;
            in.K = 1;
            in.worlds_g_k_4x37 = world_4x37;
            in.cand_actions_g_m = cand_a;
            in.world_valid_g_k = v1;
            in.wave_seed = 0x21B10000ULL + static_cast<u64>(sidx) * 0x9E3779B9ULL;
            const int n_act = sp_case.load_stage2_wave(0, in, 1);
            const auto& bk = sp_case.slot_bank(0);
            if (n_act != 0 || bk.latched.ptr[0] != 1U) {
                std::fprintf(stderr, "FAIL[21b-%s]: did not latch on seed %d\n", tag, sidx);
                return false;
            }
            const float got_u = bk.leaf_util.ptr[0];
            min_rb_u = std::min(min_rb_u, got_u);
            max_rb_u = std::max(max_rb_u, got_u);
            if (std::fabs(got_u - bf_u) > 1.0e-5F) {
                std::fprintf(
                    stderr,
                    "FAIL[21b-%s]: seed=%d util mismatch got=%.7f bf=%.7f diff=%.3e\n",
                    tag,
                    sidx,
                    got_u,
                    bf_u,
                    std::fabs(got_u - bf_u)
                );
                return false;
            }
            for (int r = 0; r < 4; ++r) {
                const float got_r = bk.leaf_rank4.ptr[r];
                if (std::fabs(got_r - bf_r4[r]) > 1.0e-5F) {
                    std::fprintf(
                        stderr,
                        "FAIL[21b-%s]: seed=%d rank4[%d] mismatch got=%.7f bf=%.7f\n",
                        tag,
                        sidx,
                        r,
                        got_r,
                        bf_r4[r]
                    );
                    return false;
                }
            }
        }
        if ((max_rb_u - min_rb_u) > 1.0e-6F) {
            std::fprintf(
                stderr,
                "FAIL[21b-%s]: RB-Ura varied across sampled ura seeds (spread=%.3e)\n",
                tag,
                max_rb_u - min_rb_u
            );
            return false;
        }
        return true;
    };

    BeliefSearchPool sp(tables_dir, 32, 4);
    sp.set_vgrp(vgrp);
    const Tables& tables = sp.tables();
    const RuleConfig rules = sp.rules();

    // Helper: build a conserved Riichi Tsumo state whose hand has tile counts 1, 2, 3, and 4
    // (2m3m4m 7p7p7p 4s5s6s 5s5s5s_red 8p8p -> ura indicator hits cover d in {0, 1, 2, 3, 4}!).
    auto make_riichi_tsumo_root = [&](int round_num,
                                      int dealer,
                                      const i32 sc100[4],
                                      int honba,
                                      int kyotaku,
                                      bool ippatsu,
                                      bool dbl_riichi,
                                      u64 seed) -> State {
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = rules;
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(tables, rules, seed, 1U, wslot);
        State st{};
        reset_with_dealer(tables, st, 0, wslot.round, ecfg_lin);
        st.current_player = 0;
        st.round.dealer = static_cast<i8>(dealer);
        for (int p = 0; p < kPlayers; ++p) {
            st.round.seat_wind[p] = static_cast<i8>((p - dealer + kPlayers) % kPlayers);
            st.round.score[p] = sc100[p];
        }
        st.round.round = static_cast<i8>(round_num);
        st.round.round_limit = 7;
        st.round.honba = honba;
        st.round.kyotaku = static_cast<i8>(kyotaku);
        const int disc4[4] = {0, 8, 9, 17};
        for (int p = 0; p < kPlayers; ++p) {
            st.players.river[p][0] = river_pack_discard(disc4[p], false, false);
            st.players.discard_counts[p] = 1;
        }
        st.round.next_deck_ix = kFirstDrawIndex - 5;
        st.round.dora_indicators[0] = 27;  // East
        st.round.deck[kFirstDoraIndicatorIndex] = 27;
        i8 h37[kTileTypesWithRed] = {};
        const int tiles14[14] = {1, 2, 3, 15, 15, 15, 21, 22, 22, 22, 36, 23, 16, 16};
        for (int t : tiles14) {
            ++h37[t];
        }
        set_player_hand(st.players, 0, h37);
        st.round.last_draw = 16;
        st.players.riichi[0] = true;
        st.players.ippatsu[0] = ippatsu;
        st.players.double_riichi[0] = dbl_riichi;
        st.players.is_hand_concealed[0] = true;
        clear_mask(st.legal_action_mask);
        clear_mask(st.players.legal_action_mask[0]);
        st.legal_action_mask[kActionTsumo] = 1U;
        st.players.legal_action_mask[0][kActionTsumo] = 1U;
        return st;
    };

    // Helper: build a conserved Riichi Ron state (Hero = seat 1, Seat 0 discards 8p = face 16).
    auto make_riichi_ron_root = [&](int round_num,
                                    int dealer,
                                    const i32 sc100[4],
                                    int honba,
                                    int kyotaku,
                                    bool ippatsu,
                                    u64 seed) -> State {
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = rules;
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(tables, rules, seed, 1U, wslot);
        State st{};
        reset_with_dealer(tables, st, 0, wslot.round, ecfg_lin);
        st.current_player = 1;
        st.round.dealer = static_cast<i8>(dealer);
        for (int p = 0; p < kPlayers; ++p) {
            st.round.seat_wind[p] = static_cast<i8>((p - dealer + kPlayers) % kPlayers);
            st.round.score[p] = sc100[p];
        }
        st.round.round = static_cast<i8>(round_num);
        st.round.round_limit = 7;
        st.round.honba = honba;
        st.round.kyotaku = static_cast<i8>(kyotaku);
        // 5 discards total (Seat 0 has 2nd discard = 8p target), 5 live draws (next_deck_ix=78).
        st.players.river[0][0] = river_pack_discard(0, false, false);
        st.players.river[0][1] = river_pack_discard(16, false, false);
        st.players.discard_counts[0] = 2;
        st.players.river[1][0] = river_pack_discard(8, false, false);
        st.players.discard_counts[1] = 1;
        st.players.river[2][0] = river_pack_discard(9, false, false);
        st.players.discard_counts[2] = 1;
        st.players.river[3][0] = river_pack_discard(17, false, false);
        st.players.discard_counts[3] = 1;
        st.round.next_deck_ix = kFirstDrawIndex - 5;
        st.round.last_player = 0;
        st.round.target = 16;
        st.round.dora_indicators[0] = 27;
        st.round.deck[kFirstDoraIndicatorIndex] = 27;
        // 13-tile concealed hand waiting on 8p (16): 234m 777p 456s 555s_red + 8p (d in 0..4!).
        i8 h37[kTileTypesWithRed] = {};
        const int tiles13[13] = {1, 2, 3, 15, 15, 15, 21, 22, 22, 22, 36, 23, 16};
        for (int t : tiles13) {
            ++h37[t];
        }
        set_player_hand(st.players, 1, h37);
        st.players.riichi[1] = true;
        st.players.ippatsu[1] = ippatsu;
        st.players.is_hand_concealed[1] = true;
        clear_mask(st.legal_action_mask);
        clear_mask(st.players.legal_action_mask[1]);
        st.legal_action_mask[kActionRon] = 1U;
        st.legal_action_mask[kActionPass] = 1U;
        st.players.legal_action_mask[1][kActionRon] = 1U;
        st.players.legal_action_mask[1][kActionPass] = 1U;
        return st;
    };

    // Case 1: Riichi Tsumo (non-dealer, East-2, red 5s, honba=2, kyotaku=1, non-tobi).
    {
        const i32 sc[4] = {240, 260, 250, 240};
        const State root = make_riichi_tsumo_root(1, 1, sc, 2, 1, false, false, 0x21B01ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            1,
            0x21B02ULL,
            1.35F,
            0,
            rules
        );
        if (!verify_rb_ura_case(sp, root, sw.worlds_4x37.data(), kActionTsumo, "tsumo-nontobi")) {
            return false;
        }
    }

    // Case 2: Riichi Tsumo (dealer renchan, South-2, ippatsu + double-riichi, tobi-crossing!).
    // Base is Riichi+DoubleRiichi+Ippatsu+Tsumo+Tanyao+Red5 = 6 han (Haneman 6000-all); d>=2 hits
    // Baiman (8000-all) which busts seat 3 at 6500 pts (< 0 tobi) while d=0,1 stays >= 0!
    {
        const i32 sc[4] = {320, 315, 300, 65};
        const State root = make_riichi_tsumo_root(5, 0, sc, 0, 0, true, true, 0x21B03ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            1,
            0x21B04ULL,
            1.35F,
            0,
            rules
        );
        if (!verify_rb_ura_case(sp, root, sw.worlds_4x37.data(), kActionTsumo, "tsumo-tobi")) {
            return false;
        }
    }

    // Case 3: Riichi Ron (non-dealer, East-3, honba=1, kyotaku=2, tobi-crossing loser at 9,000!).
    // Base is Riichi+Tanyao+Red5 = 3 han 40 fu (7,700 + 300 = 8,000 -> no tobi), d=1,2 = Mangan
    // (8,300 -> no tobi), d=3,4 = Haneman (12,300 -> tobi!).
    {
        const i32 sc[4] = {90, 260, 320, 310};
        const State root = make_riichi_ron_root(2, 0, sc, 1, 2, false, 0x21B05ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            1,
            0x21B06ULL,
            1.35F,
            0,
            rules
        );
        if (!verify_rb_ura_case(sp, root, sw.worlds_4x37.data(), kActionRon, "ron-tobi")) {
            return false;
        }
    }

    // Case 4: Riichi Ron with Kiriage Mangan enabled (dealer renchan, South-3 round==6, 30 fu).
    // Concealed Pinfu Tanyao Riichi Ron on 7p (15): 234m 567m 56p 567s 88p -> 3 han 30 fu at d=0
    // (5,800 dealer), 4 han 30 fu Kiriage Mangan (12,000 dealer vs 11,600 without kiriage) at d=1!
    {
        RuleConfig r_kir = RuleConfig::tenhou_houou();
        r_kir.enable_kiriage_mangan = true;
        BeliefSearchPool sp_kir(tables_dir, 16, 4, r_kir);
        sp_kir.set_vgrp(vgrp);
        const i32 sc[4] = {240, 240, 260, 260};
        State root = make_riichi_ron_root(6, 1, sc, 0, 0, false, 0x21B07ULL);
        root.players.river[0][1] = river_pack_discard(15, false, false);
        root.round.target = 15;
        i8 h37_kir[kTileTypesWithRed] = {};
        const int kir13[13] = {1, 2, 3, 4, 5, 6, 13, 14, 22, 23, 24, 16, 16};
        for (int t : kir13) {
            ++h37_kir[t];
        }
        set_player_hand(root.players, 1, h37_kir);
        const auto sw = sample_conserved_worlds_b1_b2(
            sp_kir.tables(),
            root,
            nullptr,
            nullptr,
            1,
            0x21B08ULL,
            1.35F,
            0,
            r_kir
        );
        if (!verify_rb_ura_case(sp_kir, root, sw.worlds_4x37.data(), kActionRon, "ron-kiriage")) {
            return false;
        }
    }

    // Case 5: 2-ply Pending-Ron settled by kActionPass (Hero Riichi calls Ron on ply 0, Opp2 also
    // has legal Ron so ply 0 stays active, then Opp2 calls kActionPass on ply 1 -> settle_ron
    // latches single Riichi winner Hero and matches brute-force enumeration to <= 1e-5!).
    {
        const i32 sc[4] = {240, 250, 260, 250};
        const State root = make_riichi_ron_root(1, 0, sc, 1, 1, true, 0x21B09ULL);
        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(root, rules, nullptr, nullptr, meta);
        u8 w_dbl[4][37] = {};
        int rem[37];
        std::memcpy(rem, meta.unseen_37, sizeof(rem));
        // Seat 2 (rel=1 from Hero=1): 567m 234p 789s Haku x3 + 8p (waits on 8p with Yakuhai Haku).
        const int opp2_13[13] = {4, 5, 6, 10, 11, 12, 24, 25, 26, 31, 31, 31, 16};
        for (int t : opp2_13) {
            ++w_dbl[0][t];
            --rem[t];
        }
        int need[3] = {meta.zone_sz[1], meta.zone_sz[2], meta.zone_sz[3]};
        for (int z = 1; z <= 3; ++z) {
            for (int t = 0; t < kTileTypesWithRed && need[z - 1] > 0; ++t) {
                while (rem[t] > 0 && need[z - 1] > 0) {
                    ++w_dbl[z][t];
                    --rem[t];
                    --need[z - 1];
                }
            }
        }
        u8 w_flat[148];
        std::memcpy(w_flat, w_dbl, 148U);

        // Brute-force 2-ply (kActionRon -> kActionPass) over every unseen deck tile.
        const u64 wseed_ref = splitmix64(0x21B50001ULL ^ splitmix64(0x574F524C44ULL));
        const u64 cseed_ref = splitmix64(0x21B50001ULL ^ splitmix64(0xC0271E5EEDULL));
        State s_inj = root;
        if (!inject_world_into_state_cpu(tables, rules, s_inj, 1, w_flat, wseed_ref, true)) {
            std::fprintf(stderr, "FAIL[21b-pend]: inject_world_into_state_cpu failed\n");
            return false;
        }
        EngineConfig ecfg_ref{};
        ecfg_ref.rules = rules;
        ecfg_ref.fused_riichi = ecfg_ref.crn_round_wall_key = ecfg_ref.per_seat_draw_queues = true;
        ecfg_ref.auto_round_end = true;
        const AgariCertRuleParams lane_cr =
            agari_cert_rules_from_rule_config(rules, 7, kTargetScore * 100);
        double bf_u_sum = 0.0;
        double bf_r4_sum[4] = {};
        int n_unseen = 0;
        for (int ix = 0; ix <= kFirstDrawIndex; ++ix) {
            const bool drn =
                ix >= kDeadWallTiles && static_cast<u8>(s_inj.round.deck[ix]) == kDrawnDeckSentinel;
            if (drn || !deck_slot_is_unseen(ix, kFirstDrawIndex, 0, 0, rules.enable_kan_dora)) {
                continue;
            }
            const i8 u_tile = s_inj.round.deck[ix];
            State s_bf = s_inj;
            s_bf.round.ura_dora_indicators[0] = u_tile;
            s_bf.round.deck[kFirstDoraIndicatorIndex - 1] = u_tile;
            i8 ind[kMaxDoraIndicators];
            i8 ura[kMaxDoraIndicators];
            i8 drows[2][kTileTypes] = {};
            dora_indicators_for_state(s_bf, ind, ura);
            dora_rows(rules, ind, ura, drows);
            i8 dora[kTileTypes];
            select_dora(drows, true, dora);
            const YakuValue yv = belief_detail::eval_seat_yaku(
                tables,
                rules,
                s_bf,
                1,
                s_bf.players.hand_with_red[1],
                16,
                true,
                dora
            );
            s_bf.players.has_yaku[1][kWinCurrentTile] = yv.has_yaku;
            s_bf.players.fan[1][kWinCurrentTile] = yv.fan;
            s_bf.players.fu[1][kWinCurrentTile] = yv.fu;
            u32 deal = 1U;
            step_with_seed(tables, s_bf, kActionRon, cseed_ref, deal, ecfg_ref);
            step_with_seed(tables, s_bf, kActionPass, cseed_ref, deal, ecfg_ref);
            const GrpEvalResult ev = vgrp.eval_state(s_bf, kDefaultPayoffPl120, lane_cr);
            bf_u_sum += static_cast<double>(ev.util[1]);
            for (int r = 0; r < 4; ++r) {
                bf_r4_sum[r] += static_cast<double>(ev.probs[1][r]);
            }
            ++n_unseen;
        }
        const float bf_u = static_cast<float>(bf_u_sum / static_cast<double>(n_unseen));

        const u8 v1[1] = {1U};
        const i32 cand_ron[1] = {kActionRon};
        const i32 pass_act[1] = {kActionPass};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = 1;
        in.worlds_g_k_4x37 = w_flat;
        in.cand_actions_g_m = cand_ron;
        in.world_valid_g_k = v1;
        in.wave_seed = 0x21B50001ULL;
        const int n0 = sp.load_stage2_wave(0, in, 1);
        const auto& bk = sp.slot_bank(0);
        if (n0 != 1 || bk.states[0].current_player != 2 || !bk.states[0].pending_winners[1]) {
            std::fprintf(stderr, "FAIL[21b-pend]: ply-0 Ron did not open double-ron pass window\n");
            return false;
        }
        const int n1 = sp.step_wave(0, pass_act, false);
        if (n1 != 0 || bk.latched.ptr[0] != 1U || std::fabs(bk.leaf_util.ptr[0] - bf_u) > 1.0e-5F) {
            std::fprintf(
                stderr,
                "FAIL[21b-pend]: pending-Ron Pass RB-Ura mismatch got=%.7f bf=%.7f\n",
                bk.leaf_util.ptr[0],
                bf_u
            );
            return false;
        }
        for (int r = 0; r < 4; ++r) {
            const float bf_r = static_cast<float>(bf_r4_sum[r] / static_cast<double>(n_unseen));
            if (std::fabs(bk.leaf_rank4.ptr[r] - bf_r) > 1.0e-5F) {
                std::fprintf(stderr, "FAIL[21b-pend]: pending-Ron Pass rank4[%d] mismatch\n", r);
                return false;
            }
        }
    }

    // Case 6: Multi-kan fallback (n_kan_doras == 1 => 2 ura indicators) cleanly falls back to
    // exact sampled vgrp.eval_state without crashing or mis-scoring.
    {
        const i32 sc[4] = {250, 250, 250, 250};
        State root = make_riichi_tsumo_root(1, 0, sc, 0, 0, false, false, 0x21B0AULL);
        root.round.n_kan_doras = 1;
        root.round.dora_indicators[1] = 28;  // South
        root.round.deck[kFirstDoraIndicatorIndex - 2] = 28;
        root.players.n_kan[3] = 1;
        root.players.melds[3][0] = meld_make(29 + kTileTypesWithRed, 29, 0);
        root.players.meld_counts[3] = 1;
        root.round.last_deck_ix = kDeadWallTiles + 1;
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            1,
            0x21B0BULL,
            1.35F,
            0,
            rules
        );
        const u8 v1[1] = {1U};
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = 1;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_tsumo;
        in.world_valid_g_k = v1;
        in.wave_seed = 0x21B60001ULL;
        const int n_act = sp.load_stage2_wave(0, in, 1);
        const auto& bk = sp.slot_bank(0);
        const AgariCertRuleParams lane_cr =
            agari_cert_rules_from_rule_config(rules, 7, kTargetScore * 100);
        const GrpEvalResult ref = vgrp.eval_state(bk.states[0], kDefaultPayoffPl120, lane_cr);
        if (n_act != 0 || bk.latched.ptr[0] != 1U ||
            std::fabs(bk.leaf_util.ptr[0] - ref.util[0]) > 1.0e-6F) {
            std::fprintf(stderr, "FAIL[21b-multikan]: multi-kan fallback mismatch\n");
            return false;
        }
    }

    std::printf(
        "[TEST 21] compact_mode fail-closed logic_error guards (5/5) + exact Analytical RB-Ura "
        "(Riichi Tsumo, tobi-crossing, Riichi Ron, Kiriage, pending-Ron Pass, multi-kan fallback "
        "<= 1e-5 vs brute-force) OK\n"
    );
    return true;
}

bool test_safebayes_riichi_capture_and_batch_encode(const std::string& tables_dir) {
    static_assert(std::is_trivially_copyable_v<RiichiSnapSlot>);
    static_assert(sizeof(RiichiSnapSlot) == sizeof(State) + 4U);

    // Part 22a: scrub_riichi_snap_state zero-leak invariants (tedashi & tsumogiri).
    {
        BeliefSearchPool sp_init(tables_dir, 16, 2);
        const Tables& tb = sp_init.tables();
        const RuleConfig rules = sp_init.rules();
        EngineConfig ecfg{};
        ecfg.rules = rules;
        ecfg.fused_riichi = true;
        State dirty{};
        u32 deal = 0U;
        reset_with_seed(tb, dirty, 0x22A001ULL, deal, ecfg);
        dirty.round.last_draw = 17;  // 9p sentinel
        dirty.players.river[1][0] = river_pack_discard(0, false, false);
        dirty.players.discard_counts[1] = 1;
        for (int p = 0; p < kPlayers; ++p) {
            dirty.players.can_win[p][p] = true;
            dirty.players.has_yaku[p][0] = true;
            dirty.players.has_yaku[p][1] = true;
            dirty.players.fan[p][0] = 3;
            dirty.players.fan[p][1] = 4;
            dirty.players.fu[p][0] = 30;
            dirty.players.fu[p][1] = 40;
            dirty.players.furiten_by_discard[p] = true;
            dirty.players.furiten_by_pass[p] = true;
            dirty.players.legal_action_mask[p][0] = 1U;
            dirty.players.hand_ids[p][0] = 7;
        }
        dirty.legal_action_mask[0] = 1U;
        dirty.round.ura_dora_indicators[0] = 27;

        auto verify_scrubbed =
            [&](const State& sc, int exp_actor, i8 exp_last_draw, const char* tg) -> bool {
            if (sc.current_player != static_cast<i8>(exp_actor) ||
                sc.round.last_draw != exp_last_draw) {
                std::fprintf(
                    stderr,
                    "FAIL[22a-%s]: actor/last_draw mismatch (%d vs %d, %d vs %d)\n",
                    tg,
                    static_cast<int>(sc.current_player),
                    exp_actor,
                    static_cast<int>(sc.round.last_draw),
                    static_cast<int>(exp_last_draw)
                );
                return false;
            }
            for (int i = 0; i < kPhysicalTiles; ++i) {
                if (sc.round.deck[i] != 0) {
                    std::fprintf(stderr, "FAIL[22a-%s]: deck leak at %d\n", tg, i);
                    return false;
                }
            }
            for (int i = 0; i < kMaxDoraIndicators; ++i) {
                if (sc.round.ura_dora_indicators[i] != -1) {
                    std::fprintf(stderr, "FAIL[22a-%s]: ura leak at %d\n", tg, i);
                    return false;
                }
            }
            for (int a = 0; a < kMaxActions; ++a) {
                if (sc.legal_action_mask[a] != 0U) {
                    std::fprintf(stderr, "FAIL[22a-%s]: env legal mask leak\n", tg);
                    return false;
                }
            }
            for (int p = 0; p < kPlayers; ++p) {
                for (int f = 0; f < kTileTypes; ++f) {
                    if (sc.players.hand[p][f] != 0 || sc.players.can_win[p][f]) {
                        std::fprintf(stderr, "FAIL[22a-%s]: hand/can_win leak p=%d\n", tg, p);
                        return false;
                    }
                }
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    if (sc.players.hand_with_red[p][t] != 0) {
                        std::fprintf(stderr, "FAIL[22a-%s]: hand_with_red leak p=%d\n", tg, p);
                        return false;
                    }
                }
                for (int i = 0; i < kMaxHandTiles; ++i) {
                    if (sc.players.hand_ids[p][i] != -1) {
                        std::fprintf(stderr, "FAIL[22a-%s]: hand_ids leak p=%d\n", tg, p);
                        return false;
                    }
                }
                for (int a = 0; a < kMaxActions; ++a) {
                    if (sc.players.legal_action_mask[p][a] != 0U) {
                        std::fprintf(stderr, "FAIL[22a-%s]: player mask leak p=%d\n", tg, p);
                        return false;
                    }
                }
                if (sc.players.has_yaku[p][0] || sc.players.has_yaku[p][1] ||
                    sc.players.fan[p][0] != 0 || sc.players.fan[p][1] != 0 ||
                    sc.players.fu[p][0] != 0 || sc.players.fu[p][1] != 0 ||
                    sc.players.furiten_by_discard[p] || sc.players.furiten_by_pass[p]) {
                    std::fprintf(stderr, "FAIL[22a-%s]: yaku/furiten leak p=%d\n", tg, p);
                    return false;
                }
            }
            // Public fields preserved.
            if (sc.players.discard_counts[1] != 1 ||
                sc.players.river[1][0] != dirty.players.river[1][0] ||
                sc.round.dora_indicators[0] != dirty.round.dora_indicators[0]) {
                std::fprintf(stderr, "FAIL[22a-%s]: public river/dora corrupted\n", tg);
                return false;
            }
            return true;
        };

        State s_ted = dirty;
        scrub_riichi_snap_state(s_ted, 2, 4, false);
        if (!verify_scrubbed(s_ted, 2, static_cast<i8>(-1), "tedashi")) {
            return false;
        }
        State s_tg = dirty;
        scrub_riichi_snap_state(s_tg, 3, 35, true);
        if (!verify_scrubbed(s_tg, 3, static_cast<i8>(35), "tsumogiri")) {
            return false;
        }
    }

    // Part 22b: Live ExtEvalPool deterministic transitions (black tedashi, red-5 tedashi,
    // tsumogiri, legacy 2-step kActionRiichi, post-Riichi ankan invalidation, kyoku clear,
    // and get_hero_riichi_snaps) + live gameplay capture into K=64 SWAR worlds.
    {
        hydra3::tpu_ext::ExtEvalPool
            ext(tables_dir, 8, 1, 2, "v72", false, false, kWireVersionV72, kWireVersionV72);
        ext.reset_ext_eval(0x22B001ULL, 32, false, true, false, "v72");
        const std::vector<int> b8 = {8};
        ext.prepare_cohort_initial(0, b8, b8);

        auto setup_pre_riichi_lane =
            [&](int lane, const int tiles14[14], int last_draw_t, int& out_opp_seat) {
                auto& coh = ext.cohort_mut(0);
                const int hero_seat = coh.lane_seat[static_cast<std::size_t>(lane)];
                const int opp = (hero_seat + 3) & 3;
                out_opp_seat = opp;
                State& st = coh.states[static_cast<std::size_t>(lane)];
                st.current_player = static_cast<i8>(opp);
                st.round.target = -1;
                st.round.last_draw = static_cast<i8>(last_draw_t);
                st.round.score[opp] = 250;
                st.round.next_deck_ix = kFirstDrawIndex - 12;
                st.players.riichi[opp] = false;
                st.players.riichi_declared[opp] = false;
                st.players.is_hand_concealed[opp] = true;
                st.players.meld_counts[opp] = 0;
                st.players.n_kan[opp] = 0;
                i8 h37[kTileTypesWithRed] = {};
                for (int i = 0; i < 14; ++i) {
                    ++h37[tiles14[i]];
                }
                set_player_hand(st.players, opp, h37);
                clear_mask(st.legal_action_mask);
                for (int p = 0; p < kPlayers; ++p) {
                    clear_mask(st.players.legal_action_mask[p]);
                }
                for (int f = 0; f < kTileTypesWithRed; ++f) {
                    st.legal_action_mask[f] = (h37[f] > 0) ? 1U : 0U;
                }
                st.legal_action_mask[last_draw_t] = (h37[last_draw_t] >= 2) ? 1U : 0U;
                st.legal_action_mask[kActionTsumogiri] = 1U;
                st.legal_action_mask[kActionRiichi] = 1U;
                std::memcpy(st.players.legal_action_mask[opp], st.legal_action_mask, kMaxActions);
                coh.clear_riichi_snaps_lane(static_cast<std::size_t>(lane));
            };

        auto find_cand_idx = [](const i32* cands, int nl, int want_act) -> int {
            for (int i = 0; i < nl && i < 32; ++i) {
                if (cands[i] == want_act) {
                    return i;
                }
            }
            return -1;
        };

        // Lane 0: black tedashi Riichi (discard 9m = 8, last_draw = 1m = 0)
        // Lane 1: red-5 tedashi Riichi (discard red 5m = 34, last_draw = 1m = 0)
        // Lane 2: tsumogiri Riichi (last_draw = red 5p = 35, act = kActionRiichiTsumogiri = 124)
        // Lane 3: tsumogiri Riichi -> post-Riichi ankan of East (27) invalidates snap (1 -> 0)
        // Lane 4: legacy 2-step kActionRiichi (72) -> discard 9m (8)
        // Hand base (13 tiles tenpai): 123m 456p 789s 27,27,27 (EEE) + 31 (Haku) -> waits on Haku!
        const int h_l0[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 8};
        const int h_l1[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 34};
        const int h_l2[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 35};
        int opp0 = 0, opp1 = 0, opp2 = 0, opp3 = 0, opp4 = 0;
        setup_pre_riichi_lane(0, h_l0, 0, opp0);
        setup_pre_riichi_lane(1, h_l1, 0, opp1);
        setup_pre_riichi_lane(2, h_l2, 35, opp2);
        setup_pre_riichi_lane(3, h_l2, 35, opp3);
        setup_pre_riichi_lane(4, h_l0, 0, opp4);
        ext.prepare_cohort_initial(0, b8, b8);

        const auto& coh = ext.cohort(0);
        std::vector<i32> h_acts(static_cast<std::size_t>(std::max(1, coh.n_hero)), 0);
        std::vector<i32> o_acts(static_cast<std::size_t>(std::max(1, coh.n_opp)), 0);
        for (int os = 0; os < coh.n_opp; ++os) {
            const int g = coh.opp_nn_lanes[static_cast<std::size_t>(os)];
            const i32* cands = coh.opp_v72_cand_actions.data() + static_cast<std::size_t>(os) * 32U;
            const int nl = coh.opp_v72_legal_counts.ptr[os];
            int want = -1;
            if (g == 0) {
                want = kActionRiichiDiscardFirst + 8;
            } else if (g == 1) {
                want = kActionRiichiDiscardFirst + 34;
            } else if (g == 2 || g == 3) {
                want = kActionRiichiTsumogiri;
            }
            if (want >= 0) {
                const int ci = find_cand_idx(cands, nl, want);
                if (ci < 0) {
                    std::fprintf(stderr, "FAIL[22b]: lane %d missing fused riichi %d\n", g, want);
                    return false;
                }
                o_acts[static_cast<std::size_t>(os)] = ci;
            }
        }
        // Step lanes 0..3 via public step_and_prepare_indexed; lane 4 will be tested via 2-step.
        ext.step_and_prepare_indexed(
            0,
            hydra3::tpu_ext::ExtOppKind::kV72,
            h_acts.data(),
            coh.n_hero,
            o_acts.data(),
            coh.n_opp,
            b8,
            b8
        );

        auto check_snap =
            [&](int lane, int opp, u8 exp_v, u8 exp_d, u8 exp_tg, i8 exp_ld, const char* tag)
            -> bool {
            const auto& c = ext.cohort(0);
            const auto lu = static_cast<std::size_t>(lane);
            const RiichiSnapSlot& sl = c.riichi_snaps[lu][static_cast<std::size_t>(opp)];
            const u8 bit = static_cast<u8>(1U << static_cast<unsigned int>(opp));
            const bool bit_set = (c.riichi_snap_mask[lu] & bit) != 0U;
            if (sl.valid != exp_v || (exp_v != 0U) != bit_set) {
                std::fprintf(
                    stderr,
                    "FAIL[22b-%s]: valid=%u mask=0x%02x opp=%d\n",
                    tag,
                    static_cast<unsigned>(sl.valid),
                    static_cast<unsigned>(c.riichi_snap_mask[lu]),
                    opp
                );
                return false;
            }
            if (exp_v != 0U) {
                if (sl.d_tile37 != exp_d || sl.is_tsumogiri != exp_tg ||
                    sl.state.round.last_draw != exp_ld || sl.state.players.hand[opp][0] != 0 ||
                    sl.state.round.deck[0] != 0 || sl.state.round.ura_dora_indicators[0] != -1) {
                    std::fprintf(
                        stderr,
                        "FAIL[22b-%s]: d=%u(exp %u) tg=%u(exp %u) ld=%d(exp %d)\n",
                        tag,
                        static_cast<unsigned>(sl.d_tile37),
                        static_cast<unsigned>(exp_d),
                        static_cast<unsigned>(sl.is_tsumogiri),
                        static_cast<unsigned>(exp_tg),
                        static_cast<int>(sl.state.round.last_draw),
                        static_cast<int>(exp_ld)
                    );
                    return false;
                }
            }
            return true;
        };

        if (!check_snap(0, opp0, 1U, 8U, 0U, -1, "black-tedashi") ||
            !check_snap(1, opp1, 1U, 34U, 0U, -1, "red5-tedashi") ||
            !check_snap(2, opp2, 1U, 35U, 1U, 35, "tsumogiri-red5") ||
            !check_snap(3, opp3, 1U, 35U, 1U, 35, "pre-ankan")) {
            return false;
        }

        // Verify get_hero_riichi_snaps on hero lanes (guaranteed non-empty since kamicha discarded)
        // plus out_of_range bounds check.
        if (coh.n_hero <= 0) {
            std::fprintf(stderr, "FAIL[22b]: expected n_hero > 0 after kamicha Riichi\n");
            return false;
        }
        {
            std::vector<i32> h_slots(static_cast<std::size_t>(coh.n_hero));
            for (int i = 0; i < coh.n_hero; ++i) {
                h_slots[static_cast<std::size_t>(i)] = i;
            }
            constexpr std::size_t kSB = sizeof(RiichiSnapSlot);
            std::vector<u8> sb(static_cast<std::size_t>(coh.n_hero) * 4U * kSB, 0xAAU);
            std::vector<u8> sm(static_cast<std::size_t>(coh.n_hero), 0xAAU);
            ext.get_hero_riichi_snaps(0, h_slots.data(), coh.n_hero, sb.data(), sm.data());
            bool saw_nonzero_mask = false;
            for (int i = 0; i < coh.n_hero; ++i) {
                const int lane = coh.hero_nn_lanes[static_cast<std::size_t>(i)];
                if (sm[static_cast<std::size_t>(i)] != 0U) {
                    saw_nonzero_mask = true;
                }
                if (sm[static_cast<std::size_t>(i)] !=
                        coh.riichi_snap_mask[static_cast<std::size_t>(lane)] ||
                    std::memcmp(
                        sb.data() + static_cast<std::size_t>(i) * 4U * kSB,
                        coh.riichi_snaps[static_cast<std::size_t>(lane)].data(),
                        4U * kSB
                    ) != 0) {
                    std::fprintf(stderr, "FAIL[22b]: get_hero_riichi_snaps mismatch\n");
                    return false;
                }
            }
            if (!saw_nonzero_mask) {
                std::fprintf(stderr, "FAIL[22b]: get_hero_riichi_snaps saw all-zero snap_mask\n");
                return false;
            }
            bool threw = false;
            try {
                const i32 bad[1] = {coh.n_hero};
                ext.get_hero_riichi_snaps(0, bad, 1, sb.data(), sm.data());
            } catch (const std::out_of_range&) {
                threw = true;
            }
            if (!threw) {
                std::fprintf(stderr, "FAIL[22b]: get_hero_riichi_snaps did not bounds-check\n");
                return false;
            }
        }

        // Now trigger post-Riichi Ankan on Lane 3 (opp3 draws 4th East = 27 and self-kans 27),
        // AND trigger kyoku boundary Tsumo on Lane 2 (opp2 draws Haku = 31 and calls kActionTsumo).
        {
            auto& cm = ext.cohort_mut(0);
            // Lane 3: opp3 in Riichi with 4x East (27) -> legal self-kan action (37 + 27 = 64).
            State& st3 = cm.states[3];
            st3.current_player = static_cast<i8>(opp3);
            st3.round.target = -1;
            st3.players.riichi[opp3] = true;
            i8 h3[kTileTypesWithRed] = {};
            const int h3_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 27, 31};
            for (int t : h3_t) {
                ++h3[t];
            }
            set_player_hand(st3.players, opp3, h3);
            st3.round.last_draw = 27;
            clear_mask(st3.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st3.players.legal_action_mask[p]);
            }
            st3.legal_action_mask[kActionTsumogiri] = 1U;
            st3.legal_action_mask[kTileTypesWithRed + 27] = 1U;
            std::memcpy(st3.players.legal_action_mask[opp3], st3.legal_action_mask, kMaxActions);

            // Lane 2: opp2 in Riichi draws winning Haku (31) -> kActionTsumo ends kyoku!
            State& st2 = cm.states[2];
            st2.current_player = static_cast<i8>(opp2);
            st2.round.target = -1;
            st2.players.riichi[opp2] = true;
            i8 h2[kTileTypesWithRed] = {};
            const int h2_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 31};
            for (int t : h2_t) {
                ++h2[t];
            }
            set_player_hand(st2.players, opp2, h2);
            st2.round.last_draw = 31;
            st2.players.can_win[opp2][31] = true;
            st2.players.has_yaku[opp2][kWinCurrentTile] = true;
            st2.players.fan[opp2][kWinCurrentTile] = 2;
            st2.players.fu[opp2][kWinCurrentTile] = 30;
            clear_mask(st2.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st2.players.legal_action_mask[p]);
            }
            st2.legal_action_mask[kActionTsumo] = 1U;
            st2.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st2.players.legal_action_mask[opp2], st2.legal_action_mask, kMaxActions);
        }
        ext.prepare_cohort_initial(0, b8, b8);
        h_acts.assign(static_cast<std::size_t>(std::max(1, coh.n_hero)), 0);
        o_acts.assign(static_cast<std::size_t>(std::max(1, coh.n_opp)), 0);
        for (int os = 0; os < coh.n_opp; ++os) {
            const int g = coh.opp_nn_lanes[static_cast<std::size_t>(os)];
            const i32* cands = coh.opp_v72_cand_actions.data() + static_cast<std::size_t>(os) * 32U;
            const int nl = coh.opp_v72_legal_counts.ptr[os];
            if (g == 3) {
                const int ci = find_cand_idx(cands, nl, kTileTypesWithRed + 27);
                if (ci < 0) {
                    std::fprintf(stderr, "FAIL[22b]: lane 3 missing post-riichi ankan\n");
                    return false;
                }
                o_acts[static_cast<std::size_t>(os)] = ci;
            } else if (g == 2) {
                const int ci = find_cand_idx(cands, nl, kActionTsumo);
                if (ci < 0) {
                    std::fprintf(stderr, "FAIL[22b]: lane 2 missing kActionTsumo\n");
                    return false;
                }
                o_acts[static_cast<std::size_t>(os)] = ci;
            }
        }
        ext.step_and_prepare_indexed(
            0,
            hydra3::tpu_ext::ExtOppKind::kV72,
            h_acts.data(),
            coh.n_hero,
            o_acts.data(),
            coh.n_opp,
            b8,
            b8
        );
        if (!check_snap(3, opp3, 0U, 0U, 0U, 0, "post-riichi-ankan-inval")) {
            return false;
        }
        if (coh.riichi_snap_mask[2] != 0U || coh.riichi_pending_mask[2] != 0U ||
            coh.riichi_snaps[2][static_cast<std::size_t>(opp2)].valid != 0U) {
            std::fprintf(stderr, "FAIL[22b]: kyoku boundary did not clear lane 2 snaps\n");
            return false;
        }

        // Legacy 2-step kActionRiichi (72) -> discard 9m (8) on Lane 4 via direct lane_action.
        setup_pre_riichi_lane(4, h_l0, 0, opp4);
        {
            auto& cm = ext.cohort_mut(0);
            for (int g = 0; g < 8; ++g) {
                cm.lane_alive[static_cast<std::size_t>(g)] = (g == 4) ? 1U : 0U;
            }
            cm.n_hero = 0;
            cm.n_opp = 0;
            cm.hero_nn_lanes.clear();
            cm.lane_action[4] = kActionRiichi;
        }
        ext.step_and_prepare_indexed(
            0,
            hydra3::tpu_ext::ExtOppKind::kV72,
            nullptr,
            0,
            nullptr,
            0,
            b8,
            b8
        );
        if ((coh.riichi_pending_mask[4] & static_cast<u8>(1U << static_cast<unsigned>(opp4))) ==
                0U ||
            coh.riichi_snaps[4][static_cast<std::size_t>(opp4)].valid != 0U) {
            std::fprintf(stderr, "FAIL[22b]: legacy 2-step kActionRiichi did not arm pending\n");
            return false;
        }
        {
            auto& cm = ext.cohort_mut(0);
            for (int g = 0; g < 8; ++g) {
                cm.lane_alive[static_cast<std::size_t>(g)] = (g == 4) ? 1U : 0U;
            }
            cm.n_hero = 0;
            cm.n_opp = 0;
            cm.hero_nn_lanes.clear();
            cm.lane_action[4] = 8;
        }
        ext.step_and_prepare_indexed(
            0,
            hydra3::tpu_ext::ExtOppKind::kV72,
            nullptr,
            0,
            nullptr,
            0,
            b8,
            b8
        );
        if (!check_snap(4, opp4, 1U, 8U, 0U, -1, "legacy-2step-riichi") ||
            coh.riichi_pending_mask[4] != 0U) {
            return false;
        }
    }

    // Part 22c: Live natural ExtEvalPool Riichi capture -> K=64 SWAR worlds ->
    // encode_safebayes_riichi_batch (wire v6 & wire v7) + Hand A vs Hand B synthetic test.
    {
        BeliefSearchPool sp_tb(tables_dir, 16, 2);
        hydra3::tpu_ext::ExtEvalPool
            ext_live(tables_dir, 32, 1, 4, "v72", false, false, kWireVersionV72, kWireVersionV72);
        ext_live.reset_ext_eval(0x22C001ULL, 128, false, true, false, "v72");
        const std::vector<int> b32 = {32};
        ext_live.prepare_cohort_initial(0, b32, b32);

        std::vector<State> cap_roots;
        std::vector<u8> cap_snaps;
        constexpr std::size_t kSB = sizeof(RiichiSnapSlot);
        bool saw_live_kyoku_clear = false;
        std::array<u8, 32> prev_mask{};

        for (int step = 0; step < 400 && (cap_roots.size() < 4U || !saw_live_kyoku_clear); ++step) {
            const auto& coh = ext_live.cohort(0);
            for (int g = 0; g < 32; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                if (prev_mask[gu] != 0U && coh.riichi_snap_mask[gu] == 0U) {
                    saw_live_kyoku_clear = true;
                }
                prev_mask[gu] = coh.riichi_snap_mask[gu];
            }
            if (cap_roots.size() < 4U && coh.n_hero > 0) {
                std::vector<i32> h_slots(static_cast<std::size_t>(coh.n_hero));
                for (int i = 0; i < coh.n_hero; ++i) {
                    h_slots[static_cast<std::size_t>(i)] = i;
                }
                std::vector<u8> sb(static_cast<std::size_t>(coh.n_hero) * 4U * kSB, 0U);
                std::vector<u8> sm(static_cast<std::size_t>(coh.n_hero), 0U);
                ext_live.get_hero_riichi_snaps(0, h_slots.data(), coh.n_hero, sb.data(), sm.data());
                for (int i = 0; i < coh.n_hero && cap_roots.size() < 4U; ++i) {
                    const int lane = coh.hero_nn_lanes[static_cast<std::size_t>(i)];
                    const State& st = coh.states[static_cast<std::size_t>(lane)];
                    const int hero = static_cast<int>(st.current_player) & 3;
                    const u8 opp_bits = static_cast<u8>(
                        sm[static_cast<std::size_t>(i)] &
                        ~static_cast<u8>(1U << static_cast<unsigned>(hero))
                    );
                    if (opp_bits != 0U && !st.terminated) {
                        cap_roots.push_back(st);
                        const u8* src = sb.data() + static_cast<std::size_t>(i) * 4U * kSB;
                        cap_snaps.insert(cap_snaps.end(), src, src + 4U * kSB);
                    }
                }
            }
            std::vector<i32> h_acts(static_cast<std::size_t>(std::max(1, coh.n_hero)), 0);
            std::vector<i32> o_acts(static_cast<std::size_t>(std::max(1, coh.n_opp)), 0);
            auto pick_riichi_seeking = [&](const State& st_p, const i32* cands, int nl, int stp) {
                int best = (nl > 0) ? (stp % nl) : 0;
                int pass_c = -1;
                for (int c = 0; c < nl && c < 32; ++c) {
                    if (cands[c] == kActionTsumo || cands[c] == kActionRon ||
                        is_fused_riichi_action(cands[c])) {
                        return c;
                    }
                    if (cands[c] == kActionPass) {
                        pass_c = c;
                    }
                }
                if (pass_c >= 0) {
                    return pass_c;
                }
                const int p = static_cast<int>(st_p.current_player) & 3;
                int best_sh = 99;
                for (int c = 0; c < nl && c < 32; ++c) {
                    const int a = cands[c];
                    const int dt = (a == kActionTsumogiri) ? static_cast<int>(st_p.round.last_draw)
                                                           : (is_discard_action(a) ? a : -1);
                    if (dt < 0 || dt >= kTileTypesWithRed) {
                        continue;
                    }
                    i32 h34[kTileTypes];
                    for (int t = 0; t < kTileTypes; ++t) {
                        h34[t] = static_cast<i32>(st_p.players.hand[p][t]);
                    }
                    const int f = to_tile_type(dt);
                    if (h34[f] <= 0) {
                        continue;
                    }
                    --h34[f];
                    const int sh = shanten_normal(sp_tb.tables(), h34);
                    if (sh < best_sh) {
                        best_sh = sh;
                        best = c;
                    }
                }
                return best;
            };
            for (int hs = 0; hs < coh.n_hero; ++hs) {
                const int lane = coh.hero_nn_lanes[static_cast<std::size_t>(hs)];
                const i32* cands =
                    coh.hero_cand_actions.data() + static_cast<std::size_t>(hs) * 32U;
                const int nl = coh.hero_legal_counts.ptr[hs];
                h_acts[static_cast<std::size_t>(hs)] = pick_riichi_seeking(
                    coh.states[static_cast<std::size_t>(lane)],
                    cands,
                    nl,
                    step
                );
            }
            for (int os = 0; os < coh.n_opp; ++os) {
                const int lane = coh.opp_nn_lanes[static_cast<std::size_t>(os)];
                const i32* cands =
                    coh.opp_v72_cand_actions.data() + static_cast<std::size_t>(os) * 32U;
                const int nl = coh.opp_v72_legal_counts.ptr[os];
                o_acts[static_cast<std::size_t>(os)] = pick_riichi_seeking(
                    coh.states[static_cast<std::size_t>(lane)],
                    cands,
                    nl,
                    step
                );
            }
            ext_live.step_and_prepare_indexed(
                0,
                hydra3::tpu_ext::ExtOppKind::kV72,
                h_acts.data(),
                coh.n_hero,
                o_acts.data(),
                coh.n_opp,
                b32,
                b32
            );
        }

        if (cap_roots.empty() || !saw_live_kyoku_clear) {
            std::fprintf(
                stderr,
                "FAIL[22c]: live capture incomplete (roots=%zu clear=%d)\n",
                cap_roots.size(),
                saw_live_kyoku_clear ? 1 : 0
            );
            return false;
        }

        BeliefSearchPool sp_v6(tables_dir, 64, 4, RuleConfig::tenhou_houou(), kWireVersionV72);
        BeliefSearchPool sp_v7(tables_dir, 64, 4, RuleConfig::tenhou_houou(), kWireVersionV73);
        const int G = static_cast<int>(cap_roots.size());
        constexpr int K = 64;
        SampleWorldsBatchOpts wopts{};
        wopts.seed = 0x22C064ULL;
        const auto swb = sample_conserved_worlds_b1_b2_batch(
            sp_v6,
            cap_roots.data(),
            G,
            nullptr,
            nullptr,
            K,
            wopts
        );

        auto verify_batch = [&](BeliefSearchPool& sp_cur, const char* tag) -> bool {
            const auto sb_res = encode_safebayes_riichi_batch(
                sp_cur,
                cap_roots.data(),
                G,
                cap_snaps.data(),
                swb.worlds_4x37.ptr,
                swb.world_valid.ptr,
                K,
                0x22C999ULL
            );
            if (sb_res.n_items <= 0) {
                std::fprintf(stderr, "FAIL[22c-%s]: n_items==0 on live Riichi roots\n", tag);
                return false;
            }
            const auto evu = static_cast<std::size_t>(sb_res.max_events);
            // Track first item index per (g, active_opp_ord) to verify bit-identical events_u32
            // across all K valid worlds of the same (g, opp).
            std::vector<int> pair_first_item;
            int prev_g = -1;
            int prev_k = -1;
            int cur_pair = -1;
            for (int idx = 0; idx < sb_res.n_items; ++idx) {
                const auto iu = static_cast<std::size_t>(idx);
                const int g = sb_res.item_g.ptr[iu];
                const int k = sb_res.item_k.ptr[iu];
                if (g != prev_g || k <= prev_k) {
                    ++cur_pair;
                    pair_first_item.push_back(idx);
                }
                prev_g = g;
                prev_k = k;

                const int ci = sb_res.target_c_idx.ptr[iu];
                const int lc = sb_res.legal_counts.ptr[iu];
                if (ci < 0 || ci >= lc) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-%s]: item=%d (g=%d k=%d) invalid target_c_idx=%d lc=%d\n",
                        tag,
                        idx,
                        g,
                        k,
                        ci,
                        lc
                    );
                    return false;
                }
                const int aid = static_cast<int>(static_cast<u8>(
                    sb_res.desc_bk.ptr[iu * 32U * 16U + static_cast<std::size_t>(ci) * 16U]
                ));
                if (!is_fused_riichi_action(aid)) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-%s]: item=%d target aid=%d not fused Riichi\n",
                        tag,
                        idx,
                        aid
                    );
                    return false;
                }
                const int ref_idx = pair_first_item[static_cast<std::size_t>(cur_pair)];
                const auto ru = static_cast<std::size_t>(ref_idx);
                if (sb_res.event_lens.ptr[iu] != sb_res.event_lens.ptr[ru] ||
                    std::memcmp(
                        sb_res.events_u32.ptr + iu * evu,
                        sb_res.events_u32.ptr + ru * evu,
                        evu * sizeof(u32)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-%s]: events_u32 mismatch within pair=%d item=%d vs %d\n",
                        tag,
                        cur_pair,
                        idx,
                        ref_idx
                    );
                    return false;
                }
            }
            if (sp_cur.wire_version() >= kWireVersionV73) {
                if (sb_res.tok_ext_u16.count !=
                        static_cast<std::size_t>(sb_res.n_items) *
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) ||
                    sb_res.cand_feat_u16.count !=
                        static_cast<std::size_t>(sb_res.n_items) *
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73)) {
                    std::fprintf(stderr, "FAIL[22c-%s]: v73 ext/cand_feat size mismatch\n", tag);
                    return false;
                }
            }
            return true;
        };

        if (!verify_batch(sp_v6, "v72") || !verify_batch(sp_v7, "v73")) {
            return false;
        }

        // Synthetic Hand A vs Hand B + live_wall == 4 + pre-t_R vs post-t_R furiten penalty +
        // red-5 duplicate rejection.
        {
            State pre_tR{};
            reset_state(pre_tR);
            pre_tR.current_player = 1;
            pre_tR.round.dealer = 0;
            pre_tR.round.round = 1;
            pre_tR.round.dora_indicators[0] = 27;  // East -> South dora
            // Exact live_wall == 4 (last legal Riichi turn!): next_deck_ix - last_deck_ix + 1 == 4.
            pre_tR.round.last_deck_ix = kDeadWallTiles;
            pre_tR.round.next_deck_ix = kDeadWallTiles + 3;
            // Pre-t_R river for Opp 1 contains 1m (0).
            pre_tR.players.river[1][0] = river_pack_discard(0, false, false);
            pre_tR.players.discard_counts[1] = 1;
            pre_tR.round.action_history[0][0] = 1;
            pre_tR.round.action_history[1][0] = 0;
            pre_tR.round.action_history[2][0] = 0;
            pre_tR.round.round_step = 1;

            // Current root (Hero = seat 0): Opp 1 declared tedashi Riichi discarding 5m (4),
            // and afterwards Hero discarded 5s (22).
            State cur = pre_tR;
            cur.current_player = 0;
            cur.round.next_deck_ix = kDeadWallTiles + 1;
            cur.players.riichi[1] = true;
            cur.players.river[1][1] = river_pack_discard(4, false, true);
            cur.players.discard_counts[1] = 2;
            cur.players.river[0][0] = river_pack_discard(22, false, false);
            cur.players.discard_counts[0] = 1;
            cur.round.action_history[0][1] = 1;
            cur.round.action_history[1][1] = kActionRiichi;
            cur.round.action_history[2][1] = -1;
            cur.round.action_history[0][2] = 1;
            cur.round.action_history[1][2] = 4;
            cur.round.action_history[2][2] = 0;
            cur.round.action_history[0][3] = 0;
            cur.round.action_history[1][3] = 22;
            cur.round.action_history[2][3] = 0;
            cur.round.round_step = 4;

            std::array<RiichiSnapSlot, 4> snaps4{};
            snaps4[1].state = pre_tR;
            scrub_riichi_snap_state(snaps4[1].state, 1, 4, false);
            snaps4[1].valid = 1U;
            snaps4[1].d_tile37 = 4U;  // tedashi 5m
            snaps4[1].is_tsumogiri = 0U;

            // K = 4 worlds for Opp 1 (zone 0):
            //   k=0 Hand A (natural Riichi: 123m 456p 78p 28z*3 99s -> waits 6p/9p, clean!)
            //   k=1 Hand B (complete Tsumo hand when +5m, waits ONLY on 5m == to_tile_type(d_tile37):
            //               123m 456p 789s 28z*3 5m -> post_tR_furiten_pen == 0.0F, zero self-furiten double-count!)
            //   k=2 Pre-t_R furiten ONLY (waits on 1m=0, in own_disc_mask_at_tR, NOT post_tR_genb): 23m 456p 789s 28z*3 99p (waits 1m/4m) -> post_tR_furiten_pen == 0.0F!
            //   k=3 Post-t_R furiten (waits on 5s=22, discarded AFTER t_R): 123m 456p 28z*3 99p 20,21s (34s waits 2s/5s) -> post_tR_furiten_pen == -2.5F!
            constexpr int KS = 4;
            std::vector<u8> w_syn(KS * 148U, 0U);
            const int ha[13] = {0, 1, 2, 12, 13, 14, 15, 16, 28, 28, 28, 26, 26};
            const int hb[13] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 28, 28, 28, 4};
            const int h2[13] = {1, 2, 12, 13, 14, 24, 25, 26, 28, 28, 28, 17, 17};
            const int h3[13] = {0, 1, 2, 12, 13, 14, 28, 28, 28, 17, 17, 20, 21};
            for (int i = 0; i < 13; ++i) {
                ++w_syn[0U * 148U + static_cast<std::size_t>(ha[i])];
                ++w_syn[1U * 148U + static_cast<std::size_t>(hb[i])];
                ++w_syn[2U * 148U + static_cast<std::size_t>(h2[i])];
                ++w_syn[3U * 148U + static_cast<std::size_t>(h3[i])];
            }
            const u8 wv_syn[KS] = {1U, 1U, 1U, 1U};
            const auto syn_res = encode_safebayes_riichi_batch(
                sp_v6,
                &cur,
                1,
                reinterpret_cast<const u8*>(snaps4.data()),
                w_syn.data(),
                wv_syn,
                KS,
                0x22C555ULL
            );
            if (syn_res.n_items != KS || syn_res.has_riichi_mask.ptr[0] != 1U) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: n_items=%d has_riichi_mask=%u\n",
                    syn_res.n_items,
                    static_cast<unsigned>(syn_res.has_riichi_mask.ptr[0])
                );
                return false;
            }
            auto has_action = [&](int item, int want_act) -> bool {
                const int lc = syn_res.legal_counts.ptr[item];
                const i8* db = syn_res.desc_bk.ptr + static_cast<std::size_t>(item) * 32U * 16U;
                for (int c = 0; c < lc; ++c) {
                    if (static_cast<int>(static_cast<u8>(db[c * 16])) == want_act) {
                        return true;
                    }
                }
                return false;
            };
            const int want_act = kActionRiichiDiscardFirst + 4;
            for (int k = 0; k < KS; ++k) {
                const int ci = syn_res.target_c_idx.ptr[k];
                const int lc = syn_res.legal_counts.ptr[k];
                if (ci < 0 || ci >= lc) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-syn]: k=%d (live_wall==4) target_c_idx=%d lc=%d\n",
                        k,
                        ci,
                        lc
                    );
                    return false;
                }
                const int got_a =
                    static_cast<int>(static_cast<u8>(syn_res.desc_bk.ptr
                                                         [static_cast<std::size_t>(k) * 32U * 16U +
                                                          static_cast<std::size_t>(ci) * 16U]));
                if (got_a != want_act) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-syn]: k=%d got_act=%d want=%d\n",
                        k,
                        got_a,
                        want_act
                    );
                    return false;
                }
            }
            // Hand A must NOT have kActionTsumo; Hand B MUST have kActionTsumo!
            if (has_action(0, kActionTsumo) || !has_action(1, kActionTsumo)) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: Hand A/B kActionTsumo mismatch (A=%d B=%d)\n",
                    has_action(0, kActionTsumo) ? 1 : 0,
                    has_action(1, kActionTsumo) ? 1 : 0
                );
                return false;
            }
            // Row 34 col 56 (can_win_action) == 0 for Hand A, 1.0 (0x3F80) for Hand B.
            const u16 win_a = syn_res.tok_pad128_u16.ptr[0U * 39U * 128U + 34U * 128U + 56U];
            const u16 win_b = syn_res.tok_pad128_u16.ptr[1U * 39U * 128U + 34U * 128U + 56U];
            if (win_a != 0x0000U || win_b != 0x3F80U) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: Hand A/B token win flag mismatch (A=0x%04x B=0x%04x)\n",
                    static_cast<unsigned>(win_a),
                    static_cast<unsigned>(win_b)
                );
                return false;
            }
            if (std::memcmp(
                    syn_res.events_u32.ptr,
                    syn_res.events_u32.ptr + static_cast<std::size_t>(syn_res.max_events),
                    static_cast<std::size_t>(syn_res.max_events) * sizeof(u32)
                ) != 0) {
                std::fprintf(stderr, "FAIL[22c-syn]: Hand A vs Hand B events_u32 differ\n");
                return false;
            }
            // Verify exact pre-t_R, declaration-tile, vs strictly post-t_R furiten penalty:
            //   k=0 Hand A (waits 6p/9p): clean -> 0.0F
            //   k=1 Hand B (waits ONLY on 5m == to_tile_type(d_tile37)): 0.0F (zero double-count!)
            //   k=2 Pre-t_R furiten ONLY (waits 1m in own_disc_mask_at_tR): 0.0F (zero double-count!)
            //   k=3 Post-t_R furiten (waits 5s discarded strictly after t_R): -2.5F
            if (!approx(syn_res.post_tR_furiten_pen.ptr[0], 0.0F) ||
                !approx(syn_res.post_tR_furiten_pen.ptr[1], 0.0F) ||
                !approx(syn_res.post_tR_furiten_pen.ptr[2], 0.0F) ||
                !approx(syn_res.post_tR_furiten_pen.ptr[3], belief_detail::kFuritenRiichiPenalty)) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: post_tR_furiten_pen mismatch [%.2f, %.2f, %.2f, %.2f]\n",
                    syn_res.post_tR_furiten_pen.ptr[0],
                    syn_res.post_tR_furiten_pen.ptr[1],
                    syn_res.post_tR_furiten_pen.ptr[2],
                    syn_res.post_tR_furiten_pen.ptr[3]
                );
                return false;
            }

            // Red-5 declaration tile (d_tile37 == 34, aka-5m) waiting ONLY on black 5m (face 4):
            // decl_bit == 1ULL << to_tile_type(34) excludes face 4 -> post_tR_furiten_pen == 0.0F.
            {
                auto snaps_r5 = snaps4;
                snaps_r5[1].d_tile37 = 34U;
                const u8 wv1[1] = {1U};
                const auto r5_res = encode_safebayes_riichi_batch(
                    sp_v6,
                    &cur,
                    1,
                    reinterpret_cast<const u8*>(snaps_r5.data()),
                    w_syn.data() + 1U * 148U,
                    wv1,
                    1,
                    0x22C655ULL
                );
                if (r5_res.n_items != 1 || r5_res.target_c_idx.ptr[0] < 0 ||
                    !approx(r5_res.post_tR_furiten_pen.ptr[0], 0.0F)) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-syn]: red-5 decl_bit exclusion failed (ci=%d pen=%.2f)\n",
                        r5_res.n_items > 0 ? r5_res.target_c_idx.ptr[0] : -99,
                        r5_res.post_tR_furiten_pen.ptr[0]
                    );
                    return false;
                }
            }

            // Tsumogiri pre-t_R furiten check: tok[row 34, col 53] (furiten_by_discard) == 1.0F
            // while post_tR_furiten_pen == 0.0F.
            {
                auto snaps_tg = snaps4;
                snaps_tg[1].state = pre_tR;
                scrub_riichi_snap_state(snaps_tg[1].state, 1, 4, true);
                snaps_tg[1].valid = 1U;
                snaps_tg[1].d_tile37 = 4U;
                snaps_tg[1].is_tsumogiri = 1U;
                const u8 wv1[1] = {1U};
                const auto tg_res = encode_safebayes_riichi_batch(
                    sp_v6,
                    &cur,
                    1,
                    reinterpret_cast<const u8*>(snaps_tg.data()),
                    w_syn.data() + 2U * 148U,
                    wv1,
                    1,
                    0x22C666ULL
                );
                const u16 fur_bit = tg_res.tok_pad128_u16.ptr[34U * 128U + 53U];
                if (tg_res.n_items != 1 || tg_res.target_c_idx.ptr[0] < 0 || fur_bit != 0x3F80U ||
                    !approx(tg_res.post_tR_furiten_pen.ptr[0], 0.0F)) {
                    std::fprintf(
                        stderr,
                        "FAIL[22c-syn]: tsumogiri pre-t_R furiten check failed (ci=%d fur=0x%04x "
                        "pen=%.2f)\n",
                        tg_res.n_items > 0 ? tg_res.target_c_idx.ptr[0] : -99,
                        static_cast<unsigned>(fur_bit),
                        tg_res.post_tR_furiten_pen.ptr[0]
                    );
                    return false;
                }
            }

            // Red-5 duplicate rejection: d_t37 == 34 while h13[34] == 1 -> target_c_idx == -1.
            snaps4[1].d_tile37 = 34U;
            std::vector<u8> w_dup(148U, 0U);
            const int h_dup[13] = {1, 2, 3, 12, 13, 14, 24, 25, 26, 28, 28, 28, 34};
            for (int t : h_dup) {
                ++w_dup[static_cast<std::size_t>(t)];
            }
            const u8 wv1[1] = {1U};
            const auto dup_res = encode_safebayes_riichi_batch(
                sp_v6,
                &cur,
                1,
                reinterpret_cast<const u8*>(snaps4.data()),
                w_dup.data(),
                wv1,
                1,
                0x22C777ULL
            );
            if (dup_res.n_items != 1 || dup_res.target_c_idx.ptr[0] != -1) {
                std::fprintf(
                    stderr,
                    "FAIL[22c-syn]: red-5 duplicate not rejected (n=%d ci=%d)\n",
                    dup_res.n_items,
                    dup_res.n_items > 0 ? dup_res.target_c_idx.ptr[0] : -99
                );
                return false;
            }
        }
    }

    std::printf(
        "[TEST 22] SafeBayes RiichiSnapSlot zero-leak scrub + live ExtEvalPool capture/ankan/"
        "kyoku-clear/2-step + K=64 SWAR v6/v7 batch encode + Hand A/B & post-t_R furiten OK\n"
    );
    return true;
}

bool test_wave7_constructive_tenpai_gumbel_and_temp_furiten(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);
    const Tables& tb = sp.tables();
    const RuleConfig& rules = sp.rules();

    // Part 23a: Constructive direct tenpai sampling on live Riichi states.
    // Advance real games preferring fused Riichi discards so we collect G=4 genuine Riichi roots.
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 20262301ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<State> live_roots;
    std::vector<i32> step_acts(32, 0);
    for (int step = 0; step < 260 && live_roots.size() < 4U; ++step) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const State& st = pool.state(0, g);
            if (!st.terminated && st.round.target < 0 && live_roots.size() < 4U) {
                const int hero = static_cast<int>(st.current_player) & 3;
                bool has_opp_riichi = false;
                for (int o = 1; o <= 3; ++o) {
                    if (st.players.riichi[(hero + o) & 3]) {
                        has_opp_riichi = true;
                        break;
                    }
                }
                if (has_opp_riichi) {
                    bool dup = false;
                    for (const State& prev : live_roots) {
                        if (prev.step_count == st.step_count &&
                            prev.current_player == st.current_player &&
                            prev.round.next_deck_ix == st.round.next_deck_ix) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        live_roots.push_back(st);
                    }
                }
            }
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            i32 pick = (lc > 0) ? aids[(step + g) % lc] : 0;
            int pass_a = -1;
            bool forced = false;
            for (int c = 0; c < lc && c < 32; ++c) {
                if (is_fused_riichi_action(aids[c])) {
                    pick = aids[c];
                    forced = true;
                    break;
                }
                if (aids[c] == kActionPass) {
                    pass_a = aids[c];
                }
            }
            if (!forced && pass_a >= 0) {
                pick = pass_a;
                forced = true;
            }
            if (!forced && lc > 0) {
                const int p = static_cast<int>(st.current_player) & 3;
                int best_sh = 99;
                for (int c = 0; c < lc && c < 32; ++c) {
                    const int a = aids[c];
                    const int dt = (a == kActionTsumogiri) ? static_cast<int>(st.round.last_draw)
                                                           : (is_discard_action(a) ? a : -1);
                    if (dt < 0 || dt >= kTileTypesWithRed) {
                        continue;
                    }
                    i32 h34[kTileTypes];
                    for (int f = 0; f < kTileTypes; ++f) {
                        h34[f] = static_cast<i32>(st.players.hand[p][f]);
                    }
                    const int face = to_tile_type(dt);
                    if (h34[face] <= 0) {
                        continue;
                    }
                    --h34[face];
                    const int sh = shanten_normal(tb, h34);
                    if (sh < best_sh) {
                        best_sh = sh;
                        pick = a;
                    }
                }
            }
            step_acts[static_cast<std::size_t>(g)] = pick;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }
    if (live_roots.empty()) {
        std::fprintf(stderr, "FAIL[23a]: failed to collect live Riichi states\n");
        return false;
    }

    const int G = static_cast<int>(live_roots.size());
    constexpr int K = 64;
    std::vector<float> b1_g(static_cast<std::size_t>(G) * 148U, 0.25F);
    std::vector<float> b2_g(static_cast<std::size_t>(G) * 102U, 0.03F);
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        for (int t = 0; t < 148; ++t) {
            b1_g[gu * 148U + static_cast<std::size_t>(t)] =
                0.15F + 0.08F * static_cast<float>((t * 3 + g) % 9);
        }
        for (int o = 0; o < 3; ++o) {
            float* row = b2_g.data() + gu * 102U + static_cast<std::size_t>(o) * 34U;
            for (int f = 0; f < 34; ++f) {
                row[f] = 0.02F + 0.04F * static_cast<float>((f * 5 + o * 7 + g) % 8);
            }
        }
    }

    SampleWorldsBatchOpts opts_leg{};
    opts_leg.seed = 0x23A0001ULL;
    opts_leg.defensive_count = 8;
    opts_leg.constructive_tenpai = false;
    const SampleWorldsBatchResult res_leg = sample_conserved_worlds_b1_b2_batch(
        sp,
        live_roots.data(),
        G,
        b1_g.data(),
        b2_g.data(),
        K,
        opts_leg
    );

    SampleWorldsBatchOpts opts_con = opts_leg;
    opts_con.constructive_tenpai = true;
    const SampleWorldsBatchResult res_con = sample_conserved_worlds_b1_b2_batch(
        sp,
        live_roots.data(),
        G,
        b1_g.data(),
        b2_g.data(),
        K,
        opts_con
    );

    const double total_gk = static_cast<double>(G * K);
    const double con_raw_tenpai_rate =
        1.0 - static_cast<double>(res_con.raw_riichi_invalid) / total_gk;
    const double leg_raw_tenpai_rate =
        1.0 - static_cast<double>(res_leg.raw_riichi_invalid) / total_gk;
    if (con_raw_tenpai_rate < 0.95 || res_con.raw_riichi_invalid >= res_leg.raw_riichi_invalid) {
        std::fprintf(
            stderr,
            "FAIL[23a]: constructive raw tenpai rate too low (con=%.3f inv=%lld vs leg=%.3f "
            "inv=%lld)\n",
            con_raw_tenpai_rate,
            static_cast<long long>(res_con.raw_riichi_invalid),
            leg_raw_tenpai_rate,
            static_cast<long long>(res_leg.raw_riichi_invalid)
        );
        return false;
    }

    // Verify 100% conservation across all G*K batch worlds + direct raw constructive checks
    // (before repair) for 0 furiten violations and genuine wait diversity on live_roots[0].
    for (int g = 0; g < G; ++g) {
        int exp_u[37];
        int exp_z[4];
        for (int t = 0; t < 37; ++t) {
            exp_u[t] = res_con.unseen_37.ptr[g * 37 + t];
        }
        for (int z = 0; z < 4; ++z) {
            exp_z[z] = res_con.zone_sz.ptr[g * 4 + z];
        }
        for (int k = 0; k < K; ++k) {
            u8 w4[4][37];
            std::memcpy(
                w4,
                res_con.worlds_4x37.ptr + static_cast<std::size_t>(g * K + k) * 148U,
                148U
            );
            if (!belief_detail::check_world_conserved(w4, exp_u, exp_z)) {
                std::fprintf(
                    stderr,
                    "FAIL[23a]: constructive batch conservation g=%d k=%d\n",
                    g,
                    k
                );
                return false;
            }
        }
    }

    belief_detail::BeliefGameMeta meta0{};
    belief_detail::build_belief_game_meta(live_roots[0], rules, nullptr, b1_g.data(), meta0);
    int r_seat = -1;
    for (int o = 0; o < 3; ++o) {
        if (((meta0.riichi_mask >> o) & 1) != 0) {
            r_seat = o;
            break;
        }
    }
    if (r_seat < 0) {
        std::fprintf(stderr, "FAIL[23a]: live_roots[0] has no Riichi opponent\n");
        return false;
    }
    int raw_tenpai_cnt = 0;
    int raw_furiten_cnt = 0;
    int wait_face_hits[34] = {};
    int wait_total_hits = 0;
    for (int kw = 0; kw < K; ++kw) {
        u8 w4[4][37] = {};
        i8 sw3[3] = {-1, -1, -1};
        belief_detail::sample_one_conserved_world_raw(
            meta0,
            b1_g.data(),
            b2_g.data(),
            0x23A1234ULL,
            kw,
            kw >= K - 8,
            1.0F / 1.35F,
            0.0F,
            w4,
            sw3,
            &tb,
            true
        );
        if (!belief_detail::check_world_conserved(w4, meta0.unseen_37, meta0.zone_sz)) {
            std::fprintf(stderr, "FAIL[23a]: direct raw constructive conservation kw=%d\n", kw);
            return false;
        }
        const u64 cw = belief_detail::seat_tenpai_mask(tb, w4[r_seat]);
        if (cw != 0ULL) {
            ++raw_tenpai_cnt;
            if ((cw & meta0.genb[r_seat]) != 0ULL) {
                ++raw_furiten_cnt;
            }
            for (u64 wm = cw; wm != 0ULL; wm &= wm - 1ULL) {
                ++wait_face_hits[std::countr_zero(wm)];
                ++wait_total_hits;
            }
        }
    }
    int unique_con_waits = 0;
    double con_entropy = 0.0;
    for (int f = 0; f < 34; ++f) {
        if (wait_face_hits[f] > 0) {
            ++unique_con_waits;
            const double p =
                static_cast<double>(wait_face_hits[f]) / static_cast<double>(wait_total_hits);
            con_entropy -= p * std::log(p);
        }
    }
    if (raw_tenpai_cnt < 61 || raw_furiten_cnt != 0 || unique_con_waits < 4 || con_entropy < 1.0) {
        std::fprintf(
            stderr,
            "FAIL[23a]: direct raw constructive check failed (tenpai=%d/%d furiten=%d "
            "uniq_waits=%d H=%.3f)\n",
            raw_tenpai_cnt,
            K,
            raw_furiten_cnt,
            unique_con_waits,
            con_entropy
        );
        return false;
    }

    // Verify single-state API sample_conserved_worlds_b1_b2(..., constructive_tenpai=true).
    const SampledWorldsResult sw_single = sample_conserved_worlds_b1_b2(
        tb,
        live_roots[0],
        b1_g.data(),
        b2_g.data(),
        K,
        0x23A999ULL,
        1.35F,
        8,
        rules,
        true,
        0.0F,
        true
    );
    if (!check_conservation_and_riichi(tb, live_roots[0], sw_single)) {
        std::fprintf(stderr, "FAIL[23a]: single-state constructive conservation/riichi failed\n");
        return false;
    }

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

    std::printf(
        "[TEST 23] Wave-7 constructive tenpai (raw=%.1f%% vs legacy=%.1f%%, 0 furiten, "
        "uniq_waits=%d, H=%.2f) + Gumbel repair diversity + non-Riichi same-cycle temp furiten "
        "OK\n",
        100.0 * con_raw_tenpai_rate,
        100.0 * leg_raw_tenpai_rate,
        unique_con_waits,
        con_entropy
    );
    return true;
}

bool test_wave9_last_discard_safebayes(const std::string& tables_dir) {
    static_assert(std::is_trivially_copyable_v<RiichiSnapSlot>);
    static_assert(sizeof(RiichiSnapSlot) == sizeof(State) + 4U);

    // Part 24a: Live ExtEvalPool capture/invalidation for non-Riichi last-discard (valid==2U):
    //   - captures valid==2U on non-Riichi tedashi & tsumogiri discards (0 leaks)
    //   - preserves valid==2U across kActionPass
    //   - clears valid==2U -> 0U on Pon / Chi / Ankan / OpenKan
    //   - recaptures valid==2U with last_draw==-1 & kSnapFlagAfterCall on post-Pon/Chi discard
    //   - NEVER overwrites frozen valid==1U Riichi snapshot on subsequent post-Riichi discards
    //   - clears valid==2U on kyoku end even when riichi_snap_mask == 0U
    {
        hydra3::tpu_ext::ExtEvalPool
            ext(tables_dir, 8, 1, 2, "v72", false, false, kWireVersionV72, kWireVersionV72);
        ext.reset_ext_eval(0x24A001ULL, 32, false, true, false, "v72");
        const std::vector<int> b8 = {8};
        ext.prepare_cohort_initial(0, b8, b8);

        auto step_one_lane = [&](int lane, int act) {
            auto& cm = ext.cohort_mut(0);
            for (int g = 0; g < 8; ++g) {
                cm.lane_alive[static_cast<std::size_t>(g)] = (g == lane) ? 1U : 0U;
            }
            cm.n_hero = 0;
            cm.n_opp = 0;
            cm.hero_nn_lanes.clear();
            cm.lane_action[static_cast<std::size_t>(lane)] = act;
            ext.step_and_prepare_indexed(
                0,
                hydra3::tpu_ext::ExtOppKind::kV72,
                nullptr,
                0,
                nullptr,
                0,
                b8,
                b8
            );
        };

        auto check_zero_leak = [](const State& sc, int opp, const char* tag) -> bool {
            for (int f = 0; f < kTileTypes; ++f) {
                if (sc.players.hand[opp][f] != 0 || sc.players.can_win[opp][f]) {
                    std::fprintf(stderr, "FAIL[24a-%s]: hand/can_win leak\n", tag);
                    return false;
                }
            }
            if (sc.round.deck[0] != 0 || sc.round.ura_dora_indicators[0] != -1) {
                std::fprintf(stderr, "FAIL[24a-%s]: deck/ura leak\n", tag);
                return false;
            }
            return true;
        };

        const auto& coh = ext.cohort(0);

        // Lane 0: tedashi -> pass -> Pon clear -> post-Pon recapture (last_draw==-1) -> kyoku end.
        const int opp0 = (coh.lane_seat[0] + 3) & 3;
        const auto opp0_u = static_cast<std::size_t>(opp0);
        const u8 opp0_bit = static_cast<u8>(1U << static_cast<unsigned int>(opp0));
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[0];
            st.current_player = static_cast<i8>(opp0);
            st.round.target = -1;
            st.round.last_draw = 0;
            st.round.next_deck_ix = kFirstDrawIndex - 12;
            st.round.kan_declared = false;
            st.round.is_abortive_draw_normal = false;
            std::memset(st.players.can_win, 0, sizeof(st.players.can_win));
            st.players.riichi[opp0] = false;
            st.players.riichi_declared[opp0] = false;
            st.players.is_hand_concealed[opp0] = true;
            st.players.meld_counts[opp0] = 0;
            st.players.n_kan[opp0] = 0;
            i8 h0[kTileTypesWithRed] = {};
            const int h0_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 31, 31, 8};
            for (int t : h0_t) {
                ++h0[t];
            }
            set_player_hand(st.players, opp0, h0);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            for (int f = 0; f < kTileTypesWithRed; ++f) {
                st.legal_action_mask[f] = (h0[f] > 0) ? 1U : 0U;
            }
            st.legal_action_mask[0] = 0U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp0], st.legal_action_mask, kMaxActions);
            cm.clear_riichi_snaps_lane(0U);
        }
        step_one_lane(0, 8);
        {
            const RiichiSnapSlot& sl = coh.riichi_snaps[0][opp0_u];
            if (sl.valid != hydra3::tpu::kSnapLastDiscard || sl.d_tile37 != 8U ||
                sl.is_tsumogiri != 0U || sl.pad != 0U || sl.state.round.last_draw != -1 ||
                (coh.riichi_snap_mask[0] & opp0_bit) != 0U ||
                (coh.last_disc_snap_mask[0] & opp0_bit) == 0U ||
                !check_zero_leak(sl.state, opp0, "tedashi")) {
                std::fprintf(
                    stderr,
                    "FAIL[24a]: non-Riichi tedashi capture mismatch (v=%u d=%u tg=%u pad=%u "
                    "ld=%d)\n",
                    static_cast<unsigned>(sl.valid),
                    static_cast<unsigned>(sl.d_tile37),
                    static_cast<unsigned>(sl.is_tsumogiri),
                    static_cast<unsigned>(sl.pad),
                    static_cast<int>(sl.state.round.last_draw)
                );
                return false;
            }
        }

        // kActionPass must NOT touch valid == 2U slot.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[0];
            const int last_p = (opp0 + 3) & 3;
            st.current_player = static_cast<i8>(opp0);
            st.round.target = 31;
            st.round.last_player = static_cast<i8>(last_p);
            st.round.last_draw = -1;
            st.round.kan_declared = false;
            st.round.is_abortive_draw_normal = false;
            std::memset(st.pending_winners, 0, sizeof(st.pending_winners));
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionPon] = 1U;
            st.legal_action_mask[kActionPass] = 1U;
            std::memcpy(st.players.legal_action_mask[opp0], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(0, kActionPass);
        {
            const RiichiSnapSlot& sl = coh.riichi_snaps[0][opp0_u];
            if (sl.valid != hydra3::tpu::kSnapLastDiscard || sl.d_tile37 != 8U ||
                sl.is_tsumogiri != 0U || sl.pad != 0U ||
                (coh.last_disc_snap_mask[0] & opp0_bit) == 0U) {
                std::fprintf(stderr, "FAIL[24a]: kActionPass corrupted valid==2U slot\n");
                return false;
            }
        }

        // Pon must clear valid 2U -> 0U, leaving opp0 at post-Pon discard with last_draw == -1.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[0];
            const int last_p = (opp0 + 3) & 3;
            st.current_player = static_cast<i8>(opp0);
            st.round.target = 31;
            st.round.last_player = static_cast<i8>(last_p);
            st.round.last_draw = -1;
            st.round.kan_declared = false;
            st.round.next_deck_ix = kFirstDrawIndex - 14;
            st.players.meld_counts[opp0] = 0;
            st.players.river[last_p][0] = river_pack_discard(31, false, false);
            st.players.discard_counts[last_p] = 1;
            i8 h13[kTileTypesWithRed] = {};
            const int h13_t[13] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 31, 31};
            for (int t : h13_t) {
                ++h13[t];
            }
            set_player_hand(st.players, opp0, h13);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionPon] = 1U;
            st.legal_action_mask[kActionPass] = 1U;
            std::memcpy(st.players.legal_action_mask[opp0], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(0, kActionPon);
        if (coh.riichi_snaps[0][opp0_u].valid != hydra3::tpu::kSnapEmpty ||
            (coh.last_disc_snap_mask[0] & opp0_bit) != 0U ||
            coh.states[0].current_player != static_cast<i8>(opp0) ||
            coh.states[0].round.last_draw != -1 || coh.states[0].players.meld_counts[opp0] != 1) {
            std::fprintf(stderr, "FAIL[24a]: Pon did not clear valid==2U or enter post-Pon node\n");
            return false;
        }

        // Immediate post-Pon discard recaptures valid==2U with last_draw==-1 & kSnapFlagAfterCall.
        step_one_lane(0, 27);
        {
            const RiichiSnapSlot& sl = coh.riichi_snaps[0][opp0_u];
            if (sl.valid != hydra3::tpu::kSnapLastDiscard || sl.d_tile37 != 27U ||
                sl.is_tsumogiri != 0U || sl.pad != hydra3::tpu::kSnapFlagAfterCall ||
                sl.state.round.last_draw != -1 || sl.state.players.meld_counts[opp0] != 1 ||
                !meld_is_pon(sl.state.players.melds[opp0][0]) ||
                !check_zero_leak(sl.state, opp0, "post-pon")) {
                std::fprintf(
                    stderr,
                    "FAIL[24a]: post-Pon recapture mismatch (v=%u d=%u tg=%u pad=%u ld=%d mc=%d)\n",
                    static_cast<unsigned>(sl.valid),
                    static_cast<unsigned>(sl.d_tile37),
                    static_cast<unsigned>(sl.is_tsumogiri),
                    static_cast<unsigned>(sl.pad),
                    static_cast<int>(sl.state.round.last_draw),
                    static_cast<int>(sl.state.players.meld_counts[opp0])
                );
                return false;
            }
        }

        // Kyoku end must clear valid==2U even when riichi_snap_mask == 0U!
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[0];
            st.current_player = static_cast<i8>(opp0);
            st.round.target = -1;
            st.round.last_draw = 27;
            i8 h11[kTileTypesWithRed] = {};
            const int h11_t[11] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27};
            for (int t : h11_t) {
                ++h11[t];
            }
            set_player_hand(st.players, opp0, h11);
            st.players.can_win[opp0][27] = true;
            st.players.has_yaku[opp0][kWinCurrentTile] = true;
            st.players.fan[opp0][kWinCurrentTile] = 1;
            st.players.fu[opp0][kWinCurrentTile] = 30;
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionTsumo] = 1U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp0], st.legal_action_mask, kMaxActions);
        }
        if (coh.riichi_snap_mask[0] != 0U || coh.last_disc_snap_mask[0] == 0U) {
            std::fprintf(stderr, "FAIL[24a]: unexpected mask before kyoku end\n");
            return false;
        }
        step_one_lane(0, kActionTsumo);
        if (coh.riichi_snaps[0][opp0_u].valid != hydra3::tpu::kSnapEmpty ||
            coh.last_disc_snap_mask[0] != 0U || coh.riichi_snap_mask[0] != 0U) {
            std::fprintf(stderr, "FAIL[24a]: kyoku end did not clear valid==2U snap\n");
            return false;
        }

        // Lane 1: tsumogiri red-5 -> Chi clear -> post-Chi recapture -> Ankan clear -> OpenKan clear.
        const int opp1 = (coh.lane_seat[1] + 3) & 3;
        const auto opp1_u = static_cast<std::size_t>(opp1);
        const u8 opp1_bit = static_cast<u8>(1U << static_cast<unsigned int>(opp1));
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            st.current_player = static_cast<i8>(opp1);
            st.round.target = -1;
            st.round.last_draw = 35;  // red 5p
            st.round.next_deck_ix = kFirstDrawIndex - 12;
            std::memset(st.players.can_win, 0, sizeof(st.players.can_win));
            st.players.riichi[opp1] = false;
            st.players.riichi_declared[opp1] = false;
            st.players.meld_counts[opp1] = 0;
            st.players.n_kan[opp1] = 0;
            i8 h1[kTileTypesWithRed] = {};
            const int h1_t[14] = {4, 5, 6, 12, 13, 14, 24, 25, 26, 27, 27, 28, 28, 35};
            for (int t : h1_t) {
                ++h1[t];
            }
            set_player_hand(st.players, opp1, h1);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
            cm.clear_riichi_snaps_lane(1U);
        }
        step_one_lane(1, kActionTsumogiri);
        {
            const RiichiSnapSlot& sl = coh.riichi_snaps[1][opp1_u];
            if (sl.valid != hydra3::tpu::kSnapLastDiscard || sl.d_tile37 != 35U ||
                sl.is_tsumogiri != 1U || sl.pad != 0U || sl.state.round.last_draw != 35 ||
                !check_zero_leak(sl.state, opp1, "tsumogiri-red5")) {
                std::fprintf(stderr, "FAIL[24a]: non-Riichi tsumogiri red-5 capture mismatch\n");
                return false;
            }
        }
        // Chi clears valid==2U -> post-Chi discard recaptures with last_draw==-1 & kSnapFlagAfterCall.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            const int kamicha = (opp1 + 3) & 3;
            st.current_player = static_cast<i8>(opp1);
            st.round.target = 3;  // 4m
            st.round.last_player = static_cast<i8>(kamicha);
            st.round.last_draw = -1;
            st.round.kan_declared = false;
            st.players.meld_counts[opp1] = 0;
            st.players.river[kamicha][0] = river_pack_discard(3, false, false);
            st.players.discard_counts[kamicha] = 1;
            i8 h13[kTileTypesWithRed] = {};
            const int h13_t[13] = {3, 4, 5, 6, 12, 13, 14, 24, 25, 26, 27, 28, 28};
            for (int t : h13_t) {
                ++h13[t];
            }
            set_player_hand(st.players, opp1, h13);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionChiL] = 1U;
            st.legal_action_mask[kActionPass] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(1, kActionChiL);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapEmpty ||
            (coh.last_disc_snap_mask[1] & opp1_bit) != 0U || coh.states[1].round.last_draw != -1 ||
            coh.states[1].legal_action_mask[3] != 0U || coh.states[1].legal_action_mask[6] != 0U) {
            std::fprintf(stderr, "FAIL[24a]: Chi did not clear valid==2U or enforce kuikae\n");
            return false;
        }
        step_one_lane(1, 27);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapLastDiscard ||
            coh.riichi_snaps[1][opp1_u].d_tile37 != 27U ||
            coh.riichi_snaps[1][opp1_u].pad != hydra3::tpu::kSnapFlagAfterCall ||
            coh.riichi_snaps[1][opp1_u].state.round.last_draw != -1) {
            std::fprintf(stderr, "FAIL[24a]: post-Chi recapture mismatch\n");
            return false;
        }
        // Self-Kan (Ankan) clears valid==2U.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            st.current_player = static_cast<i8>(opp1);
            st.round.target = -1;
            st.round.last_draw = 28;
            st.round.next_deck_ix = kFirstDrawIndex - 16;
            st.players.meld_counts[opp1] = 0;
            std::memset(st.players.pon, 0, sizeof(st.players.pon));
            for (int p = 0; p < kPlayers; ++p) {
                st.players.n_kan[p] = 0;
            }
            i8 h14[kTileTypesWithRed] = {};
            const int h14_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 28, 28, 28, 28, 31};
            for (int t : h14_t) {
                ++h14[t];
            }
            set_player_hand(st.players, opp1, h14);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kTileTypesWithRed + 28] = 1U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(1, kTileTypesWithRed + 28);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapEmpty ||
            (coh.last_disc_snap_mask[1] & opp1_bit) != 0U) {
            std::fprintf(stderr, "FAIL[24a]: non-Riichi Ankan did not clear valid==2U\n");
            return false;
        }
        // Recapture valid==2U, then OpenKan must clear valid==2U.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            st.current_player = static_cast<i8>(opp1);
            st.round.target = -1;
            st.round.last_draw = 31;
            st.round.next_deck_ix = kFirstDrawIndex - 16;
            st.players.meld_counts[opp1] = 0;
            std::memset(st.players.pon, 0, sizeof(st.players.pon));
            for (int p = 0; p < kPlayers; ++p) {
                st.players.n_kan[p] = 0;
            }
            i8 h14[kTileTypesWithRed] = {};
            const int h14_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 29, 29, 29, 31, 8};
            for (int t : h14_t) {
                ++h14[t];
            }
            set_player_hand(st.players, opp1, h14);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[8] = 1U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(1, 8);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapLastDiscard) {
            std::fprintf(stderr, "FAIL[24a]: pre-OpenKan valid==2U capture failed\n");
            return false;
        }
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            const int last_p = (opp1 + 3) & 3;
            st.current_player = static_cast<i8>(opp1);
            st.round.target = 29;
            st.round.last_player = static_cast<i8>(last_p);
            st.round.last_draw = -1;
            st.round.kan_declared = false;
            st.round.next_deck_ix = kFirstDrawIndex - 16;
            st.players.river[last_p][0] = river_pack_discard(29, false, false);
            st.players.discard_counts[last_p] = 1;
            i8 h13[kTileTypesWithRed] = {};
            const int h13_t[13] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 29, 29, 29, 31};
            for (int t : h13_t) {
                ++h13[t];
            }
            set_player_hand(st.players, opp1, h13);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionOpenKan] = 1U;
            st.legal_action_mask[kActionPass] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(1, kActionOpenKan);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapEmpty ||
            (coh.last_disc_snap_mask[1] & opp1_bit) != 0U) {
            std::fprintf(stderr, "FAIL[24a]: OpenKan did not clear valid==2U\n");
            return false;
        }

        // Lane 2: frozen valid==1U Riichi snapshot is NEVER overwritten by later discards!
        const int opp2 = (coh.lane_seat[2] + 3) & 3;
        const auto opp2_u = static_cast<std::size_t>(opp2);
        const u8 opp2_bit = static_cast<u8>(1U << static_cast<unsigned int>(opp2));
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[2];
            st.current_player = static_cast<i8>(opp2);
            st.round.target = -1;
            st.round.last_draw = 0;
            st.round.score[opp2] = 250;
            st.round.next_deck_ix = kFirstDrawIndex - 12;
            std::memset(st.players.can_win, 0, sizeof(st.players.can_win));
            st.players.riichi[opp2] = false;
            st.players.riichi_declared[opp2] = false;
            st.players.is_hand_concealed[opp2] = true;
            st.players.meld_counts[opp2] = 0;
            i8 h14[kTileTypesWithRed] = {};
            const int h14_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 8};
            for (int t : h14_t) {
                ++h14[t];
            }
            set_player_hand(st.players, opp2, h14);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[8] = 1U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            st.legal_action_mask[kActionRiichi] = 1U;
            std::memcpy(st.players.legal_action_mask[opp2], st.legal_action_mask, kMaxActions);
            cm.clear_riichi_snaps_lane(2U);
        }
        step_one_lane(2, kActionRiichiDiscardFirst + 8);
        if (coh.riichi_snaps[2][opp2_u].valid != hydra3::tpu::kSnapRiichi ||
            coh.riichi_snaps[2][opp2_u].d_tile37 != 8U ||
            (coh.riichi_snap_mask[2] & opp2_bit) == 0U ||
            (coh.last_disc_snap_mask[2] & opp2_bit) != 0U) {
            std::fprintf(stderr, "FAIL[24a]: frozen Riichi capture failed on lane 2\n");
            return false;
        }
        // Subsequent post-Riichi tsumogiri discard of 17 (9p) must NEVER overwrite valid==1U!
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[2];
            st.current_player = static_cast<i8>(opp2);
            st.round.target = -1;
            st.round.last_draw = 17;
            st.players.riichi[opp2] = true;
            i8 h14[kTileTypesWithRed] = {};
            const int h14_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 17};
            for (int t : h14_t) {
                ++h14[t];
            }
            set_player_hand(st.players, opp2, h14);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp2], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(2, kActionTsumogiri);
        if (coh.riichi_snaps[2][opp2_u].valid != hydra3::tpu::kSnapRiichi ||
            coh.riichi_snaps[2][opp2_u].d_tile37 != 8U ||
            coh.riichi_snaps[2][opp2_u].is_tsumogiri != 0U ||
            coh.riichi_snaps[2][opp2_u].pad != 0U || (coh.riichi_snap_mask[2] & opp2_bit) == 0U ||
            (coh.last_disc_snap_mask[2] & opp2_bit) != 0U) {
            std::fprintf(stderr, "FAIL[24a]: subsequent post-Riichi discard overwrote valid==1U\n");
            return false;
        }
    }

    // Part 24b & 24c: Batched SafeBayes encoder parity (include_last_disc=false) and full
    // threat-filtered last-discard encoding across K=64 worlds on both wire v6 (v72) and v7 (v73).
    {
        BeliefSearchPool sp_v6(tables_dir, 64, 4, RuleConfig::tenhou_houou(), kWireVersionV72);
        BeliefSearchPool sp_v7(tables_dir, 64, 4, RuleConfig::tenhou_houou(), kWireVersionV73);
        constexpr int G = 5;
        constexpr int K = 64;
        std::array<State, G> roots{};
        std::array<std::array<RiichiSnapSlot, 4>, G> snaps{};
        std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
        std::vector<u8> wv(static_cast<std::size_t>(G * K), 1U);

        auto init_base_state = [](State& st) {
            reset_state(st);
            st.current_player = 0;
            st.round.dealer = 0;
            st.round.round = 1;
            st.round.dora_indicators[0] = 27;
            st.round.last_deck_ix = kDeadWallTiles;
            st.round.next_deck_ix = kDeadWallTiles + 20;
            for (int p = 0; p < kPlayers; ++p) {
                st.round.seat_wind[p] = static_cast<i8>(p);
                st.players.riichi[p] = false;
                st.players.riichi_declared[p] = false;
            }
        };

        // g = 0: 2-meld open discard (opp=1, rel_o=1, mc=2, tsumogiri 27=East, low turn dc=4).
        {
            State pre{};
            init_base_state(pre);
            pre.players.melds[1][0] = meld_make(kActionPon, 31, 1);
            pre.players.melds[1][1] = meld_make(kActionPon, 32, 2);
            pre.players.meld_counts[1] = 2;
            pre.players.is_hand_concealed[1] = false;
            const int r0[3] = {0, 8, 9};
            for (int i = 0; i < 3; ++i) {
                pre.players.river[1][i] = river_pack_discard(r0[i], false, false);
            }
            pre.players.discard_counts[1] = 3;

            State cur = pre;
            cur.players.river[1][3] = river_pack_discard(27, true, false);
            cur.players.discard_counts[1] = 4;
            roots[0] = cur;

            snaps[0][1].state = pre;
            scrub_riichi_snap_state(snaps[0][1].state, 1, 27, true);
            snaps[0][1].valid = hydra3::tpu::kSnapLastDiscard;
            snaps[0][1].d_tile37 = 27U;
            snaps[0][1].is_tsumogiri = 1U;
            snaps[0][1].pad = 0U;

            for (int k = 0; k < K; ++k) {
                u8* dst = worlds.data() + static_cast<std::size_t>(0 * K + k) * 148U + 0U * 37U;
                const int h7[7] = {1, 2, 3, 12, (k % 2 == 0) ? 13 : 35, 14, 18 + (k % 9)};
                for (int t : h7) {
                    ++dst[t];
                }
            }
        }

        // g = 1: Post-Pon last_draw==-1 discard (opp=2, rel_o=2, mc=1, Pon of 5m=4, disc 27=East).
        // Every world holds black 5m (4) or red 5m (34) so kuikae MUST forbid both 4 and 34!
        {
            State pre{};
            init_base_state(pre);
            pre.players.melds[2][0] = meld_make(kActionPon, 4, 1);
            pre.players.meld_counts[2] = 1;
            pre.players.is_hand_concealed[2] = false;
            pre.players.river[2][0] = river_pack_discard(0, false, false);
            pre.players.river[2][1] = river_pack_discard(8, false, false);
            pre.players.discard_counts[2] = 2;
            pre.round.last_draw = -1;
            pre.round.action_history[0][0] = 2;
            pre.round.action_history[1][0] = kActionPon;
            pre.round.action_history[2][0] = -1;
            pre.round.round_step = 1;

            State cur = pre;
            cur.players.river[2][2] = river_pack_discard(27, false, false);
            cur.players.discard_counts[2] = 3;
            roots[1] = cur;

            snaps[1][2].state = pre;
            scrub_riichi_snap_state(snaps[1][2].state, 2, 27, false);
            snaps[1][2].valid = hydra3::tpu::kSnapLastDiscard;
            snaps[1][2].d_tile37 = 27U;
            snaps[1][2].is_tsumogiri = 0U;
            snaps[1][2].pad = hydra3::tpu::kSnapFlagAfterCall;

            for (int k = 0; k < K; ++k) {
                u8* dst = worlds.data() + static_cast<std::size_t>(1 * K + k) * 148U + 1U * 37U;
                const int h10[10] =
                    {0, 1, 2, 12, 13, 14, 24, 25, (k % 2 == 0) ? 4 : 34, 18 + (k % 6)};
                for (int t : h10) {
                    ++dst[t];
                }
            }
        }

        // g = 2: Late concealed tedashi dama push (opp=1, rel_o=1, mc=0, dc=8 >= 8, disc 8=9m).
        {
            State pre{};
            init_base_state(pre);
            pre.players.meld_counts[1] = 0;
            pre.players.is_hand_concealed[1] = true;
            const int r7[7] = {0, 9, 17, 18, 26, 27, 28};
            for (int i = 0; i < 7; ++i) {
                pre.players.river[1][i] = river_pack_discard(r7[i], false, false);
            }
            pre.players.discard_counts[1] = 7;

            State cur = pre;
            cur.players.river[1][7] = river_pack_discard(8, false, false);
            cur.players.discard_counts[1] = 8;
            roots[2] = cur;

            snaps[2][1].state = pre;
            scrub_riichi_snap_state(snaps[2][1].state, 1, 8, false);
            snaps[2][1].valid = hydra3::tpu::kSnapLastDiscard;
            snaps[2][1].d_tile37 = 8U;
            snaps[2][1].is_tsumogiri = 0U;
            snaps[2][1].pad = 0U;

            for (int k = 0; k < K; ++k) {
                u8* dst = worlds.data() + static_cast<std::size_t>(2 * K + k) * 148U + 0U * 37U;
                const int h13[13] =
                    {1, 2, 3, 10, 11, 12, 19, 20, 21, 31, 31, 13 + (k % 4), 22 + ((k / 4) % 4)};
                for (int t : h13) {
                    ++dst[t];
                }
            }
        }

        // g = 3: Filtered-out calm opponents:
        //   opp=1: early concealed tedashi (dc=7 < 8)
        //   opp=2: late concealed tsumogiri (dc=12, tg=1)
        //   opp=3: 1-meld tsumogiri (mc=1, tg=1)
        {
            State cur{};
            init_base_state(cur);
            cur.players.discard_counts[1] = 7;
            cur.players.discard_counts[2] = 12;
            cur.players.melds[3][0] = meld_make(kActionPon, 31, 1);
            cur.players.meld_counts[3] = 1;
            cur.players.is_hand_concealed[3] = false;
            cur.players.discard_counts[3] = 10;
            roots[3] = cur;

            for (int opp = 1; opp <= 3; ++opp) {
                snaps[3][static_cast<std::size_t>(opp)].state = cur;
                const bool tg = (opp != 1);
                scrub_riichi_snap_state(snaps[3][static_cast<std::size_t>(opp)].state, opp, 27, tg);
                snaps[3][static_cast<std::size_t>(opp)].valid = hydra3::tpu::kSnapLastDiscard;
                snaps[3][static_cast<std::size_t>(opp)].d_tile37 = 27U;
                snaps[3][static_cast<std::size_t>(opp)].is_tsumogiri = tg ? 1U : 0U;
                snaps[3][static_cast<std::size_t>(opp)].pad = 0U;
            }
        }

        // g = 4: Post-Chi last_draw==-1 suji-kuikae via action_history fallback (pad==0U!):
        //   opp=3 (rel_o=3, mc=1, kActionChiL on 3=4m -> forbids 3=4m AND 6=7m, disc 27=East).
        {
            State pre{};
            init_base_state(pre);
            pre.players.melds[3][0] = meld_make(kActionChiL, 3, 3);
            pre.players.meld_counts[3] = 1;
            pre.players.is_hand_concealed[3] = false;
            pre.players.river[3][0] = river_pack_discard(0, false, false);
            pre.players.discard_counts[3] = 1;
            pre.round.last_draw = -1;
            pre.round.action_history[0][0] = 3;
            pre.round.action_history[1][0] = kActionChiL;
            pre.round.action_history[2][0] = -1;
            pre.round.round_step = 1;

            State cur = pre;
            cur.players.river[3][1] = river_pack_discard(27, false, false);
            cur.players.discard_counts[3] = 2;
            roots[4] = cur;

            snaps[4][3].state = pre;
            scrub_riichi_snap_state(snaps[4][3].state, 3, 27, false);
            snaps[4][3].valid = hydra3::tpu::kSnapLastDiscard;
            snaps[4][3].d_tile37 = 27U;
            snaps[4][3].is_tsumogiri = 0U;
            snaps[4][3].pad = 0U;  // Exercises action_history post-call fallback!

            for (int k = 0; k < K; ++k) {
                u8* dst = worlds.data() + static_cast<std::size_t>(4 * K + k) * 148U + 2U * 37U;
                const int h10[10] = {0, 1, 2, 3, 6, 12, 13, 14, 24, 18 + (k % 6)};
                for (int t : h10) {
                    ++dst[t];
                }
            }
        }

        // Part 24b: include_last_disc=false strictly ignores valid==2U (0-byte backward parity).
        {
            const auto off_res = encode_safebayes_riichi_batch(
                sp_v6,
                roots.data(),
                G,
                reinterpret_cast<const u8*>(snaps.data()),
                worlds.data(),
                wv.data(),
                K,
                0x24B001ULL,
                false,
                8
            );
            if (off_res.n_items != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[24b]: include_last_disc=false emitted n_items=%d on valid==2U only\n",
                    off_res.n_items
                );
                return false;
            }
            for (int g = 0; g < G; ++g) {
                if (off_res.has_riichi_mask.ptr[g] != 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL[24b]: has_riichi_mask[%d]=%u with include_last_disc=false\n",
                        g,
                        static_cast<unsigned>(off_res.has_riichi_mask.ptr[g])
                    );
                    return false;
                }
            }

            // Mixed Riichi (valid==1U on opp=2) + non-Riichi (valid==2U on opp=1): bit-exact
            // 0-byte parity between snaps_with_v2 and snaps_without_v2 when include_last_disc=false.
            State mix_root = roots[0];
            mix_root.players.riichi[2] = true;
            mix_root.players.meld_counts[2] = 0;
            mix_root.players.is_hand_concealed[2] = true;
            mix_root.players.river[2][0] = river_pack_discard(4, false, true);
            mix_root.players.discard_counts[2] = 1;
            std::array<RiichiSnapSlot, 4> mix_with = snaps[0];
            State pre_r{};
            init_base_state(pre_r);
            mix_with[2].state = pre_r;
            scrub_riichi_snap_state(mix_with[2].state, 2, 4, false);
            mix_with[2].valid = hydra3::tpu::kSnapRiichi;
            mix_with[2].d_tile37 = 4U;
            mix_with[2].is_tsumogiri = 0U;
            auto mix_no_v2 = mix_with;
            mix_no_v2[1] = RiichiSnapSlot{};

            std::vector<u8> w_mix(static_cast<std::size_t>(K) * 148U, 0U);
            const int ha[13] = {0, 1, 2, 12, 13, 14, 15, 16, 28, 28, 28, 26, 26};
            for (int k = 0; k < K; ++k) {
                u8* z1 = w_mix.data() + static_cast<std::size_t>(k) * 148U + 1U * 37U;
                for (int t : ha) {
                    ++z1[t];
                }
            }
            const auto r_with = encode_safebayes_riichi_batch(
                sp_v6,
                &mix_root,
                1,
                reinterpret_cast<const u8*>(mix_with.data()),
                w_mix.data(),
                wv.data(),
                K,
                0x24B002ULL,
                false,
                8
            );
            const auto r_without = encode_safebayes_riichi_batch(
                sp_v6,
                &mix_root,
                1,
                reinterpret_cast<const u8*>(mix_no_v2.data()),
                w_mix.data(),
                wv.data(),
                K,
                0x24B002ULL,
                false,
                8
            );
            if (r_with.n_items != K || r_without.n_items != K ||
                r_with.has_riichi_mask.ptr[0] != 2U || r_without.has_riichi_mask.ptr[0] != 2U ||
                std::memcmp(
                    r_with.tok_pad128_u16.ptr,
                    r_without.tok_pad128_u16.ptr,
                    r_with.tok_pad128_u16.count * sizeof(u16)
                ) != 0 ||
                std::memcmp(
                    r_with.events_u32.ptr,
                    r_without.events_u32.ptr,
                    r_with.events_u32.count * sizeof(u32)
                ) != 0 ||
                std::memcmp(r_with.desc_bk.ptr, r_without.desc_bk.ptr, r_with.desc_bk.count) != 0 ||
                std::memcmp(
                    r_with.target_c_idx.ptr,
                    r_without.target_c_idx.ptr,
                    r_with.target_c_idx.count * sizeof(i32)
                ) != 0 ||
                std::memcmp(
                    r_with.post_tR_furiten_pen.ptr,
                    r_without.post_tR_furiten_pen.ptr,
                    r_with.post_tR_furiten_pen.count * sizeof(float)
                ) != 0) {
                std::fprintf(stderr, "FAIL[24b]: include_last_disc=false broke 0-byte parity\n");
                return false;
            }
        }

        // Part 24c: include_last_disc=true encodes g in {0, 1, 2, 4} (4 * 64 = 256 items) and
        // skips g == 3 on both wire v6 (v72) and wire v7 (v73).
        auto verify_last_disc_batch = [&](BeliefSearchPool& sp_cur, const char* tag) -> bool {
            const auto res = encode_safebayes_riichi_batch(
                sp_cur,
                roots.data(),
                G,
                reinterpret_cast<const u8*>(snaps.data()),
                worlds.data(),
                wv.data(),
                K,
                0x24C001ULL,
                true,
                8
            );
            if (res.n_items != 4 * K || res.has_riichi_mask.ptr[0] != 1U ||
                res.has_riichi_mask.ptr[1] != 2U || res.has_riichi_mask.ptr[2] != 1U ||
                res.has_riichi_mask.ptr[3] != 0U || res.has_riichi_mask.ptr[4] != 4U) {
                std::fprintf(
                    stderr,
                    "FAIL[24c-%s]: n_items=%d masks=[%u,%u,%u,%u,%u]\n",
                    tag,
                    res.n_items,
                    static_cast<unsigned>(res.has_riichi_mask.ptr[0]),
                    static_cast<unsigned>(res.has_riichi_mask.ptr[1]),
                    static_cast<unsigned>(res.has_riichi_mask.ptr[2]),
                    static_cast<unsigned>(res.has_riichi_mask.ptr[3]),
                    static_cast<unsigned>(res.has_riichi_mask.ptr[4])
                );
                return false;
            }
            std::array<int, G> g_cnt{};
            for (int idx = 0; idx < res.n_items; ++idx) {
                const auto iu = static_cast<std::size_t>(idx);
                const int g = res.item_g.ptr[iu];
                const int ci = res.target_c_idx.ptr[iu];
                const int lc = res.legal_counts.ptr[iu];
                if (g < 0 || g >= G || g == 3 || ci < 0 || ci >= lc) {
                    std::fprintf(
                        stderr,
                        "FAIL[24c-%s]: idx=%d g=%d ci=%d lc=%d\n",
                        tag,
                        idx,
                        g,
                        ci,
                        lc
                    );
                    return false;
                }
                ++g_cnt[static_cast<std::size_t>(g)];
                const i8* db = res.desc_bk.ptr + iu * 32U * 16U;
                const int got_act =
                    static_cast<int>(static_cast<u8>(db[static_cast<std::size_t>(ci) * 16U]));
                int exp_act = -1;
                if (g == 0) {
                    exp_act = kActionTsumogiri;
                } else if (g == 1 || g == 4) {
                    exp_act = 27;
                } else if (g == 2) {
                    exp_act = 8;
                }
                if (got_act != exp_act || is_fused_riichi_action(got_act)) {
                    std::fprintf(
                        stderr,
                        "FAIL[24c-%s]: g=%d idx=%d got_act=%d exp=%d\n",
                        tag,
                        g,
                        idx,
                        got_act,
                        exp_act
                    );
                    return false;
                }
                if (g == 1 || g == 4) {
                    for (int c = 0; c < lc; ++c) {
                        const int a = static_cast<int>(
                            static_cast<u8>(db[static_cast<std::size_t>(c) * 16U])
                        );
                        if (a == kActionTsumogiri || a == kActionTsumo ||
                            is_fused_riichi_action(a)) {
                            std::fprintf(
                                stderr,
                                "FAIL[24c-%s]: post-call g=%d allowed illegal act=%d\n",
                                tag,
                                g,
                                a
                            );
                            return false;
                        }
                        if (g == 1 && (a == 4 || a == 34)) {
                            std::fprintf(
                                stderr,
                                "FAIL[24c-%s]: post-Pon g=1 leaked kuikae tile=%d\n",
                                tag,
                                a
                            );
                            return false;
                        }
                        if (g == 4 && (a == 3 || a == 6)) {
                            std::fprintf(
                                stderr,
                                "FAIL[24c-%s]: post-Chi g=4 leaked suji-kuikae tile=%d\n",
                                tag,
                                a
                            );
                            return false;
                        }
                    }
                }
            }
            if (g_cnt[0] != K || g_cnt[1] != K || g_cnt[2] != K || g_cnt[3] != 0 || g_cnt[4] != K) {
                std::fprintf(stderr, "FAIL[24c-%s]: per-game item counts mismatch\n", tag);
                return false;
            }
            for (int gk = 0; gk < G * K; ++gk) {
                if (!approx(res.post_tR_furiten_pen.ptr[gk], 0.0F)) {
                    std::fprintf(
                        stderr,
                        "FAIL[24c-%s]: non-Riichi game got nonzero post_tR_furiten_pen=%.2f\n",
                        tag,
                        res.post_tR_furiten_pen.ptr[gk]
                    );
                    return false;
                }
            }
            if (sp_cur.wire_version() >= kWireVersionV73) {
                if (res.tok_ext_u16.count !=
                        static_cast<std::size_t>(res.n_items) *
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) ||
                    res.cand_feat_u16.count !=
                        static_cast<std::size_t>(res.n_items) *
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73)) {
                    std::fprintf(stderr, "FAIL[24c-%s]: v73 ext/cand_feat size mismatch\n", tag);
                    return false;
                }
            }
            return true;
        };

        if (!verify_last_disc_batch(sp_v6, "v72") || !verify_last_disc_batch(sp_v7, "v73")) {
            return false;
        }

        // Verify last_disc_min_turn=9 excludes g=2 (dc=8 < 9) cleanly.
        const auto res_min9 = encode_safebayes_riichi_batch(
            sp_v6,
            roots.data(),
            G,
            reinterpret_cast<const u8*>(snaps.data()),
            worlds.data(),
            wv.data(),
            K,
            0x24C009ULL,
            true,
            9
        );
        if (res_min9.n_items != 3 * K || res_min9.has_riichi_mask.ptr[2] != 0U) {
            std::fprintf(
                stderr,
                "FAIL[24c]: last_disc_min_turn=9 did not filter dc=8 (n=%d mask2=%u)\n",
                res_min9.n_items,
                static_cast<unsigned>(res_min9.has_riichi_mask.ptr[2])
            );
            return false;
        }
    }

    std::printf(
        "[TEST 24] Wave-9 Last-Discard (t_last->t) SafeBayes ExtEvalPool capture/call-clear/"
        "post-call-recapture/riichi-preserve/kyoku-clear + 0-byte backward parity + K=64 "
        "2-meld/kuikae/dama v6&v7 encode OK\n"
    );
    return true;
}

bool test_nwm_b2_cal_and_batch_conservation(const std::string& tables_dir) {
    // Part 25a: Lean Theorems #2-#6: 4-wait ready hand q = [0.25, 0.25, 0.25, 0.25].
    // NWM sum recovers exact p_tenpai == 1.0F (and normalized conditional waits summing to 1.0F,
    // skipping calibrate_b2_prob bias), whereas legacy noisy-OR yields 1 - 0.75^4 == 0.68359375F.
    {
        float q4[34] = {};
        q4[1] = 0.25F;
        q4[4] = 0.25F;
        q4[7] = 0.25F;
        q4[12] = 0.25F;

        float cal_nwm[34] = {};
        const float p_nwm = belief_detail::compute_b2_cal_row(q4, 0.0F, cal_nwm, true);
        float sum_nwm = 0.0F;
        for (int f = 0; f < 34; ++f) {
            sum_nwm += cal_nwm[f];
        }
        if (!approx(p_nwm, 1.0F, 1.0e-6F) || !approx(sum_nwm, 1.0F, 1.0e-6F) ||
            !approx(cal_nwm[1], 0.25F, 1.0e-6F) || !approx(cal_nwm[4], 0.25F, 1.0e-6F) ||
            !approx(cal_nwm[7], 0.25F, 1.0e-6F) || !approx(cal_nwm[12], 0.25F, 1.0e-6F)) {
            std::fprintf(stderr, "FAIL[25a]: NWM 4-wait p_tenpai=%.6f sum=%.6f\n", p_nwm, sum_nwm);
            return false;
        }

        // NWM skips calibrate_b2_prob bias even when a non-zero legacy bias is passed.
        float cal_nwm_bias[34] = {};
        const float p_nwm_bias =
            belief_detail::compute_b2_cal_row(q4, -1.38629436F, cal_nwm_bias, true);
        if (!approx(p_nwm_bias, 1.0F, 1.0e-6F) ||
            std::memcmp(cal_nwm, cal_nwm_bias, sizeof(cal_nwm)) != 0) {
            std::fprintf(stderr, "FAIL[25a]: NWM did not skip calibrate_b2_prob bias\n");
            return false;
        }

        // Partial readiness q = [0.10, 0.20] -> p_tenpai == 0.30F, conditional [1/3, 2/3].
        float q_part[34] = {};
        q_part[2] = 0.10F;
        q_part[5] = 0.20F;
        float cal_part[34] = {};
        const float p_part = belief_detail::compute_b2_cal_row(q_part, 0.0F, cal_part, true);
        if (!approx(p_part, 0.30F, 1.0e-6F) || !approx(cal_part[2], 1.0F / 3.0F, 1.0e-5F) ||
            !approx(cal_part[5], 2.0F / 3.0F, 1.0e-5F)) {
            std::fprintf(
                stderr,
                "FAIL[25a]: NWM partial readiness p=%.6f c2=%.6f c5=%.6f\n",
                p_part,
                cal_part[2],
                cal_part[5]
            );
            return false;
        }

        // Legacy b2_is_nwm=false exhibits Weierstrass underestimation 1 - 0.75^4 == 0.68359375F
        // and stays bit-exact identical to the 3-argument default call.
        float cal_leg[34] = {};
        float cal_def[34] = {};
        const float p_leg = belief_detail::compute_b2_cal_row(q4, 0.0F, cal_leg, false);
        const float p_def = belief_detail::compute_b2_cal_row(q4, 0.0F, cal_def);
        const float expected_weier = 1.0F - 0.75F * 0.75F * 0.75F * 0.75F;
        if (!approx(p_leg, expected_weier, 1.0e-6F) || p_leg != p_def ||
            std::memcmp(cal_leg, cal_def, sizeof(cal_leg)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[25a]: legacy noisy-OR mismatch got=%.6f exp=%.6f\n",
                p_leg,
                expected_weier
            );
            return false;
        }
    }

    // Part 25b & 25c: 0-byte legacy parity for b2_is_nwm=false + full 37-tile & red-5
    // conservation for b2_is_nwm=true in sample_conserved_worlds_b1_b2_batch, plus direct
    // non-Riichi NWM p_tenpai checks (no <0.08F hard-skip, no m>=3 prior table override).
    BeliefSearchPool sp(tables_dir, 64, 4);
    const Tables& tb = sp.tables();
    const RuleConfig& rules = sp.rules();

    MahCuTpuPool pool(tables_dir, 16, 1, 4, 20262501ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int step = 0; step < 36; ++step) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            step_acts[static_cast<std::size_t>(g)] = (lc > 0) ? aids[(step + g) % lc] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    std::vector<State> roots;
    for (int g = 0; g < 16 && roots.size() < 4U; ++g) {
        const State& st = pool.state(0, g);
        if (!st.terminated && st.round.target < 0) {
            roots.push_back(st);
        }
    }
    if (roots.size() < 4U) {
        std::fprintf(stderr, "FAIL[25b]: collected only %zu roots\n", roots.size());
        return false;
    }

    const int G = static_cast<int>(roots.size());
    constexpr int K = 32;
    std::vector<float> b1_g(static_cast<std::size_t>(G) * 148U, 0.25F);
    std::vector<float> b2_nwm(static_cast<std::size_t>(G) * 102U, 0.0F);
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        for (int o = 0; o < 3; ++o) {
            float* row = b2_nwm.data() + gu * 102U + static_cast<std::size_t>(o) * 34U;
            // Normalized 4-wait NWM mass summing to 0.80F (<= 1.0F).
            row[(g * 3 + o * 5 + 1) % 34] = 0.20F;
            row[(g * 3 + o * 5 + 4) % 34] = 0.20F;
            row[(g * 3 + o * 5 + 7) % 34] = 0.20F;
            row[(g * 3 + o * 5 + 13) % 34] = 0.20F;
        }
    }

    SampleWorldsBatchOpts opts_def{};
    opts_def.seed = 0x25B0001ULL;
    opts_def.defensive_count = 4;
    opts_def.b2_logit_bias = -1.38629436F;
    const SampleWorldsBatchResult res_def = sample_conserved_worlds_b1_b2_batch(
        sp,
        roots.data(),
        G,
        b1_g.data(),
        b2_nwm.data(),
        K,
        opts_def
    );

    SampleWorldsBatchOpts opts_false = opts_def;
    opts_false.b2_is_nwm = false;
    const SampleWorldsBatchResult res_false = sample_conserved_worlds_b1_b2_batch(
        sp,
        roots.data(),
        G,
        b1_g.data(),
        b2_nwm.data(),
        K,
        opts_false,
        nullptr,
        false,
        false
    );
    const std::size_t w_bytes = static_cast<std::size_t>(G) * static_cast<std::size_t>(K) * 148U;
    const std::size_t gk_u = static_cast<std::size_t>(G) * static_cast<std::size_t>(K);
    if (res_def.raw_riichi_invalid != res_false.raw_riichi_invalid ||
        std::memcmp(res_def.worlds_4x37.ptr, res_false.worlds_4x37.ptr, w_bytes) != 0 ||
        std::memcmp(res_def.world_valid.ptr, res_false.world_valid.ptr, gk_u) != 0 ||
        std::memcmp(res_def.log_lik_delta.ptr, res_false.log_lik_delta.ptr, gk_u * sizeof(float)) !=
            0) {
        std::fprintf(stderr, "FAIL[25b]: b2_is_nwm=false drifted from legacy output\n");
        return false;
    }

    for (bool use_con : {false, true}) {
        SampleWorldsBatchOpts opts_nwm = opts_def;
        opts_nwm.b2_logit_bias = 0.0F;
        opts_nwm.constructive_tenpai = use_con;
        opts_nwm.b2_is_nwm = true;
        const SampleWorldsBatchResult res_nwm = sample_conserved_worlds_b1_b2_batch(
            sp,
            roots.data(),
            G,
            b1_g.data(),
            b2_nwm.data(),
            K,
            opts_nwm
        );
        for (int g = 0; g < G; ++g) {
            int exp_u[37];
            int exp_z[4];
            for (int t = 0; t < 37; ++t) {
                exp_u[t] = res_nwm.unseen_37.ptr[g * 37 + t];
            }
            for (int z = 0; z < 4; ++z) {
                exp_z[z] = res_nwm.zone_sz.ptr[g * 4 + z];
            }
            for (int k = 0; k < K; ++k) {
                u8 w4[4][37];
                std::memcpy(
                    w4,
                    res_nwm.worlds_4x37.ptr + static_cast<std::size_t>(g * K + k) * 148U,
                    148U
                );
                if (!belief_detail::check_world_conserved(w4, exp_u, exp_z)) {
                    std::fprintf(
                        stderr,
                        "FAIL[25c]: NWM batch conservation failed con=%d g=%d k=%d\n",
                        use_con ? 1 : 0,
                        g,
                        k
                    );
                    return false;
                }
            }
        }
    }

    // Verify NWM removes the <0.08F hard-skip on non-Riichi 0-meld seats AND respects p_tenpai
    // directly at m>=3 (instead of forcing the hand-coded >=0.68 prior table).
    {
        belief_detail::BeliefGameMeta meta_low{};
        belief_detail::build_belief_game_meta(roots[0], rules, nullptr, b1_g.data(), meta_low);
        meta_low.riichi_mask = 0;
        meta_low.opp_melds[0] = 0;
        meta_low.opp_disc_cnt[0] = 3;
        meta_low.genb[0] = 0ULL;

        float b2_low[3 * 34] = {};
        b2_low[0] = 0.05F;  // < 0.08F legacy hard-skip threshold!
        int found_kw = -1;
        for (int kw = 0; kw < 256; ++kw) {
            if (belief_detail::non_riichi_tenpai_u01(0x25C001ULL, kw, 0) < 0.05F) {
                found_kw = kw;
                break;
            }
        }
        if (found_kw < 0) {
            std::fprintf(stderr, "FAIL[25c]: could not find u01 < 0.05 draw\n");
            return false;
        }
        u8 w_nwm[4][37] = {};
        u8 w_leg[4][37] = {};
        i8 sw_nwm[3] = {-1, -1, -1};
        i8 sw_leg[3] = {-1, -1, -1};
        belief_detail::sample_one_conserved_world_raw(
            meta_low,
            b1_g.data(),
            b2_low,
            0x25C001ULL,
            found_kw,
            false,
            1.0F,
            0.0F,
            w_nwm,
            sw_nwm,
            &tb,
            false,
            true
        );
        belief_detail::sample_one_conserved_world_raw(
            meta_low,
            b1_g.data(),
            b2_low,
            0x25C001ULL,
            found_kw,
            false,
            1.0F,
            0.0F,
            w_leg,
            sw_leg,
            &tb,
            false,
            false
        );
        if (sw_nwm[0] != 0 || sw_leg[0] != -1 ||
            !belief_detail::check_world_conserved(w_nwm, meta_low.unseen_37, meta_low.zone_sz)) {
            std::fprintf(
                stderr,
                "FAIL[25c]: NWM <0.08F skip check failed (nwm=%d leg=%d)\n",
                static_cast<int>(sw_nwm[0]),
                static_cast<int>(sw_leg[0])
            );
            return false;
        }

        // m>=3 with NWM p_tenpai=0.0F must NOT force tenpai via the legacy >=0.68 table.
        belief_detail::BeliefGameMeta meta_m3 = meta_low;
        meta_m3.opp_melds[0] = 3;
        meta_m3.opp_disc_cnt[0] = 12;
        float b2_zero[3 * 34] = {};
        u8 w_m3_nwm[4][37] = {};
        i8 sw_m3_nwm[3] = {-1, -1, -1};
        belief_detail::sample_one_conserved_world_raw(
            meta_m3,
            b1_g.data(),
            b2_zero,
            0x25C002ULL,
            0,
            false,
            1.0F,
            0.0F,
            w_m3_nwm,
            sw_m3_nwm,
            &tb,
            false,
            true
        );
        if (sw_m3_nwm[0] != -1) {
            std::fprintf(
                stderr,
                "FAIL[25c]: NWM m>=3 with p_tenpai=0 unexpectedly seeded wait=%d\n",
                static_cast<int>(sw_m3_nwm[0])
            );
            return false;
        }
    }

    std::printf(
        "[TEST 25] NWM b2_is_nwm exact sum (1.0 vs Weierstrass 0.6836), 0-byte legacy parity, "
        "37-tile/red-5 batch conservation, and direct non-Riichi p_tenpai OK\n"
    );
    return true;
}

bool test_wave14_leak_sinkhorn_lastcopy_and_rules(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 256, 2);
    const H3Grp2Mlp vgrp = make_test_vgrp();
    sp.set_vgrp(vgrp);
    const Tables& tb = sp.tables();
    const RuleConfig rules = sp.rules();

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

    // Part 26b: 13D P1-1 + P2-1 gauge-invariant wb1 Sinkhorn fixed-point & 12-iter convergence,
    // plus 13D P1-2 zero +ln(2) 5m bias in repair_riichi_world_swar.
    {
        int ru[37];
        int ru_sum = 0;
        for (int t = 0; t < 37; ++t) {
            ru[t] = (t < 24) ? 3 : ((t < 34) ? 2 : 1);
            ru_sum += ru[t];
        }
        ru[0] += 98 - ru_sum;  // sum == 98 == 13 + 13 + 13 + 59
        const int rc[4] = {13, 13, 13, 59};
        float p_sk[4][37];
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                const u64 h = splitmix64(0x26B001ULL + static_cast<u64>(z * 37 + t));
                const float lg =
                    (static_cast<float>((h >> 40U) & 0xFFFFFFU) * (1.0F / 16777216.0F) - 0.5F) *
                    4.0F;
                p_sk[z][t] = std::exp(lg);
            }
        }
        // Converge reference joint matrix P_sk with 100 iterations.
        for (int it = 0; it < 100; ++it) {
            for (int t = 0; t < 37; ++t) {
                const float cs = p_sk[0][t] + p_sk[1][t] + p_sk[2][t] + p_sk[3][t];
                const float sc = static_cast<float>(ru[t]) / cs;
                for (int z = 0; z < 4; ++z) {
                    p_sk[z][t] *= sc;
                }
            }
            for (int z = 0; z < 4; ++z) {
                float rs = 0.0F;
                for (int t = 0; t < 37; ++t) {
                    rs += p_sk[z][t];
                }
                const float sc = static_cast<float>(rc[z]) / rs;
                for (int t = 0; t < 37; ++t) {
                    p_sk[z][t] *= sc;
                }
            }
        }
        float b1_zt[4][37];
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                b1_zt[z][t] = p_sk[z][t] / static_cast<float>(ru[t]);
            }
        }
        float q[4][37];
        belief_detail::sinkhorn_6_4x37(ru, rc, b1_zt, q);
        float max_fp_err = 0.0F;
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                max_fp_err = std::max(max_fp_err, std::fabs(q[z][t] - p_sk[z][t]));
            }
        }
        if (max_fp_err > 1.0e-4F) {
            std::fprintf(stderr, "FAIL[26b]: Sinkhorn fixed-point err=%.3e\n", max_fp_err);
            return false;
        }
        // Remove a 13-tile constructive Riichi hand from zone 0 and verify 12-iter convergence.
        int ru2[37];
        std::memcpy(ru2, ru, sizeof(ru2));
        int left = 13;
        for (int t = 0; t < 37 && left > 0; ++t) {
            const int take = std::min(left, std::min(ru2[t], 2));
            ru2[t] -= take;
            left -= take;
        }
        const int rc2[4] = {0, 13, 13, 59};
        float q2[4][37];
        belief_detail::sinkhorn_6_4x37(ru2, rc2, b1_zt, q2);
        float max_col_err = 0.0F;
        float max_row_err = 0.0F;
        for (int t = 0; t < 37; ++t) {
            const float cs = q2[0][t] + q2[1][t] + q2[2][t] + q2[3][t];
            max_col_err = std::max(max_col_err, std::fabs(cs - static_cast<float>(ru2[t])));
        }
        for (int z = 0; z < 4; ++z) {
            float rs = 0.0F;
            for (int t = 0; t < 37; ++t) {
                rs += q2[z][t];
            }
            max_row_err = std::max(max_row_err, std::fabs(rs - static_cast<float>(rc2[z])));
        }
        if (max_col_err >= 5.0e-4F || max_row_err >= 5.0e-4F) {
            std::fprintf(
                stderr,
                "FAIL[26b]: 12-iter Sinkhorn residual col=%.3e row=%.3e\n",
                max_col_err,
                max_row_err
            );
            return false;
        }

        // Verify sample_one_conserved_world_raw preserves gauge-invariant p(z|t) without /rc[z].
        belief_detail::BeliefGameMeta meta_sk{};
        std::memcpy(meta_sk.unseen_37, ru, sizeof(ru));
        std::memcpy(meta_sk.zone_sz, rc, sizeof(rc));
        float b1_flat[4 * 37];
        std::memcpy(b1_flat, b1_zt, sizeof(b1_flat));
        int t_best = 0;
        float best_p0 = -1.0F;
        for (int t = 0; t < 37; ++t) {
            if (ru[t] >= 2 && b1_zt[0][t] > best_p0) {
                best_p0 = b1_zt[0][t];
                t_best = t;
            }
        }
        double emp_z0 = 0.0;
        constexpr int kNSamp = 256;
        for (int kw = 0; kw < kNSamp; ++kw) {
            u8 ws[4][37] = {};
            belief_detail::sample_one_conserved_world_raw(
                meta_sk,
                b1_flat,
                nullptr,
                0x26B777ULL,
                kw,
                false,
                1.0F,
                0.0F,
                ws
            );
            if (!belief_detail::check_world_conserved(ws, ru, rc)) {
                std::fprintf(stderr, "FAIL[26b]: sample_one_conserved_world_raw conservation\n");
                return false;
            }
            emp_z0 += static_cast<double>(ws[0][t_best]);
        }
        const double mean_z0 = emp_z0 / static_cast<double>(kNSamp);
        const double exp_z0 = static_cast<double>(p_sk[0][t_best]);
        if (std::fabs(mean_z0 - exp_z0) > 0.35) {
            std::fprintf(
                stderr,
                "FAIL[26b]: gauge-invariant wb1 empirical drift mean=%.3f exp=%.3f (t=%d)\n",
                mean_z0,
                exp_z0,
                t_best
            );
            return false;
        }

        // Verify repair_riichi_world_swar has zero +ln(2) bias toward 5m (black+red) vs 3s.
        u8 w4_sym[4][37] = {};
        // 1-shanten hand: 123p + 789p + East x2 + 4m 6m (needs 5m=4) + 2s 4s (needs 3s=20) + Haku.
        const int h_sym[13] = {9, 10, 11, 15, 16, 17, 27, 27, 3, 5, 19, 21, 31};
        for (int t : h_sym) {
            ++w4_sym[0][t];
        }
        // Wall holds 2x black 5m (4) + 1x red 5m (34) == 3 copies, AND 3x 3s (20) == 3 copies.
        w4_sym[3][4] = 2U;
        w4_sym[3][34] = 1U;
        w4_sym[3][20] = 3U;
        float b1_sym[4 * 37];
        std::fill_n(b1_sym, 4 * 37, 0.05F);
        b1_sym[4] = 0.20F;
        b1_sym[34] = 0.20F;
        b1_sym[20] = 0.20F;
        const u64 genb0[3] = {0ULL, 0ULL, 0ULL};
        int cnt_5m = 0;
        int cnt_3s = 0;
        for (int kw = 0; kw < 200; ++kw) {
            u8 w4_cur[4][37];
            std::memcpy(w4_cur, w4_sym, sizeof(w4_cur));
            if (!belief_detail::repair_riichi_world_swar(
                    tb,
                    w4_cur,
                    1,
                    genb0,
                    0x26B999ULL,
                    kw,
                    b1_sym,
                    nullptr,
                    1.0F,
                    0.0F
                )) {
                std::fprintf(stderr, "FAIL[26b-5m]: repair_riichi_world_swar failed kw=%d\n", kw);
                return false;
            }
            const int has_5m = static_cast<int>(w4_cur[0][4]) + static_cast<int>(w4_cur[0][34]);
            const int has_3s = static_cast<int>(w4_cur[0][20]);
            cnt_5m += (has_5m > 0) ? 1 : 0;
            cnt_3s += (has_3s > 0) ? 1 : 0;
        }
        if (cnt_5m < 70 || cnt_5m > 130 || cnt_5m + cnt_3s != 200) {
            std::fprintf(
                stderr,
                "FAIL[26b-5m]: +ln(2) 5m bias detected (5m=%d 3s=%d / 200)\n",
                cnt_5m,
                cnt_3s
            );
            return false;
        }
    }

    // Part 26c: Wave-12A constructive tenpai must NOT apply 10x penalty when cf == 0.
    {
        int ru_base[37] = {};
        for (int f = 0; f < 34; ++f) {
            ru_base[f] = 3;
        }
        ru_base[3] = 0;  // Hero holds all 4 copies of 4m -> cf == 0, ryanmen 23m/56m feasible!
        float wb1_u[37];
        std::fill_n(wb1_u, 37, 1.0F);
        float wp[34] = {};
        wp[3] = 0.5F;  // 4m (cf == 0)
        wp[12] = 0.5F;  // 4p (cf == 3)
        int cnt_4m = 0;
        int cnt_ok = 0;
        u64 rng = 0x26C123456789ULL;
        for (int i = 0; i < 300; ++i) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_base, sizeof(ru_loc));
            u8 w_o[37] = {};
            int wf = -1;
            if (belief_detail::sample_constructive_tenpai_hand(
                    &tb,
                    13,
                    0ULL,
                    wb1_u,
                    wp,
                    ru_loc,
                    w_o,
                    rng,
                    wf
                )) {
                ++cnt_ok;
                if (wf == 3) {
                    ++cnt_4m;
                }
            }
        }
        if (cnt_ok < 270 || cnt_4m < 105) {
            std::fprintf(
                stderr,
                "FAIL[26c]: constructive last-copy 4m downweighted (4m=%d / ok=%d)\n",
                cnt_4m,
                cnt_ok
            );
            return false;
        }
    }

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

    std::printf(
        "[TEST 26] Wave-14 fixes: P0-1 pending_winners scrub & bit-exact world_phys_u32, "
        "4-kan claim guard, P1-1/P2-1 gauge-invariant 12-iter Sinkhorn, P1-2 zero +ln(2) 5m bias, "
        "Wave-12A cf==0 constructive tenpai, P1-3 Nagashi & Pao, P2-3 CRN salt invariance, "
        "P2-5 river overflow b1_cd1_u8, and get_hero_riichi_snaps(include_last_disc) OK\n"
    );
    return true;
}

bool test_wave16_lean_conformance_guards() {
    // 1. sinkhorn_6_4x37: 1e-12 floor, finite guards for NaN/+inf, and single-active-row zero w.
    {
        int ru[37] = {};
        for (int t = 0; t < 10; ++t) {
            ru[t] = 2;
        }
        const int rc_single[4] = {0, 0, 0, 20};
        float w_bad[4][37] = {};
        w_bad[3][0] = 0.0F;
        w_bad[3][1] = 1.0e-10F;
        w_bad[3][2] = std::numeric_limits<float>::quiet_NaN();
        w_bad[3][3] = std::numeric_limits<float>::infinity();
        for (int t = 4; t < 10; ++t) {
            w_bad[3][t] = 0.5F;
        }
        float q_out[4][37] = {};
        belief_detail::sinkhorn_6_4x37(ru, rc_single, w_bad, q_out);
        for (int t = 0; t < 10; ++t) {
            if (!std::isfinite(q_out[3][t]) || std::fabs(q_out[3][t] - 2.0F) > 1.0e-4F) {
                std::fprintf(
                    stderr,
                    "FAIL[27-sk]: single-row sinkhorn t=%d got=%.6f (exp 2.0)\n",
                    t,
                    q_out[3][t]
                );
                return false;
            }
        }

        // 2. sample_one_conserved_world_raw with NaN/+inf/1e-10 b1 weights stays conserved.
        belief_detail::BeliefGameMeta meta{};
        for (int t = 0; t < 20; ++t) {
            meta.unseen_37[t] = 2;
        }
        meta.zone_sz[0] = 13;
        meta.zone_sz[1] = 13;
        meta.zone_sz[2] = 0;
        meta.zone_sz[3] = 14;
        float b1_bad[4 * 37];
        for (int i = 0; i < 4 * 37; ++i) {
            b1_bad[i] = 1.0e-10F;
        }
        b1_bad[0] = std::numeric_limits<float>::quiet_NaN();
        b1_bad[1] = std::numeric_limits<float>::infinity();
        b1_bad[37 + 2] = -std::numeric_limits<float>::infinity();
        for (bool is_def : {false, true}) {
            u8 w4[4][37] = {};
            belief_detail::sample_one_conserved_world_raw(
                meta,
                b1_bad,
                nullptr,
                0x16A55ULL,
                is_def ? 1 : 0,
                is_def,
                1.0F / 1.35F,
                0.0F,
                w4
            );
            if (!belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz)) {
                std::fprintf(
                    stderr,
                    "FAIL[27-wb1]: world conservation failed for is_def=%d with non-finite b1\n",
                    is_def ? 1 : 0
                );
                return false;
            }
        }
    }

    // 3. build_belief_game_meta ORs state_genb into gb_3x34_opt so river overflow (>24) survives.
    {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.players.discard_counts[1] = 25;
        for (int i = 0; i < kMaxRiverTiles; ++i) {
            st.players.river[1][i] = river_pack_discard(1, false, false);
            st.round.action_history[0][i] = 1;
            st.round.action_history[1][i] = 1;
            st.round.action_history[2][i] = 0;
        }
        // Overflow discard #25 by seat 1 (opp 0): Haku (face 31).
        st.round.action_history[0][24] = 1;
        st.round.action_history[1][24] = 31;
        st.round.action_history[2][24] = 0;
        st.round.round_step = 25;
        u8 gb_zero[3 * 34] = {};
        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(
            st,
            RuleConfig::tenhou_houou(),
            gb_zero,
            nullptr,
            meta
        );
        if (((meta.genb[0] >> 31U) & 1ULL) == 0ULL) {
            std::fprintf(
                stderr,
                "FAIL[27-genb]: river-overflow discard #25 (face 31) lost when gb_3x34_opt!=null\n"
            );
            return false;
        }
    }

    std::printf(
        "[TEST 27] Wave-16 Lean conformance: sinkhorn 1e-12/isfinite floor, wb1 non-finite "
        "conservation, and build_belief_game_meta state_genb OR under river overflow OK\n"
    );
    return true;
}

bool test_wave18_open_yaku_constructive_tenpai_and_red5_b1(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);
    const Tables& tb = sp.tables();
    const RuleConfig& rules = sp.rules();
    static constexpr i8 kZeroDora[kTileTypes] = {};

    // Part 28a: 10-template open-hand + Dama constructive tenpai across 7 archetypes:
    //   0: mc=1 exposed Yakuhai (Haku Pon, Case 0 guaranteed_yaku)
    //   1: mc=1 open Tanyao (234m Chi)
    //   2: mc=2 Honitsu/Chinitsu (123m Chi + 555m Pon)
    //   3: mc=2 Toitoi (111p Pon + 999s Pon)
    //   4: mc=2 mixed-suit 123m + 567p (HiddenYakuhai / Atodzuke / Ittsuu / Sanshoku)
    //   5: mc=4 naked tanki rc_o=1 (4 Tanyao Chis: 234m + 345p + 456s + 678m)
    //   6: mc=0 concealed Dama (rc_o=13, is_concealed=true, riichi=false)
    struct ArchSpec {
        const char* name = nullptr;
        int n_melds = 0;
        u16 melds[4] = {};
        bool expect_guaranteed = false;
    };

    const ArchSpec archs[7] = {
        {"mc1-yakuhai",
         1,
         {meld_make(kActionPon, 31, 1), kEmptyMeld, kEmptyMeld, kEmptyMeld},
         true},
        {"mc1-tanyao",
         1,
         {meld_make(kActionChiL, 1, 3), kEmptyMeld, kEmptyMeld, kEmptyMeld},
         false},
        {"mc2-flush",
         2,
         {meld_make(kActionChiL, 0, 3), meld_make(kActionPon, 4, 1), kEmptyMeld, kEmptyMeld},
         false},
        {"mc2-toitoi",
         2,
         {meld_make(kActionPon, 9, 1), meld_make(kActionPon, 26, 2), kEmptyMeld, kEmptyMeld},
         false},
        {"mc2-mixed",
         2,
         {meld_make(kActionChiL, 0, 3), meld_make(kActionChiL, 13, 3), kEmptyMeld, kEmptyMeld},
         false},
        {"mc4-tanki",
         4,
         {meld_make(kActionChiL, 1, 3),
          meld_make(kActionChiL, 11, 3),
          meld_make(kActionChiL, 21, 3),
          meld_make(kActionChiL, 5, 3)},
         false},
        {"mc0-dama", 0, {kEmptyMeld, kEmptyMeld, kEmptyMeld, kEmptyMeld}, false},
    };

    const int hero13[13] = {2, 6, 7, 11, 15, 16, 20, 24, 25, 27, 28, 29, 30};
    std::vector<State> arch_states(7);
    std::vector<float> b1_arch(7U * 148U, 0.25F);
    std::vector<float> b2_arch(7U * 102U, 0.0F);
    for (int a = 0; a < 7; ++a) {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st.round.seat_wind[p] = static_cast<i8>(p);
        }
        st.round.dora_indicators[0] = 30;
        for (int t : hero13) {
            ++st.players.hand_with_red[0][t];
            ++st.players.hand[0][to_tile_type(t)];
        }
        st.players.meld_counts[1] = static_cast<i8>(archs[a].n_melds);
        st.players.is_hand_concealed[1] = (archs[a].n_melds == 0);
        for (int mi = 0; mi < archs[a].n_melds; ++mi) {
            st.players.melds[1][mi] = archs[a].melds[mi];
        }
        // Single river discard (8p = face 16) on Opp 0 to actively verify 0% furiten.
        st.players.river[1][0] = river_pack_discard(16, false, false);
        st.players.discard_counts[1] = 1;
        arch_states[static_cast<std::size_t>(a)] = st;

        // NWM B2 row summing to 1.0F on Opp 0 so every world exercises constructive tenpai.
        float* b2_row0 = b2_arch.data() + static_cast<std::size_t>(a) * 102U;
        for (int f = 0; f < 34; ++f) {
            b2_row0[f] = 1.0F / 34.0F;
        }
    }

    constexpr int K_arch = 64;
    int total_checked = 0;
    for (int a = 0; a < 7; ++a) {
        const State& st = arch_states[static_cast<std::size_t>(a)];
        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
        if (meta.opp_yaku[0].guaranteed_yaku != archs[a].expect_guaranteed) {
            std::fprintf(
                stderr,
                "FAIL[28a-%s]: guaranteed_yaku=%d expected=%d\n",
                archs[a].name,
                meta.opp_yaku[0].guaranteed_yaku ? 1 : 0,
                archs[a].expect_guaranteed ? 1 : 0
            );
            return false;
        }
        const float* b1_g = b1_arch.data() + static_cast<std::size_t>(a) * 148U;
        const float* b2_g = b2_arch.data() + static_cast<std::size_t>(a) * 102U;
        for (int kw = 0; kw < K_arch; ++kw) {
            u8 w4[4][37] = {};
            i8 sw3[3] = {-1, -1, -1};
            belief_detail::sample_one_conserved_world_raw(
                meta,
                b1_g,
                b2_g,
                0x28A0001ULL + static_cast<u64>(a) * 97ULL,
                kw,
                false,
                1.0F,
                0.0F,
                w4,
                sw3,
                &tb,
                true,
                true,
                &st,
                &rules
            );
            if (!belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz)) {
                std::fprintf(stderr, "FAIL[28a-%s]: conservation kw=%d\n", archs[a].name, kw);
                return false;
            }
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w4[0]);
            if (cw == 0ULL) {
                std::fprintf(stderr, "FAIL[28a-%s]: not tenpai kw=%d\n", archs[a].name, kw);
                return false;
            }
            if ((cw & meta.genb[0]) != 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[28a-%s]: furiten wait cw=0x%llx genb=0x%llx kw=%d\n",
                    archs[a].name,
                    static_cast<unsigned long long>(cw),
                    static_cast<unsigned long long>(meta.genb[0]),
                    kw
                );
                return false;
            }
            i8 h37[kTileTypesWithRed] = {};
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h37[t] = static_cast<i8>(w4[0][t]);
            }
            bool has_legal_yaku = false;
            for (u64 wm = cw; wm != 0ULL; wm &= wm - 1ULL) {
                const int wf = std::countr_zero(wm);
                if (belief_detail::eval_seat_yaku(tb, rules, st, 1, h37, wf, true, kZeroDora)
                        .has_yaku) {
                    has_legal_yaku = true;
                    break;
                }
            }
            if (!has_legal_yaku) {
                std::fprintf(
                    stderr,
                    "FAIL[28a-%s]: no legal MahCu yaku kw=%d\n",
                    archs[a].name,
                    kw
                );
                return false;
            }
            ++total_checked;
        }
    }

    // Batch API end-to-end check on all 7 archetypes with constructive_tenpai=true & b2_is_nwm=true.
    {
        SampleWorldsBatchOpts opts_b{};
        opts_b.seed = 0x28B0001ULL;
        opts_b.defensive_count = 0;
        opts_b.constructive_tenpai = true;
        opts_b.b2_is_nwm = true;
        const SampleWorldsBatchResult res_b = sample_conserved_worlds_b1_b2_batch(
            sp,
            arch_states.data(),
            7,
            b1_arch.data(),
            b2_arch.data(),
            16,
            opts_b
        );
        for (int g = 0; g < 7; ++g) {
            int exp_u[37];
            int exp_z[4];
            for (int t = 0; t < 37; ++t) {
                exp_u[t] = res_b.unseen_37.ptr[g * 37 + t];
            }
            for (int z = 0; z < 4; ++z) {
                exp_z[z] = res_b.zone_sz.ptr[g * 4 + z];
            }
            for (int k = 0; k < 16; ++k) {
                u8 w4[4][37];
                std::memcpy(
                    w4,
                    res_b.worlds_4x37.ptr + static_cast<std::size_t>(g * 16 + k) * 148U,
                    148U
                );
                if (!belief_detail::check_world_conserved(w4, exp_u, exp_z) ||
                    belief_detail::seat_tenpai_mask(tb, w4[0]) == 0ULL) {
                    std::fprintf(stderr, "FAIL[28a-batch]: g=%d k=%d\n", g, k);
                    return false;
                }
            }
        }
    }

    // Part 28b: Red-5 wb1_o[rf] weighting test (both loc_take_f in constructive tenpai AND take_f).
    int con_red5_hits = 0;
    int con_5m_hands = 0;
    {
        int ru_base[37] = {};
        for (int f = 0; f < 34; ++f) {
            ru_base[f] = 3;
        }
        ru_base[4] = 3;
        ru_base[34] = 1;
        ru_base[13] = 3;
        ru_base[35] = 1;
        ru_base[22] = 3;
        ru_base[36] = 1;
        float wb1_r[37];
        std::fill_n(wb1_r, 37, 1.0F);
        wb1_r[34] = 100.0F;  // 100x higher B1 weight on red 5m than black 5m.
        float wp_u[34];
        std::fill_n(wp_u, 34, 1.0F / 34.0F);
        belief_detail::ConstructiveFilter flt_5m{};
        flt_5m.forced_cnt[3] = 1U;
        flt_5m.forced_cnt[4] = 1U;
        flt_5m.forced_cnt[5] = 1U;
        u64 rng = 0x28C12345ULL;
        for (int i = 0; i < 200; ++i) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_base, sizeof(ru_loc));
            u8 w_o[37] = {};
            int wf = -1;
            if (belief_detail::sample_constructive_tenpai_hand(
                    &tb,
                    13,
                    0ULL,
                    wb1_r,
                    wp_u,
                    ru_loc,
                    w_o,
                    rng,
                    wf,
                    flt_5m
                )) {
                if (w_o[4] + w_o[34] > 0U) {
                    ++con_5m_hands;
                    if (w_o[34] > 0U) {
                        ++con_red5_hits;
                    }
                }
            }
        }
        if (con_5m_hands < 180 || con_red5_hits * 10 < con_5m_hands * 8) {
            std::fprintf(
                stderr,
                "FAIL[28b-con]: red 5m B1 weighting too weak (%d/%d)\n",
                con_red5_hits,
                con_5m_hands
            );
            return false;
        }
    }
    int raw_red5_hits = 0;
    {
        belief_detail::BeliefGameMeta meta_r5{};
        meta_r5.unseen_37[4] = 3;
        meta_r5.unseen_37[34] = 1;
        meta_r5.unseen_37[0] = 4;
        meta_r5.zone_sz[0] = 1;
        meta_r5.zone_sz[1] = 0;
        meta_r5.zone_sz[2] = 0;
        meta_r5.zone_sz[3] = 7;
        meta_r5.riichi_mask = 1;
        float b1_r5[4 * 37];
        std::fill_n(b1_r5, 4 * 37, 0.01F);
        b1_r5[34] = 1.0F;  // 100x higher than b1_r5[4] = 0.01F.
        float b2_r5[3 * 34] = {};
        b2_r5[4] = 1.0F;
        for (int kw = 0; kw < 200; ++kw) {
            u8 w4[4][37] = {};
            belief_detail::sample_one_conserved_world_raw(
                meta_r5,
                b1_r5,
                b2_r5,
                0x28D777ULL,
                kw,
                false,
                1.0F,
                0.0F,
                w4,
                nullptr,
                &tb,
                false,
                true
            );
            if (!belief_detail::check_world_conserved(w4, meta_r5.unseen_37, meta_r5.zone_sz)) {
                std::fprintf(stderr, "FAIL[28b-raw]: conservation kw=%d\n", kw);
                return false;
            }
            if (w4[0][34] == 1U) {
                ++raw_red5_hits;
            }
        }
        if (raw_red5_hits < 170) {
            std::fprintf(
                stderr,
                "FAIL[28b-raw]: take_f red 5m B1 weighting too weak (%d/200)\n",
                raw_red5_hits
            );
            return false;
        }
    }

    // Part 28c: 0-byte legacy parity when constructive_tenpai == false.
    {
        for (int a = 0; a < 7; ++a) {
            const State& st = arch_states[static_cast<std::size_t>(a)];
            belief_detail::BeliefGameMeta meta{};
            belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
            const float* b2_g = b2_arch.data() + static_cast<std::size_t>(a) * 102U;
            for (int kw = 0; kw < 16; ++kw) {
                u8 w_null[4][37] = {};
                u8 w_root[4][37] = {};
                belief_detail::sample_one_conserved_world_raw(
                    meta,
                    nullptr,
                    b2_g,
                    0x28E555ULL + static_cast<u64>(a),
                    kw,
                    false,
                    1.0F,
                    0.0F,
                    w_null,
                    nullptr,
                    &tb,
                    false,
                    false,
                    nullptr,
                    nullptr
                );
                belief_detail::sample_one_conserved_world_raw(
                    meta,
                    nullptr,
                    b2_g,
                    0x28E555ULL + static_cast<u64>(a),
                    kw,
                    false,
                    1.0F,
                    0.0F,
                    w_root,
                    nullptr,
                    &tb,
                    false,
                    false,
                    &st,
                    &rules
                );
                if (std::memcmp(w_null, w_root, sizeof(w_null)) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[28c]: constructive_tenpai=false parity drift arch=%d kw=%d\n",
                        a,
                        kw
                    );
                    return false;
                }
            }
        }
    }

    // Part 28d: Wave-21A / Wave-22B regression coverage for km == 3 (rc_o == 10) in T9
    // Sanshoku-Chi and T10 Sanshoku-Pon, OpenTplBuilder 64-entry capacity, pow_b1 underflow
    // re-flooring, and standalone verify_yaku guard.
    {
        float wb1_u[37];
        std::fill_n(wb1_u, 37, 1.0F);
        float wp_u[34];
        std::fill_n(wp_u, 34, 1.0F / 34.0F);

        // 28d-sanshoku-chi-km3: South seat, East round, exposed Pon(5m) (open_chow_mask == 0,
        // guaranteed_yaku == false), rc_o == 10, unseen supply 123m 123p 12s 6p6p (+ 3s).
        State st_chi{};
        reset_state(st_chi);
        st_chi.current_player = 0;
        st_chi.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st_chi.round.seat_wind[p] = static_cast<i8>(p);
        }
        st_chi.players.meld_counts[1] = 1;
        st_chi.players.is_hand_concealed[1] = false;
        st_chi.players.melds[1][0] = meld_make(kActionPon, 4, 1);
        belief_detail::BeliefGameMeta meta_chi{};
        belief_detail::build_belief_game_meta(st_chi, rules, nullptr, nullptr, meta_chi);
        const belief_detail::OpenYakuMeta& oy_chi = meta_chi.opp_yaku[0];
        if (oy_chi.open_chow_mask != 0U || oy_chi.guaranteed_yaku) {
            std::fprintf(
                stderr,
                "FAIL[28d-sanshoku-chi-km3]: unexpected open_chow_mask=0x%x guaranteed=%d\n",
                oy_chi.open_chow_mask,
                oy_chi.guaranteed_yaku ? 1 : 0
            );
            return false;
        }

        // Verify OpenTplBuilder retains >32 candidates (up to 64) without truncating T9/T10.
        int ru_full[37] = {};
        for (int f = 0; f < 34; ++f) {
            ru_full[f] = 3;
        }
        belief_detail::OpenTplBuilder b_cap{};
        if (!belief_detail::init_open_tpl_builder(b_cap, 10, 0ULL, wb1_u, wp_u, ru_full)) {
            std::fprintf(stderr, "FAIL[28d-cap]: init_open_tpl_builder failed\n");
            return false;
        }
        belief_detail::add_open_mask_cands(b_cap, oy_chi);
        belief_detail::add_open_yakuhai_cands(b_cap, oy_chi);
        belief_detail::add_open_ittsuu_and_sanshoku_chi_cands(b_cap, oy_chi);
        belief_detail::add_open_sanshoku_pon_cands(b_cap, oy_chi);
        if (b_cap.n_cands <= 32 || b_cap.n_cands > belief_detail::OpenTplBuilder::kMaxCands) {
            std::fprintf(
                stderr,
                "FAIL[28d-cap]: expected >32 and <=%d cands, got %d\n",
                belief_detail::OpenTplBuilder::kMaxCands,
                b_cap.n_cands
            );
            return false;
        }

        for (int mode = 0; mode < 2; ++mode) {
            int ru_init[37] = {};
            ru_init[0] = 1;
            ru_init[1] = 1;
            ru_init[2] = 1;
            ru_init[9] = 1;
            ru_init[10] = 1;
            ru_init[11] = 1;
            ru_init[18] = 1;
            ru_init[19] = 1;
            ru_init[20] = (mode == 0) ? 1 : 0;  // mode 0: +3s (complete/atodzuke); mode 1: 3s wait
            ru_init[14] = 2;  // 6p6p
            for (int tr = 0; tr < 16; ++tr) {
                int ru_loc[37];
                std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
                u8 w_o[37] = {};
                int out_wf = -1;
                u64 rng = 0x28D1000ULL + static_cast<u64>(mode) * 100ULL + static_cast<u64>(tr);
                if (!belief_detail::sample_open_yaku_constructive_tenpai(
                        &tb,
                        st_chi,
                        rules,
                        1,
                        oy_chi,
                        10,
                        0ULL,
                        wb1_u,
                        wp_u,
                        ru_loc,
                        w_o,
                        rng,
                        out_wf
                    )) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-chi-km3]: sampler failed mode=%d tr=%d\n",
                        mode,
                        tr
                    );
                    return false;
                }
                int tot_w = 0;
                for (int t = 0; t < 37; ++t) {
                    if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                        std::fprintf(
                            stderr,
                            "FAIL[28d-sanshoku-chi-km3]: conservation mode=%d tr=%d t=%d\n",
                            mode,
                            tr,
                            t
                        );
                        return false;
                    }
                    tot_w += static_cast<int>(w_o[t]);
                }
                const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
                if (tot_w != 10 || out_wf < 0 || out_wf >= 34 ||
                    ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL ||
                    (mode == 1 && out_wf != 20)) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-chi-km3]: invalid tenpai mode=%d tr=%d tot=%d wf=%d "
                        "cw=0x%llx\n",
                        mode,
                        tr,
                        tot_w,
                        out_wf,
                        static_cast<unsigned long long>(cw)
                    );
                    return false;
                }
                i8 h37[kTileTypesWithRed] = {};
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    h37[t] = static_cast<i8>(w_o[t]);
                }
                mahcu::YakuBreakdown bd{};
                const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                    tb,
                    h37,
                    st_chi.players.melds[1],
                    st_chi.players.meld_counts[1],
                    out_wf,
                    false,
                    true,
                    0,
                    1,
                    kZeroDora,
                    rules.use_red_fives,
                    &bd,
                    rules.enable_single_double_yakuman
                );
                if (!yv.has_yaku || bd.yaku[mahcu::kYakuMixedTripleChis] == 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-chi-km3]: missing Sanshoku-Doujun mode=%d tr=%d "
                        "has_yaku=%d\n",
                        mode,
                        tr,
                        yv.has_yaku ? 1 : 0
                    );
                    return false;
                }
            }
        }

        // 28d-sanshoku-pon-km3: South seat, East round, exposed Chi(456m) (open_pung_mask == 0,
        // guaranteed_yaku == false), rc_o == 10, unseen supply 111m 111p 11s 5p5p (+ 1s).
        State st_pon{};
        reset_state(st_pon);
        st_pon.current_player = 0;
        st_pon.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st_pon.round.seat_wind[p] = static_cast<i8>(p);
        }
        st_pon.players.meld_counts[1] = 1;
        st_pon.players.is_hand_concealed[1] = false;
        st_pon.players.melds[1][0] = meld_make(kActionChiL, 3, 3);
        belief_detail::BeliefGameMeta meta_pon{};
        belief_detail::build_belief_game_meta(st_pon, rules, nullptr, nullptr, meta_pon);
        const belief_detail::OpenYakuMeta& oy_pon = meta_pon.opp_yaku[0];
        if (oy_pon.open_pung_mask != 0U || oy_pon.guaranteed_yaku) {
            std::fprintf(
                stderr,
                "FAIL[28d-sanshoku-pon-km3]: unexpected open_pung_mask=0x%x guaranteed=%d\n",
                oy_pon.open_pung_mask,
                oy_pon.guaranteed_yaku ? 1 : 0
            );
            return false;
        }

        for (int mode = 0; mode < 2; ++mode) {
            int ru_init[37] = {};
            ru_init[0] = 3;  // 111m
            ru_init[9] = 3;  // 111p
            ru_init[18] = (mode == 0) ? 3 : 2;  // mode 0: 11s+1s; mode 1: 11s (atodzuke wait 1s)
            ru_init[13] = 2;  // 5p5p
            for (int tr = 0; tr < 16; ++tr) {
                int ru_loc[37];
                std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
                u8 w_o[37] = {};
                int out_wf = -1;
                u64 rng = 0x28D2000ULL + static_cast<u64>(mode) * 100ULL + static_cast<u64>(tr);
                if (!belief_detail::sample_open_yaku_constructive_tenpai(
                        &tb,
                        st_pon,
                        rules,
                        1,
                        oy_pon,
                        10,
                        0ULL,
                        wb1_u,
                        wp_u,
                        ru_loc,
                        w_o,
                        rng,
                        out_wf
                    )) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-pon-km3]: sampler failed mode=%d tr=%d\n",
                        mode,
                        tr
                    );
                    return false;
                }
                int tot_w = 0;
                for (int t = 0; t < 37; ++t) {
                    if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                        std::fprintf(
                            stderr,
                            "FAIL[28d-sanshoku-pon-km3]: conservation mode=%d tr=%d t=%d\n",
                            mode,
                            tr,
                            t
                        );
                        return false;
                    }
                    tot_w += static_cast<int>(w_o[t]);
                }
                const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
                if (tot_w != 10 || out_wf < 0 || out_wf >= 34 ||
                    ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL ||
                    (mode == 1 && out_wf != 18)) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-pon-km3]: invalid tenpai mode=%d tr=%d tot=%d wf=%d "
                        "cw=0x%llx\n",
                        mode,
                        tr,
                        tot_w,
                        out_wf,
                        static_cast<unsigned long long>(cw)
                    );
                    return false;
                }
                i8 h37[kTileTypesWithRed] = {};
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    h37[t] = static_cast<i8>(w_o[t]);
                }
                mahcu::YakuBreakdown bd{};
                const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                    tb,
                    h37,
                    st_pon.players.melds[1],
                    st_pon.players.meld_counts[1],
                    out_wf,
                    false,
                    true,
                    0,
                    1,
                    kZeroDora,
                    rules.use_red_fives,
                    &bd,
                    rules.enable_single_double_yakuman
                );
                if (!yv.has_yaku || bd.yaku[mahcu::kYakuTriplePons] == 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL[28d-sanshoku-pon-km3]: missing Sanshoku-Doukou mode=%d tr=%d "
                        "has_yaku=%d\n",
                        mode,
                        tr,
                        yv.has_yaku ? 1 : 0
                    );
                    return false;
                }
            }
        }

        // Verify pow_b1 underflow re-flooring (def_inv_t=4.0F with b1=1e-12F) stays conserved.
        belief_detail::BeliefGameMeta meta_pow{};
        for (int t = 0; t < 20; ++t) {
            meta_pow.unseen_37[t] = 2;
        }
        meta_pow.zone_sz[0] = 13;
        meta_pow.zone_sz[1] = 13;
        meta_pow.zone_sz[2] = 0;
        meta_pow.zone_sz[3] = 14;
        float b1_tiny[4 * 37];
        std::fill_n(b1_tiny, 4 * 37, 1.0e-12F);
        u8 w4_pow[4][37] = {};
        belief_detail::sample_one_conserved_world_raw(
            meta_pow,
            b1_tiny,
            nullptr,
            0x28D3000ULL,
            0,
            true,
            4.0F,
            0.0F,
            w4_pow
        );
        if (!belief_detail::check_world_conserved(w4_pow, meta_pow.unseen_37, meta_pow.zone_sz)) {
            std::fprintf(stderr, "FAIL[28d-pow]: conservation failed under pow_b1 underflow\n");
            return false;
        }

        // Verify standalone verify_yaku=true with root_opt=nullptr still enforces wf in cw.
        u64 rng_vy = 0x28D4000ULL;
        for (int tr = 0; tr < 16; ++tr) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_full, sizeof(ru_loc));
            u8 w_o[37] = {};
            int out_wf = -1;
            if (!belief_detail::sample_constructive_tenpai_hand(
                    &tb,
                    13,
                    0ULL,
                    wb1_u,
                    wp_u,
                    ru_loc,
                    w_o,
                    rng_vy,
                    out_wf,
                    belief_detail::ConstructiveFilter{},
                    nullptr,
                    nullptr,
                    -1,
                    true
                )) {
                std::fprintf(
                    stderr,
                    "FAIL[28d-vy]: standalone verify_yaku=true failed tr=%d\n",
                    tr
                );
                return false;
            }
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
            if (out_wf < 0 || out_wf >= 34 || ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[28d-vy]: out_wf=%d not in cw=0x%llx tr=%d\n",
                    out_wf,
                    static_cast<unsigned long long>(cw),
                    tr
                );
                return false;
            }
        }
    }

    // Part 28e: Wave-24 lossless speed kernels:
    //   1. sinkhorn_6_4x37 early-exit when rc[0..2] == 0 (and rc == 0) gives exact wall allocation
    //      & zero NaN even under adversarial weights.
    //   2. Hoisted per-root b2_cal / log_b1 + constructed_mask fast-skip produces 0-byte bit-exact
    //      identical worlds (memcmp == 0) vs unhoisted reference across all regimes (is_def=false/
    //      true, NWM/logit-bias, constructive=true/false, multi-seat ru_dirty, and dp==1 repair).
    int parity_worlds_checked = 0;
    int non_riichi_cmask_hits = 0;
    {
        int ru_w[37] = {};
        int tot_w = 0;
        for (int t = 0; t < 34; ++t) {
            ru_w[t] = (t % 5);
            tot_w += ru_w[t];
        }
        ru_w[34] = 1;
        ru_w[35] = 0;
        ru_w[36] = 1;
        tot_w += 2;
        const int rc_wall[4] = {0, 0, 0, tot_w};
        float w_adv[4][37] = {};
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                w_adv[z][t] = 0.25F;
            }
        }
        w_adv[3][0] = 0.0F;
        w_adv[3][1] = std::numeric_limits<float>::quiet_NaN();
        w_adv[3][2] = std::numeric_limits<float>::infinity();
        w_adv[3][3] = -std::numeric_limits<float>::infinity();
        w_adv[3][4] = -1.0F;
        w_adv[3][34] = 1.0e-20F;
        float q_wall[4][37] = {};
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                q_wall[z][t] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        belief_detail::sinkhorn_6_4x37(ru_w, rc_wall, w_adv, q_wall);
        float wall_rsum = 0.0F;
        for (int t = 0; t < 37; ++t) {
            float csum = 0.0F;
            for (int z = 0; z < 4; ++z) {
                if (!std::isfinite(q_wall[z][t])) {
                    std::fprintf(stderr, "FAIL[28e-sk]: non-finite q[%d][%d]\n", z, t);
                    return false;
                }
                if (z < 3 && q_wall[z][t] != 0.0F) {
                    std::fprintf(
                        stderr,
                        "FAIL[28e-sk]: expected q[%d][%d]==0, got %.6f\n",
                        z,
                        t,
                        q_wall[z][t]
                    );
                    return false;
                }
                csum += q_wall[z][t];
            }
            const float exp_t = static_cast<float>(ru_w[t]);
            if (q_wall[3][t] != exp_t || csum != exp_t) {
                std::fprintf(
                    stderr,
                    "FAIL[28e-sk]: wall alloc mismatch t=%d q3=%.6f csum=%.6f exp=%.6f\n",
                    t,
                    q_wall[3][t],
                    csum,
                    exp_t
                );
                return false;
            }
            wall_rsum += q_wall[3][t];
        }
        if (wall_rsum != static_cast<float>(rc_wall[3])) {
            std::fprintf(stderr, "FAIL[28e-sk]: wall row sum=%.6f exp=%d\n", wall_rsum, rc_wall[3]);
            return false;
        }

        const int rc_zero[4] = {0, 0, 0, 0};
        float q_zero[4][37] = {};
        q_zero[3][1] = std::numeric_limits<float>::quiet_NaN();
        belief_detail::sinkhorn_6_4x37(ru_w, rc_zero, w_adv, q_zero);
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                if (!std::isfinite(q_zero[z][t]) || q_zero[z][t] != 0.0F) {
                    std::fprintf(stderr, "FAIL[28e-sk-zero]: expected 0 at (%d,%d)\n", z, t);
                    return false;
                }
            }
        }

        belief_detail::BeliefGameMeta meta_wall{};
        std::memcpy(meta_wall.unseen_37, ru_w, sizeof(ru_w));
        meta_wall.zone_sz[3] = tot_w;
        u8 w4_wall[4][37] = {};
        belief_detail::sample_one_conserved_world_raw(
            meta_wall,
            nullptr,
            nullptr,
            0x28E1001ULL,
            0,
            false,
            1.0F,
            0.0F,
            w4_wall
        );
        for (int t = 0; t < 37; ++t) {
            if (w4_wall[0][t] != 0U || w4_wall[1][t] != 0U || w4_wall[2][t] != 0U ||
                static_cast<int>(w4_wall[3][t]) != ru_w[t]) {
                std::fprintf(stderr, "FAIL[28e-raw-wall]: mismatch t=%d\n", t);
                return false;
            }
        }

        // Build 8 states (7 archetypes + 1 mixed Riichi + 2 open non-Riichi seats) with
        // non-uniform B1 (including distinct red-5 vs black-5 weights) and active B2 on all 3 opps.
        std::vector<State> parity_states = arch_states;
        State st_mix = arch_states[1];
        st_mix.players.riichi[2] = true;
        st_mix.players.is_hand_concealed[2] = true;
        st_mix.players.river[2][0] = river_pack_discard(27, false, true);
        st_mix.players.discard_counts[2] = 1;
        st_mix.players.meld_counts[3] = 2;
        st_mix.players.is_hand_concealed[3] = false;
        st_mix.players.melds[3][0] = meld_make(kActionChiL, 9, 3);
        st_mix.players.melds[3][1] = meld_make(kActionChiL, 23, 3);
        st_mix.players.river[3][0] = river_pack_discard(33, false, false);
        st_mix.players.discard_counts[3] = 1;
        parity_states.push_back(st_mix);

        float b1_var[4 * 37] = {};
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                b1_var[z * 37 + t] = 0.05F + 0.02F * static_cast<float>((z * 11 + t * 7 + 3) % 19);
            }
            b1_var[z * 37 + 34] = 0.72F + 0.05F * static_cast<float>(z);
            b1_var[z * 37 + 35] = 0.11F + 0.04F * static_cast<float>(z);
            b1_var[z * 37 + 36] = 0.53F + 0.03F * static_cast<float>(z);
        }
        float b2_nwm_var[3 * 34] = {};
        float b2_leg_var[3 * 34] = {};
        for (int o = 0; o < 3; ++o) {
            float s = 0.0F;
            for (int f = 0; f < 34; ++f) {
                const float v = 0.05F + 0.03F * static_cast<float>((o * 13 + f * 5 + 1) % 17);
                b2_nwm_var[o * 34 + f] = v;
                b2_leg_var[o * 34 + f] = std::min(0.85F, v * 0.9F);
                s += v;
            }
            const float target_mass = (o == 0) ? 0.98F : ((o == 1) ? 0.65F : 0.80F);
            for (int f = 0; f < 34; ++f) {
                b2_nwm_var[o * 34 + f] *= (target_mass / s);
            }
        }

        struct ParityRegime {
            bool is_def = false;
            float def_inv_t = 1.0F;
            bool b2_is_nwm = true;
            float bias = 0.0F;
            bool constructive = true;
        };

        const ParityRegime regimes[4] = {
            {false, 1.0F, true, 0.0F, true},
            {false, 1.0F, false, -1.25F, true},
            {true, 1.0F / 1.35F, true, 0.0F, true},
            {false, 1.0F, false, -0.85F, false},
        };

        for (std::size_t si = 0U; si < parity_states.size(); ++si) {
            const State& st = parity_states[si];
            belief_detail::BeliefGameMeta meta_ref{};
            belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta_ref);
            if (meta_ref.has_hoisted_b2_cal || meta_ref.has_hoisted_log_b1) {
                std::fprintf(stderr, "FAIL[28e-meta]: bare meta unexpectedly hoisted\n");
                return false;
            }
            for (int ri = 0; ri < 4; ++ri) {
                const ParityRegime& reg = regimes[ri];
                const float* b2_ptr = reg.b2_is_nwm ? b2_nwm_var : b2_leg_var;
                belief_detail::BeliefGameMeta meta_fast = meta_ref;
                belief_detail::hoist_belief_game_meta_caches(
                    meta_fast,
                    b1_var,
                    b2_ptr,
                    reg.bias,
                    reg.b2_is_nwm
                );
                if (!meta_fast.has_hoisted_b2_cal || !meta_fast.has_hoisted_log_b1) {
                    std::fprintf(stderr, "FAIL[28e-hoist]: hoist flags not set\n");
                    return false;
                }
                const u64 seed =
                    0x28E2000ULL + static_cast<u64>(si) * 131ULL + static_cast<u64>(ri) * 17ULL;
                const u8 rmask_u8 = static_cast<u8>(meta_fast.riichi_mask & 7);
                for (int kw = 0; kw < 8; ++kw) {
                    u8 w_ref[4][37] = {};
                    i8 sw_ref[3] = {-1, -1, -1};
                    belief_detail::sample_one_conserved_world_raw(
                        meta_ref,
                        b1_var,
                        b2_ptr,
                        seed,
                        kw,
                        reg.is_def,
                        reg.def_inv_t,
                        reg.bias,
                        w_ref,
                        sw_ref,
                        &tb,
                        reg.constructive,
                        reg.b2_is_nwm,
                        &st,
                        &rules
                    );
                    const bool valid_ref = belief_detail::repair_riichi_world_swar(
                        tb,
                        w_ref,
                        meta_ref.riichi_mask,
                        meta_ref.genb,
                        seed,
                        kw,
                        b1_var,
                        b2_ptr,
                        0.35F,
                        0.65F,
                        reg.bias,
                        reg.b2_is_nwm
                    );
                    belief_detail::refine_non_riichi_shanten_swar(
                        tb,
                        w_ref,
                        meta_ref,
                        b1_var,
                        b2_ptr,
                        seed,
                        kw,
                        reg.is_def,
                        reg.bias,
                        &st,
                        &rules,
                        reg.b2_is_nwm,
                        0U
                    );

                    u8 w_fast[4][37] = {};
                    i8 sw_fast[3] = {-1, -1, -1};
                    u8 cmask = 0U;
                    belief_detail::sample_one_conserved_world_raw(
                        meta_fast,
                        b1_var,
                        b2_ptr,
                        seed,
                        kw,
                        reg.is_def,
                        reg.def_inv_t,
                        reg.bias,
                        w_fast,
                        sw_fast,
                        &tb,
                        reg.constructive,
                        reg.b2_is_nwm,
                        &st,
                        &rules,
                        &cmask
                    );
                    const bool all_r_con = (rmask_u8 == 0U) || ((cmask & rmask_u8) == rmask_u8);
                    bool valid_fast = true;
                    if (!all_r_con) {
                        u8 mutated_mask = 0U;
                        valid_fast = belief_detail::repair_riichi_world_swar(
                            tb,
                            w_fast,
                            meta_fast.riichi_mask,
                            meta_fast.genb,
                            seed,
                            kw,
                            b1_var,
                            b2_ptr,
                            0.35F,
                            0.65F,
                            reg.bias,
                            reg.b2_is_nwm,
                            &mutated_mask
                        );
                        cmask &= static_cast<u8>(~mutated_mask);
                    }
                    if ((cmask & static_cast<u8>(~rmask_u8 & 7U)) != 0U) {
                        ++non_riichi_cmask_hits;
                    }
                    belief_detail::refine_non_riichi_shanten_swar(
                        tb,
                        w_fast,
                        meta_fast,
                        b1_var,
                        b2_ptr,
                        seed,
                        kw,
                        reg.is_def,
                        reg.bias,
                        &st,
                        &rules,
                        reg.b2_is_nwm,
                        cmask
                    );
                    if (valid_ref != valid_fast || std::memcmp(w_ref, w_fast, sizeof(w_ref)) != 0 ||
                        std::memcmp(sw_ref, sw_fast, sizeof(sw_ref)) != 0 ||
                        !belief_detail::check_world_conserved(
                            w_fast,
                            meta_fast.unseen_37,
                            meta_fast.zone_sz
                        )) {
                        std::fprintf(
                            stderr,
                            "FAIL[28e-parity]: 0-byte mismatch si=%zu ri=%d kw=%d "
                            "valid=(%d,%d) cmask=0x%x\n",
                            si,
                            ri,
                            kw,
                            valid_ref ? 1 : 0,
                            valid_fast ? 1 : 0,
                            static_cast<unsigned>(cmask)
                        );
                        return false;
                    }
                    ++parity_worlds_checked;
                }
            }
        }
        if (non_riichi_cmask_hits <= 0) {
            std::fprintf(stderr, "FAIL[28e-cmask]: non-Riichi constructed_mask never fired\n");
            return false;
        }

        // Verify repair_riichi_world_swar reports dp==1 non-Riichi opponent mutation so
        // constructed_mask clears any touched opponent before refine_non_riichi_shanten_swar.
        u8 w_dp1[4][37] = {};
        for (int f = 0; f < 9; ++f) {
            w_dp1[0][f] = 1U;
        }
        w_dp1[0][9] = 2U;
        w_dp1[0][12] = 1U;
        w_dp1[0][24] = 1U;  // 1-shanten: 123m 456m 789m 11p 4p 7s
        w_dp1[1][12] = 1U;  // donor 4p in non-Riichi seat 1
        w_dp1[1][28] = 3U;
        w_dp1[1][29] = 3U;
        w_dp1[1][30] = 3U;
        w_dp1[1][31] = 3U;
        w_dp1[3][27] = 1U;  // wall holds only useless East so dp==0 cannot reach tenpai
        const u64 zero_gb[3] = {0ULL, 0ULL, 0ULL};
        u8 dp1_mutated = 0U;
        if (!belief_detail::repair_riichi_world_swar(
                tb,
                w_dp1,
                1,
                zero_gb,
                0x28E3000ULL,
                0,
                nullptr,
                nullptr,
                0.35F,
                0.65F,
                0.0F,
                false,
                &dp1_mutated
            ) ||
            (dp1_mutated & (1U << 1U)) == 0U) {
            std::fprintf(
                stderr,
                "FAIL[28e-dp1]: expected dp==1 repair to flag seat 1 mutation (mask=0x%x)\n",
                static_cast<unsigned>(dp1_mutated)
            );
            return false;
        }
    }

    std::printf(
        "[TEST 28] Wave-18 10-template open/Dama constructive tenpai (%d/%d conserved+tenpai+"
        "non-furiten+legal-yaku across 7 archetypes), Red-5 wb1_o[rf] (con=%d/%d raw=%d/200), "
        "constructive_tenpai=false 0-byte legacy parity, Wave-22B km==3 Sanshoku-Chi/Pon "
        "+ cap64 + pow_b1/verify_yaku guards, and Wave-24 sinkhorn early-exit + hoisted b1/b2 "
        "+ constructed_mask 0-byte parity (%d/%d worlds, cmask_hits=%d) OK\n",
        total_checked,
        7 * K_arch,
        con_red5_hits,
        con_5m_hands,
        raw_red5_hits,
        parity_worlds_checked,
        parity_worlds_checked,
        non_riichi_cmask_hits
    );
    return true;
}

bool test_wave27_omote_word3_and_true_ron_settlement(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);
    const RuleConfig& rules = sp.rules();
    const Tables& tb = sp.tables();

    // Part 29a: Exact omote word[3] packing across Tier 1 (240bp), Tier 2 (1280bp),
    // Tier 3 Mangan (2000bp), Yakuman (8000bp, has_yakuman=1), multi-wait max!=mean tier,
    // word[0..2] bit invariance, and ZERO ura-dora dependence.
    State st_base{};
    reset_state(st_base);
    std::fill_n(st_base.round.deck, kPhysicalTiles, static_cast<i8>(-1));
    st_base.current_player = 0;
    st_base.round.round = 0;
    st_base.round.dealer = 0;
    st_base.round.honba = 0;
    for (int p = 0; p < 4; ++p) {
        st_base.round.seat_wind[p] = static_cast<i8>(p);
    }
    st_base.round.dora_indicators[0] = 15;  // 7p -> dora = 8p (face 16)

    // Opp 0 (seat 1, South): closed, Riichi -> 3-han 40-fu = 1280bp (tier 2) on wait 2s (19).
    // Hand: 123m (0,1,2) + 789m (6,7,8) + 13s (18,20) + 555s (22,22,22) + 88p (16,16).
    st_base.players.riichi[1] = true;
    st_base.players.is_hand_concealed[1] = true;
    // Opp 1 (seat 2, West): open Pon 6s (23), non-Riichi -> 1-han 30-fu = 240bp (tier 1) on 4p (12).
    // Hand: 23p (10,11) + 456m (3,4,5) + 345s (20,21,22) + 77p (15,15).
    st_base.players.melds[2][0] = meld_make(kActionPon, 23, 1);
    st_base.players.meld_counts[2] = 1;
    st_base.players.is_hand_concealed[2] = false;
    // Opp 2 (seat 3, North): closed, non-Riichi -> Mangan 2000bp (tier 3) on 3m (2).
    // Report #2 sec.4 exact 24m 888p hand: 24m (1,3) + 888p (16x3) + 234s (19,20,21) + 567s (22,23,24) + 44p (12,12).
    st_base.players.riichi[3] = false;
    st_base.players.is_hand_concealed[3] = true;

    std::vector<u8> w_tier(2U * 148U, 0U);
    auto add_tiles = [&](int k, int z, std::initializer_list<int> ts) {
        u8* dst =
            w_tier.data() + static_cast<std::size_t>(k) * 148U + static_cast<std::size_t>(z) * 37U;
        for (int t : ts) {
            ++dst[t];
        }
    };
    // World 0: Opp0=1280bp (T2), Opp1=240bp (T1), Opp2=2000bp (T3 Mangan).
    add_tiles(0, 0, {0, 1, 2, 6, 7, 8, 18, 20, 22, 22, 22, 16, 16});
    add_tiles(0, 1, {10, 11, 3, 4, 5, 20, 21, 22, 15, 15});
    add_tiles(0, 2, {1, 3, 16, 16, 16, 19, 20, 21, 22, 23, 24, 12, 12});
    add_tiles(0, 3, {19, 12, 2});

    // World 1: Opp0=Yakuman Daisangen 8000bp (tanki 5s=22), Opp1=non-tenpai,
    // Opp2=Report #2 sec.4 low hand 24m 222p (1-han 40-fu = 320bp, T1).
    add_tiles(1, 0, {31, 31, 31, 32, 32, 32, 33, 33, 33, 1, 2, 3, 22});
    add_tiles(1, 1, {0, 3, 6, 9, 12, 15, 18, 21, 24, 27});
    add_tiles(1, 2, {1, 3, 10, 10, 10, 19, 20, 21, 22, 23, 24, 12, 12});
    add_tiles(1, 3, {22, 2});

    const WorldPhysicsBatchResult res_29a =
        compute_world_physics_batch(sp, &st_base, 1, w_tier.data(), 2, nullptr, rules);
    const UnpackedWorldPhys q00 = unpack_world_phys(res_29a.phys_u32.ptr + 0U);
    const UnpackedWorldPhys q01 = unpack_world_phys(res_29a.phys_u32.ptr + 4U);
    const UnpackedWorldPhys q02 = unpack_world_phys(res_29a.phys_u32.ptr + 8U);
    const UnpackedWorldPhys q10 = unpack_world_phys(res_29a.phys_u32.ptr + 12U);
    const UnpackedWorldPhys q11 = unpack_world_phys(res_29a.phys_u32.ptr + 16U);
    const UnpackedWorldPhys q12 = unpack_world_phys(res_29a.phys_u32.ptr + 20U);

    if (q00.can_win_34 != (1ULL << 19U) || q00.legal_ron_34 != (1ULL << 19U) ||
        unpack_world_phys_w3_max_tier(q00.w3) != 2U ||
        unpack_world_phys_w3_mean_tier(q00.w3) != 2U ||
        unpack_world_phys_w3_max_bp10(q00.w3) != 128U ||
        unpack_world_phys_w3_mean_bp10(q00.w3) != 128U ||
        unpack_world_phys_w3_n_lr_waits(q00.w3) != 1U || unpack_world_phys_w3_has_yakuman(q00.w3) ||
        (q00.w3 >> 29U) != 0U) {
        std::fprintf(stderr, "FAIL[29a]: Tier-2 1280bp word[3] mismatch (w3=0x%08x)\n", q00.w3);
        return false;
    }
    if (q01.legal_ron_34 != (1ULL << 12U) || unpack_world_phys_w3_max_tier(q01.w3) != 1U ||
        unpack_world_phys_w3_mean_tier(q01.w3) != 1U ||
        unpack_world_phys_w3_max_bp10(q01.w3) != 24U ||
        unpack_world_phys_w3_mean_bp10(q01.w3) != 24U ||
        unpack_world_phys_w3_n_lr_waits(q01.w3) != 1U || unpack_world_phys_w3_has_yakuman(q01.w3)) {
        std::fprintf(stderr, "FAIL[29a]: Tier-1 240bp word[3] mismatch (w3=0x%08x)\n", q01.w3);
        return false;
    }
    if (q02.legal_ron_34 != (1ULL << 2U) || unpack_world_phys_w3_max_tier(q02.w3) != 3U ||
        unpack_world_phys_w3_mean_tier(q02.w3) != 3U ||
        unpack_world_phys_w3_max_bp10(q02.w3) != 200U ||
        unpack_world_phys_w3_mean_bp10(q02.w3) != 200U ||
        unpack_world_phys_w3_n_lr_waits(q02.w3) != 1U || unpack_world_phys_w3_has_yakuman(q02.w3)) {
        std::fprintf(stderr, "FAIL[29a]: Tier-3 2000bp word[3] mismatch (w3=0x%08x)\n", q02.w3);
        return false;
    }
    if (q10.legal_ron_34 != (1ULL << 22U) || unpack_world_phys_w3_max_tier(q10.w3) != 3U ||
        unpack_world_phys_w3_mean_tier(q10.w3) != 3U ||
        unpack_world_phys_w3_max_bp10(q10.w3) != 800U ||
        unpack_world_phys_w3_mean_bp10(q10.w3) != 800U ||
        unpack_world_phys_w3_n_lr_waits(q10.w3) != 1U ||
        !unpack_world_phys_w3_has_yakuman(q10.w3)) {
        std::fprintf(stderr, "FAIL[29a]: Yakuman 8000bp word[3] mismatch (w3=0x%08x)\n", q10.w3);
        return false;
    }
    if (q11.w3 != 0U) {
        std::fprintf(stderr, "FAIL[29a]: non-tenpai word[3] must be 0 (got 0x%08x)\n", q11.w3);
        return false;
    }
    if (q12.legal_ron_34 != (1ULL << 2U) || unpack_world_phys_w3_max_tier(q12.w3) != 1U ||
        unpack_world_phys_w3_max_bp10(q12.w3) != 32U || unpack_world_phys_w3_has_yakuman(q12.w3)) {
        std::fprintf(stderr, "FAIL[29a]: 24m 222p 320bp word[3] mismatch (w3=0x%08x)\n", q12.w3);
        return false;
    }

    // Multi-wait split tier test: 23m (1,2) + 456p + 234s + 567s + 22p with dora=4m (3):
    // 1m(0) -> Pinfu 1-han 30-fu = 240bp (T1); 4m(3) -> Pinfu+Tanyao+dora 3-han 30-fu = 960bp (T2).
    // max_bp=960 (T2, bp10=96), mean_bp=600 (T1, bp10=60), n_lr=2.
    State st_multi = st_base;
    st_multi.round.dora_indicators[0] = 2;  // 3m -> dora = 4m (face 3)
    st_multi.players.riichi[1] = false;
    std::vector<u8> w_multi(148U, 0U);
    for (int t : {1, 2, 12, 13, 14, 19, 20, 21, 22, 23, 24, 10, 10}) {
        ++w_multi[static_cast<std::size_t>(t)];
    }
    const WorldPhysicsBatchResult res_multi =
        compute_world_physics_batch(sp, &st_multi, 1, w_multi.data(), 1, nullptr, rules);
    const UnpackedWorldPhys qm = unpack_world_phys(res_multi.phys_u32.ptr + 0U);
    if (qm.legal_ron_34 != ((1ULL << 0U) | (1ULL << 3U)) ||
        unpack_world_phys_w3_max_tier(qm.w3) != 2U || unpack_world_phys_w3_mean_tier(qm.w3) != 1U ||
        unpack_world_phys_w3_max_bp10(qm.w3) != 96U ||
        unpack_world_phys_w3_mean_bp10(qm.w3) != 60U ||
        unpack_world_phys_w3_n_lr_waits(qm.w3) != 2U || unpack_world_phys_w3_has_yakuman(qm.w3)) {
        std::fprintf(stderr, "FAIL[29a]: multi-wait split tier mismatch (w3=0x%08x)\n", qm.w3);
        return false;
    }

    // Zero ura-dora dependence: fill every dead-wall ura-dora slot with 4s (21 -> ura 5s,
    // which appears 3x in Riichi Opp 0's hand) vs 8s (25 -> ura 9s, 0x in hand).
    State st_ura_a = st_base;
    State st_ura_b = st_base;
    for (int d = 0; d < kDeadWallTiles; ++d) {
        st_ura_a.round.deck[d] = 25;
        st_ura_b.round.deck[d] = 21;
    }
    const State roots_ura[2] = {st_ura_a, st_ura_b};
    std::vector<u8> w_ura(2U * 148U, 0U);
    std::memcpy(w_ura.data(), w_tier.data(), 148U);
    std::memcpy(w_ura.data() + 148U, w_tier.data(), 148U);
    w_ura[148U + 111U + 21U] = 4U;  // also perturb wall bag with 4s
    const WorldPhysicsBatchResult res_ura =
        compute_world_physics_batch(sp, roots_ura, 2, w_ura.data(), 1, nullptr, rules);
    if (std::memcmp(res_ura.phys_u32.ptr, res_ura.phys_u32.ptr + 12U, 12U * sizeof(u32)) != 0) {
        std::fprintf(
            stderr,
            "FAIL[29a]: word[3] leaked ura-dora (a=0x%08x vs b=0x%08x)\n",
            res_ura.phys_u32.ptr[3],
            res_ura.phys_u32.ptr[15]
        );
        return false;
    }

    // Part 29b: compute_true_ron_settlement_batch exactness (empty, Report #2 sec.4
    // 24m 888p=8000/T3 vs 24m 222p=1300/T1, dealer+honba, furiten, terminated, parallel pool).
    const TrueRonSettlementBatchResult empty_s =
        compute_true_ron_settlement_batch(sp, nullptr, 0, rules);
    if (empty_s.G != 0 || empty_s.ron_tier_u8.count != 0U || empty_s.ron_pts_f32.count != 0U) {
        std::fprintf(stderr, "FAIL[29b]: G==0 settlement mismatch\n");
        return false;
    }

    auto make_hand_state = [&](std::initializer_list<int> opp0_tiles,
                               bool opp0_is_dlr,
                               int honba,
                               bool river_fur,
                               bool pass_fur,
                               bool term) {
        State s{};
        reset_state(s);
        s.current_player = 0;
        s.round.round = 0;
        s.round.dealer = opp0_is_dlr ? 1 : 0;
        s.round.honba = static_cast<i8>(honba);
        for (int p = 0; p < 4; ++p) {
            s.round.seat_wind[p] = static_cast<i8>((p - s.round.dealer + 4) & 3);
        }
        s.round.dora_indicators[0] = 15;  // 7p -> dora = 8p (face 16)
        i8 h37[kTileTypesWithRed] = {};
        for (int t : opp0_tiles) {
            ++h37[t];
        }
        set_player_hand(s.players, 1, h37);
        s.players.is_hand_concealed[1] = true;
        if (river_fur) {
            s.players.river[1][0] = 2U;  // 3m in river -> discard furiten!
            s.players.discard_counts[1] = 1;
        }
        if (pass_fur) {
            s.players.furiten_by_pass[1] = true;
        }
        s.terminated = term;
        return s;
    };

    const std::initializer_list<int> h_high = {1, 3, 16, 16, 16, 19, 20, 21, 22, 23, 24, 12, 12};
    const std::initializer_list<int> h_low = {1, 3, 10, 10, 10, 19, 20, 21, 22, 23, 24, 12, 12};
    const std::vector<State> syn_roots = {
        make_hand_state(h_high, false, 0, false, false, false),  // g=0: 24m 888p -> T3 / 8000
        make_hand_state(h_low, false, 0, false, false, false),  // g=1: 24m 222p -> T1 / 1300
        make_hand_state(h_high, true, 2, false, false, false),  // g=2: dealer + 2h -> T3 / 12600
        make_hand_state(h_high, false, 0, true, false, false),  // g=3: river furiten -> T0 / 0
        make_hand_state(h_high, false, 0, false, true, false),  // g=4: pass furiten -> T0 / 0
        make_hand_state(h_high, false, 0, false, false, true),  // g=5: terminated -> valid=0
    };
    const TrueRonSettlementBatchResult sres =
        compute_true_ron_settlement_batch(sp, syn_roots, rules);
    auto check_cell = [&](int g, int o, int f, u8 exp_t, float exp_pts) -> bool {
        const std::size_t idx = static_cast<std::size_t>(g) * 102U +
            static_cast<std::size_t>(o) * 34U + static_cast<std::size_t>(f);
        if (sres.ron_tier_u8.ptr[idx] != exp_t ||
            std::fabs(sres.ron_pts_f32.ptr[idx] - exp_pts) > 1.0e-4F) {
            std::fprintf(
                stderr,
                "FAIL[29b]: cell(g=%d,o=%d,f=%d) got (tier=%u, pts=%.1f) exp (%u, %.1f)\n",
                g,
                o,
                f,
                static_cast<unsigned>(sres.ron_tier_u8.ptr[idx]),
                static_cast<double>(sres.ron_pts_f32.ptr[idx]),
                static_cast<unsigned>(exp_t),
                static_cast<double>(exp_pts)
            );
            return false;
        }
        return true;
    };

    if (sres.G != 6 || sres.valid_u8.ptr[0] != 1U || sres.valid_u8.ptr[1] != 1U ||
        sres.valid_u8.ptr[2] != 1U || sres.valid_u8.ptr[3] != 1U || sres.valid_u8.ptr[4] != 1U ||
        sres.valid_u8.ptr[5] != 0U || sres.opp_is_dealer_u8.ptr[0 * 3 + 0] != 0U ||
        sres.opp_is_dealer_u8.ptr[2 * 3 + 0] != 1U) {
        std::fprintf(stderr, "FAIL[29b]: valid/dealer metadata mismatch\n");
        return false;
    }
    if (!check_cell(0, 0, 2, 3U, 8000.0F) || !check_cell(1, 0, 2, 1U, 1300.0F) ||
        !check_cell(2, 0, 2, 3U, 12600.0F) || !check_cell(3, 0, 2, 0U, 0.0F) ||
        !check_cell(4, 0, 2, 0U, 0.0F) || !check_cell(5, 0, 2, 0U, 0.0F)) {
        return false;
    }
    for (int f = 0; f < 34; ++f) {
        if (f != 2 && (!check_cell(0, 0, f, 0U, 0.0F) || !check_cell(1, 0, f, 0U, 0.0F))) {
            return false;
        }
        if (!check_cell(3, 0, f, 0U, 0.0F) || !check_cell(4, 0, f, 0U, 0.0F) ||
            !check_cell(5, 0, f, 0U, 0.0F)) {
            return false;
        }
    }

    // Parallel batch (G=12 >= 8) over real live MahCuTpuPool games: exact parity vs yaku_evaluate.
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 20261226ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> acts(32, 0);
    for (int step = 0; step < 36; ++step) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            i32 pick = (lc > 0) ? aids[(step * 3 + g) % lc] : 0;
            for (int i = 0; i < lc && i < 32; ++i) {
                if (is_fused_riichi_action(aids[i])) {
                    pick = aids[i];
                    break;
                }
            }
            acts[static_cast<std::size_t>(g)] = pick;
        }
        pool.step_and_encode(0, acts.data(), false, true, true);
    }
    constexpr int G_par = 16;
    std::vector<State> live_roots(G_par);
    for (int g = 0; g < G_par; ++g) {
        live_roots[static_cast<std::size_t>(g)] = pool.state(0, g);
    }
    const TrueRonSettlementBatchResult pres =
        compute_true_ron_settlement_batch(sp, live_roots, rules);
    int live_valid = 0;
    int live_pos = 0;
    for (int g = 0; g < G_par; ++g) {
        const State& s = live_roots[static_cast<std::size_t>(g)];
        if (s.terminated) {
            if (pres.valid_u8.ptr[g] != 0U) {
                std::fprintf(stderr, "FAIL[29b]: live terminated g=%d marked valid\n", g);
                return false;
            }
            continue;
        }
        ++live_valid;
        if (pres.valid_u8.ptr[g] != 1U) {
            std::fprintf(stderr, "FAIL[29b]: live non-terminated g=%d marked invalid\n", g);
            return false;
        }
        const int hero = static_cast<int>(s.current_player) & 3;
        const int dlr = static_cast<int>(s.round.dealer) & 3;
        const int hb_pts = std::max<int>(0, static_cast<int>(s.round.honba)) * 300;
        const bool is_houtei = s.round.is_haitei || live_wall_is_empty(s);
        i8 om_dora[kTileTypes] = {};
        const int n_dora = revealed_omote_dora_count(s.round.n_kan_doras, rules.enable_kan_dora);
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(s.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                ++om_dora[dora_of_indicator(to_tile_type(di))];
            }
        }
        for (int o = 0; o < 3; ++o) {
            const int op = (hero + 1 + o) & 3;
            const bool op_dlr = (op == dlr);
            const bool rii = s.players.riichi[op] || s.players.riichi_declared[op];
            if (pres.opp_is_dealer_u8.ptr[g * 3 + o] != (op_dlr ? 1U : 0U) ||
                pres.opp_is_riichi_u8.ptr[g * 3 + o] != (rii ? 1U : 0U)) {
                std::fprintf(stderr, "FAIL[29b]: live (g=%d,o=%d) meta mismatch\n", g, o);
                return false;
            }
            bool cw[kTileTypes] = {};
            hand_can_win_all(tb, s.players.hand_with_red[op], cw);
            for (int f = 0; f < 34; ++f) {
                const std::size_t idx = static_cast<std::size_t>(g) * 102U +
                    static_cast<std::size_t>(o) * 34U + static_cast<std::size_t>(f);
                const u8 got_t = pres.ron_tier_u8.ptr[idx];
                const float got_pts = pres.ron_pts_f32.ptr[idx];
                if (!cw[f]) {
                    if (got_t != 0U || got_pts != 0.0F) {
                        std::fprintf(
                            stderr,
                            "FAIL[29b]: live non-wait (%d,%d,%d) non-zero\n",
                            g,
                            o,
                            f
                        );
                        return false;
                    }
                } else if (got_t > 0U) {
                    ++live_pos;
                    const YakuValue yv = yaku_evaluate(
                        tb,
                        s.players.hand_with_red[op],
                        s.players.melds[op],
                        s.players.meld_counts[op],
                        f,
                        rii,
                        true,
                        s.round.round / kPlayers,
                        s.round.seat_wind[op],
                        om_dora,
                        rules.use_red_fives,
                        nullptr,
                        rules.enable_single_double_yakuman
                    );
                    const bool yak = (yv.has_yaku && yv.fu == 0);
                    const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
                    const i32 bonus = ((s.players.ippatsu[op] && rii) ? 1 : 0) +
                        ((s.players.double_riichi[op] && rii) ? 1 : 0) + (is_houtei ? 1 : 0);
                    const i32 bp =
                        yaku_score(yv.fan + (yak ? 0 : bonus), fu, rules.enable_kiriage_mangan);
                    const float exp_pts = static_cast<float>(win_score(bp, op_dlr) * 100 + hb_pts);
                    if (got_t != ron_bp_to_tier(bp) || std::fabs(got_pts - exp_pts) > 1.0e-4F) {
                        std::fprintf(
                            stderr,
                            "FAIL[29b]: live (%d,%d,%d) yaku_evaluate parity mismatch\n",
                            g,
                            o,
                            f
                        );
                        return false;
                    }
                }
            }
        }
    }

    std::printf(
        "[TEST 29] Wave-27 omote word[3] packing (240/1280/2000/8000bp + multi-wait T2/T1 + "
        "0-ura invariance) & compute_true_ron_settlement_batch (24m 888p=8000/T3 vs 24m "
        "222p=1300/T1 + dealer+honba + furiten + %d live roots / %d pos waits) OK\n",
        live_valid,
        live_pos
    );
    return true;
}

bool test_wave30_open_atodzuke_coverage_no_argmax_pruning(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 16, 2);
    const RuleConfig& rules = sp.rules();
    const Tables& tb = sp.tables();
    static constexpr i8 kZeroDora[kTileTypes] = {};

    // Part 30a: Deep Report #3 sec.4 exact open-Ittsuu adversarial counterexample.
    // Open Chi(123m) + Chi(456m) (rc_o = 7), concealed supply 79m 234p 66s + 8m + 7m + 9m,
    // adversarial B1/B2 strongly preferring 7m over 8m. Verify exact 79m 234p 66s -> wait 8m
    // receives strictly positive hits (>= 1 / 256), with 100% conservation, shanten == 0,
    // and valid open Ittsuu yaku.
    int hits_ittsuu_8m = 0;
    {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st.round.seat_wind[p] = static_cast<i8>(p);
        }
        st.players.meld_counts[1] = 2;
        st.players.is_hand_concealed[1] = false;
        st.players.melds[1][0] = meld_make(kActionChiL, 0, 3);  // 123m
        st.players.melds[1][1] = meld_make(kActionChiL, 3, 3);  // 456m

        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
        const belief_detail::OpenYakuMeta& oy = meta.opp_yaku[0];
        if (oy.guaranteed_yaku || oy.open_chow_mask != ((1U << 0U) | (1U << 3U))) {
            std::fprintf(
                stderr,
                "FAIL[30a]: unexpected oy guaranteed=%d chow_mask=0x%x\n",
                oy.guaranteed_yaku ? 1 : 0,
                oy.open_chow_mask
            );
            return false;
        }

        int ru_init[37] = {};
        ru_init[6] = 2;  // 7m (79m + extra 7m)
        ru_init[7] = 1;  // 8m
        ru_init[8] = 2;  // 9m (79m + extra 9m)
        ru_init[10] = 1;  // 2p
        ru_init[11] = 1;  // 3p
        ru_init[12] = 1;  // 4p
        ru_init[23] = 2;  // 6s6s

        float wb1[37];
        std::fill_n(wb1, 37, 0.20F);
        wb1[6] = 0.90F;  // 7m
        wb1[7] = 0.05F;  // 8m
        wb1[8] = 0.10F;  // 9m

        float wp[34];
        std::fill_n(wp, 34, 0.001F);
        wp[6] = 0.40F;  // 7m
        wp[7] = 0.02F;  // 8m
        wp[8] = 0.02F;  // 9m

        // Sanity-verify adversarial setup: 7m is strictly the single-wait argmax, yet all three
        // feasible missing tiles (7m, 8m, 9m) are retained in the atodzuke candidate's miss_mask.
        belief_detail::OpenTplBuilder b_chk{};
        if (!belief_detail::init_open_tpl_builder(b_chk, 7, 0ULL, wb1, wp, ru_init)) {
            std::fprintf(stderr, "FAIL[30a]: init_open_tpl_builder failed\n");
            return false;
        }
        belief_detail::add_open_ittsuu_and_sanshoku_chi_cands(b_chk, oy);
        const float sc_7m = std::exp((b_chk.log_bf[7] + b_chk.log_bf[8]) * 0.5F) *
            (0.15F + 2.0F * wp[6] * b_chk.inv_tot_m2);
        const float sc_8m = std::exp((b_chk.log_bf[6] + b_chk.log_bf[8]) * 0.5F) *
            (0.15F + 2.0F * wp[7] * b_chk.inv_tot_m2);
        const float sc_9m = std::exp((b_chk.log_bf[6] + b_chk.log_bf[7]) * 0.5F) *
            (0.15F + 2.0F * wp[8] * b_chk.inv_tot_m2);
        bool saw_full_mask = false;
        for (int i = 0; i < b_chk.n_cands; ++i) {
            if (b_chk.cands[i].miss_mask == ((1ULL << 6U) | (1ULL << 7U) | (1ULL << 8U))) {
                saw_full_mask = true;
            }
        }
        if (!(sc_7m > sc_8m && sc_7m > sc_9m) || !saw_full_mask) {
            std::fprintf(
                stderr,
                "FAIL[30a]: setup invariant failed sc=(%.4f,%.4f,%.4f) full_mask=%d\n",
                sc_7m,
                sc_8m,
                sc_9m,
                saw_full_mask ? 1 : 0
            );
            return false;
        }

        for (int tr = 0; tr < 256; ++tr) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
            u8 w_o[37] = {};
            int out_wf = -1;
            u64 rng = 0x30A00001ULL + static_cast<u64>(tr) * 97ULL;
            if (!belief_detail::sample_open_yaku_constructive_tenpai(
                    &tb,
                    st,
                    rules,
                    1,
                    oy,
                    7,
                    0ULL,
                    wb1,
                    wp,
                    ru_loc,
                    w_o,
                    rng,
                    out_wf
                )) {
                std::fprintf(stderr, "FAIL[30a]: sampler failed tr=%d\n", tr);
                return false;
            }
            int tot_w = 0;
            for (int t = 0; t < 37; ++t) {
                if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                    std::fprintf(stderr, "FAIL[30a]: conservation failed tr=%d t=%d\n", tr, t);
                    return false;
                }
                tot_w += static_cast<int>(w_o[t]);
            }
            u8 h34[34] = {};
            belief_detail::fold34(w_o, h34);
            const int sh = belief_detail::shanten_u8(tb, h34, 2);
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
            if (tot_w != 7 || sh != 0 || out_wf < 0 || out_wf >= 34 ||
                ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[30a]: invalid tenpai tr=%d tot=%d sh=%d wf=%d cw=0x%llx\n",
                    tr,
                    tot_w,
                    sh,
                    out_wf,
                    static_cast<unsigned long long>(cw)
                );
                return false;
            }
            i8 h37[kTileTypesWithRed] = {};
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h37[t] = static_cast<i8>(w_o[t]);
            }
            mahcu::YakuBreakdown bd{};
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                tb,
                h37,
                st.players.melds[1],
                st.players.meld_counts[1],
                out_wf,
                false,
                true,
                0,
                1,
                kZeroDora,
                rules.use_red_fives,
                &bd,
                rules.enable_single_double_yakuman
            );
            if (!yv.has_yaku || bd.yaku[mahcu::kYakuPureStraight] == 0U) {
                std::fprintf(
                    stderr,
                    "FAIL[30a]: missing open Ittsuu yaku tr=%d has_yaku=%d\n",
                    tr,
                    yv.has_yaku ? 1 : 0
                );
                return false;
            }
            if (w_o[6] == 1U && w_o[7] == 0U && w_o[8] == 1U && w_o[10] == 1U && w_o[11] == 1U &&
                w_o[12] == 1U && w_o[23] == 2U && out_wf == 7) {
                ++hits_ittsuu_8m;
            }
        }
        if (hits_ittsuu_8m < 1) {
            std::fprintf(stderr, "FAIL[30a]: 0/256 hits for non-argmax 79m 234p 66s -> wait 8m\n");
            return false;
        }
    }

    // Part 30b: Sanshoku-Chi (km = 2, rc_o = 10) with adversarial wait preference on rank 0 (1p)
    // over rank 1 (2p / 2s). Verify BOTH non-argmax rank-1 completions (2p in group 0 and 2s in
    // group 1) receive strictly positive hits across 256 trials with 100% conservation + yaku.
    int hits_chi_2p = 0;
    int hits_chi_2s = 0;
    {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st.round.seat_wind[p] = static_cast<i8>(p);
        }
        st.players.meld_counts[1] = 1;
        st.players.is_hand_concealed[1] = false;
        st.players.melds[1][0] = meld_make(kActionChiL, 0, 3);  // 123m

        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
        const belief_detail::OpenYakuMeta& oy = meta.opp_yaku[0];

        int ru_init[37] = {};
        ru_init[9] = 1;  // 1p
        ru_init[10] = 1;  // 2p
        ru_init[11] = 1;  // 3p
        ru_init[18] = 1;  // 1s
        ru_init[19] = 1;  // 2s
        ru_init[20] = 1;  // 3s
        ru_init[13] = 1;  // 5p
        ru_init[14] = 1;  // 6p
        ru_init[15] = 1;  // 7p
        ru_init[23] = 2;  // 6s6s

        float wb1[37];
        std::fill_n(wb1, 37, 0.20F);
        wb1[9] = 0.90F;  // 1p (rank 0 preferred)
        wb1[10] = 0.05F;  // 2p (rank 1 suppressed)
        wb1[19] = 0.05F;  // 2s (rank 1 suppressed)

        float wp[34];
        std::fill_n(wp, 34, 0.005F);
        wp[9] = 0.45F;  // 1p
        wp[10] = 0.02F;  // 2p
        wp[19] = 0.02F;  // 2s

        belief_detail::OpenTplBuilder b_chk{};
        if (!belief_detail::init_open_tpl_builder(b_chk, 10, 0ULL, wb1, wp, ru_init)) {
            std::fprintf(stderr, "FAIL[30b]: init_open_tpl_builder failed\n");
            return false;
        }
        belief_detail::add_open_ittsuu_and_sanshoku_chi_cands(b_chk, oy);
        const u64 exp_chi_mask = (1ULL << 9U) | (1ULL << 10U) | (1ULL << 11U) | (1ULL << 18U) |
            (1ULL << 19U) | (1ULL << 20U);
        bool saw_chi_mask = false;
        for (int i = 0; i < b_chk.n_cands; ++i) {
            if (b_chk.cands[i].miss_mask == exp_chi_mask) {
                saw_chi_mask = true;
            }
        }
        if (!saw_chi_mask) {
            std::fprintf(stderr, "FAIL[30b]: missing full 6-wait Sanshoku-Chi miss_mask\n");
            return false;
        }

        for (int tr = 0; tr < 256; ++tr) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
            u8 w_o[37] = {};
            int out_wf = -1;
            u64 rng = 0x30B00001ULL + static_cast<u64>(tr) * 101ULL;
            if (!belief_detail::sample_open_yaku_constructive_tenpai(
                    &tb,
                    st,
                    rules,
                    1,
                    oy,
                    10,
                    0ULL,
                    wb1,
                    wp,
                    ru_loc,
                    w_o,
                    rng,
                    out_wf
                )) {
                std::fprintf(stderr, "FAIL[30b]: sampler failed tr=%d\n", tr);
                return false;
            }
            int tot_w = 0;
            for (int t = 0; t < 37; ++t) {
                if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                    std::fprintf(stderr, "FAIL[30b]: conservation failed tr=%d t=%d\n", tr, t);
                    return false;
                }
                tot_w += static_cast<int>(w_o[t]);
            }
            u8 h34[34] = {};
            belief_detail::fold34(w_o, h34);
            const int sh = belief_detail::shanten_u8(tb, h34, 1);
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
            if (tot_w != 10 || sh != 0 || out_wf < 0 || out_wf >= 34 ||
                ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[30b]: invalid tenpai tr=%d tot=%d sh=%d wf=%d\n",
                    tr,
                    tot_w,
                    sh,
                    out_wf
                );
                return false;
            }
            i8 h37[kTileTypesWithRed] = {};
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h37[t] = static_cast<i8>(w_o[t]);
            }
            mahcu::YakuBreakdown bd{};
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                tb,
                h37,
                st.players.melds[1],
                st.players.meld_counts[1],
                out_wf,
                false,
                true,
                0,
                1,
                kZeroDora,
                rules.use_red_fives,
                &bd,
                rules.enable_single_double_yakuman
            );
            if (!yv.has_yaku || bd.yaku[mahcu::kYakuMixedTripleChis] == 0U) {
                std::fprintf(stderr, "FAIL[30b]: missing Sanshoku-Doujun tr=%d\n", tr);
                return false;
            }
            if (w_o[10] == 0U && out_wf == 10) {
                ++hits_chi_2p;
            }
            if (w_o[19] == 0U && out_wf == 19) {
                ++hits_chi_2s;
            }
        }
        if (hits_chi_2p < 1 || hits_chi_2s < 1) {
            std::fprintf(
                stderr,
                "FAIL[30b]: non-argmax Sanshoku-Chi hits too low (2p=%d, 2s=%d)\n",
                hits_chi_2p,
                hits_chi_2s
            );
            return false;
        }
    }

    // Part 30c: Sanshoku-Pon (km = 2, rc_o = 10) with adversarial triplet preference on suit 0
    // (1m) over suit 1 (1p). Verify BOTH completions (1m and non-argmax 1p) receive strictly
    // positive hits across 256 trials with 100% conservation, shanten == 0, and Triple-Pons yaku.
    int hits_pon_1m = 0;
    int hits_pon_1p = 0;
    {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.round.round = 0;
        for (int p = 0; p < 4; ++p) {
            st.round.seat_wind[p] = static_cast<i8>(p);
        }
        st.players.meld_counts[1] = 1;
        st.players.is_hand_concealed[1] = false;
        st.players.melds[1][0] = meld_make(kActionPon, 18, 1);  // Pon 1s

        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(st, rules, nullptr, nullptr, meta);
        const belief_detail::OpenYakuMeta& oy = meta.opp_yaku[0];

        int ru_init[37] = {};
        ru_init[0] = 3;  // 111m
        ru_init[9] = 3;  // 111p
        ru_init[12] = 1;  // 4p
        ru_init[13] = 1;  // 5p
        ru_init[14] = 1;  // 6p
        ru_init[22] = 2;  // 5s5s

        float wb1[37];
        std::fill_n(wb1, 37, 0.20F);
        wb1[0] = 0.90F;  // 1m (suit 0 preferred)
        wb1[9] = 0.05F;  // 1p (suit 1 suppressed)

        float wp[34];
        std::fill_n(wp, 34, 0.005F);
        wp[0] = 0.45F;  // 1m
        wp[9] = 0.02F;  // 1p

        belief_detail::OpenTplBuilder b_chk{};
        if (!belief_detail::init_open_tpl_builder(b_chk, 10, 0ULL, wb1, wp, ru_init)) {
            std::fprintf(stderr, "FAIL[30c]: init_open_tpl_builder failed\n");
            return false;
        }
        belief_detail::add_open_sanshoku_pon_cands(b_chk, oy);
        const u64 exp_pon_mask = (1ULL << 0U) | (1ULL << 9U);
        bool saw_pon_mask = false;
        for (int i = 0; i < b_chk.n_cands; ++i) {
            if (b_chk.cands[i].miss_mask == exp_pon_mask) {
                saw_pon_mask = true;
            }
        }
        if (!saw_pon_mask) {
            std::fprintf(stderr, "FAIL[30c]: missing full 2-wait Sanshoku-Pon miss_mask\n");
            return false;
        }

        for (int tr = 0; tr < 256; ++tr) {
            int ru_loc[37];
            std::memcpy(ru_loc, ru_init, sizeof(ru_loc));
            u8 w_o[37] = {};
            int out_wf = -1;
            u64 rng = 0x30C00001ULL + static_cast<u64>(tr) * 103ULL;
            if (!belief_detail::sample_open_yaku_constructive_tenpai(
                    &tb,
                    st,
                    rules,
                    1,
                    oy,
                    10,
                    0ULL,
                    wb1,
                    wp,
                    ru_loc,
                    w_o,
                    rng,
                    out_wf
                )) {
                std::fprintf(stderr, "FAIL[30c]: sampler failed tr=%d\n", tr);
                return false;
            }
            int tot_w = 0;
            for (int t = 0; t < 37; ++t) {
                if (ru_loc[t] < 0 || ru_loc[t] + static_cast<int>(w_o[t]) != ru_init[t]) {
                    std::fprintf(stderr, "FAIL[30c]: conservation failed tr=%d t=%d\n", tr, t);
                    return false;
                }
                tot_w += static_cast<int>(w_o[t]);
            }
            u8 h34[34] = {};
            belief_detail::fold34(w_o, h34);
            const int sh = belief_detail::shanten_u8(tb, h34, 1);
            const u64 cw = belief_detail::seat_tenpai_mask(tb, w_o);
            if (tot_w != 10 || sh != 0 || out_wf < 0 || out_wf >= 34 ||
                ((cw >> static_cast<u32>(out_wf)) & 1ULL) == 0ULL) {
                std::fprintf(
                    stderr,
                    "FAIL[30c]: invalid tenpai tr=%d tot=%d sh=%d wf=%d\n",
                    tr,
                    tot_w,
                    sh,
                    out_wf
                );
                return false;
            }
            i8 h37[kTileTypesWithRed] = {};
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h37[t] = static_cast<i8>(w_o[t]);
            }
            mahcu::YakuBreakdown bd{};
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                tb,
                h37,
                st.players.melds[1],
                st.players.meld_counts[1],
                out_wf,
                false,
                true,
                0,
                1,
                kZeroDora,
                rules.use_red_fives,
                &bd,
                rules.enable_single_double_yakuman
            );
            if (!yv.has_yaku || bd.yaku[mahcu::kYakuTriplePons] == 0U) {
                std::fprintf(stderr, "FAIL[30c]: missing Sanshoku-Doukou tr=%d\n", tr);
                return false;
            }
            if (w_o[0] == 2U && w_o[9] == 3U && out_wf == 0) {
                ++hits_pon_1m;
            }
            if (w_o[0] == 3U && w_o[9] == 2U && out_wf == 9) {
                ++hits_pon_1p;
            }
        }
        if (hits_pon_1m < 1 || hits_pon_1p < 1) {
            std::fprintf(
                stderr,
                "FAIL[30c]: Sanshoku-Pon hits too low (1m=%d, 1p=%d)\n",
                hits_pon_1m,
                hits_pon_1p
            );
            return false;
        }
    }

    std::printf(
        "[TEST 30] Wave-30B open atodzuke proportional missing-tile coverage (Ittsuu 8m=%d/256, "
        "Sanshoku-Chi 2p=%d/256 2s=%d/256, Sanshoku-Pon 1m=%d/256 1p=%d/256) OK\n",
        hits_ittsuu_8m,
        hits_chi_2p,
        hits_chi_2s,
        hits_pon_1m,
        hits_pon_1p
    );
    return true;
}

bool test_wave143a_rank_cube_root_seeds_parity() {
    using hydra3::tpu::v8::compress_rank_cube_batch;

    constexpr int kG = 12;
    constexpr int kG0 = 5;
    constexpr int kG1 = kG - kG0;
    constexpr int kK = 64;
    constexpr int kD = 8;
    constexpr int kTarget = 16;

    std::vector<double> p_in(static_cast<std::size_t>(kG * kK), 0.0);
    std::vector<double> phi_in(static_cast<std::size_t>(kG * kK * kD), 0.0);
    std::vector<std::uint8_t> valid_mask(static_cast<std::size_t>(kG * kK), 1U);
    std::vector<std::uint8_t> rare_mask(static_cast<std::size_t>(kG * kK), 0U);
    std::vector<std::uint64_t> root_seeds(static_cast<std::size_t>(kG), 0ULL);

    for (int g = 0; g < kG; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        root_seeds[gu] = splitmix64(0x143AC0BE0000ULL + static_cast<u64>(g) * 17ULL);
        for (int k = 0; k < kK; ++k) {
            const auto gku = gu * static_cast<std::size_t>(kK) + static_cast<std::size_t>(k);
            const u64 h = splitmix64(0x143A0100ULL + static_cast<u64>(gku));
            valid_mask[gku] = ((k % 19) == 0 && g > 0) ? 0U : 1U;
            rare_mask[gku] = ((k % 7) == 0) ? 1U : 0U;
            p_in[gku] = (valid_mask[gku] != 0U)
                ? (0.05 + static_cast<double>(h & 0xFFFFULL) / 65536.0)
                : 0.0;
            for (int d = 0; d < kD; ++d) {
                const u64 hd = splitmix64(0x143A0200ULL + static_cast<u64>(gku * kD + d));
                phi_in[gku * static_cast<std::size_t>(kD) + static_cast<std::size_t>(d)] =
                    static_cast<double>(hd >> 11U) * (1.0 / 9007199254740992.0) - 0.5;
            }
        }
    }

    // 1. Single combined call with explicit per-root seeds.
    std::vector<std::int32_t> idx_full(static_cast<std::size_t>(kG * kTarget), -1);
    std::vector<double> w_full(static_cast<std::size_t>(kG * kTarget), 0.0);
    std::vector<double> err_full(static_cast<std::size_t>(kG), 0.0);
    std::vector<std::int32_t> rk_full(static_cast<std::size_t>(kG), 0);
    compress_rank_cube_batch(
        p_in.data(),
        phi_in.data(),
        valid_mask.data(),
        rare_mask.data(),
        kG,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        0xDEADBEEFULL,
        4,
        idx_full.data(),
        w_full.data(),
        err_full.data(),
        rk_full.data(),
        root_seeds.data()
    );

    // 2. Two split chunk calls ([0..kG0) and [kG0..kG)) with the same per-root seeds.
    std::vector<std::int32_t> idx_split(static_cast<std::size_t>(kG * kTarget), -1);
    std::vector<double> w_split(static_cast<std::size_t>(kG * kTarget), 0.0);
    std::vector<double> err_split(static_cast<std::size_t>(kG), 0.0);
    std::vector<std::int32_t> rk_split(static_cast<std::size_t>(kG), 0);
    compress_rank_cube_batch(
        p_in.data(),
        phi_in.data(),
        valid_mask.data(),
        rare_mask.data(),
        kG0,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        0x1111ULL,
        1,
        idx_split.data(),
        w_split.data(),
        err_split.data(),
        rk_split.data(),
        root_seeds.data()
    );
    compress_rank_cube_batch(
        p_in.data() + static_cast<std::size_t>(kG0 * kK),
        phi_in.data() + static_cast<std::size_t>(kG0 * kK * kD),
        valid_mask.data() + static_cast<std::size_t>(kG0 * kK),
        rare_mask.data() + static_cast<std::size_t>(kG0 * kK),
        kG1,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        0x2222ULL,
        2,
        idx_split.data() + static_cast<std::size_t>(kG0 * kTarget),
        w_split.data() + static_cast<std::size_t>(kG0 * kTarget),
        err_split.data() + static_cast<std::size_t>(kG0),
        rk_split.data() + static_cast<std::size_t>(kG0),
        root_seeds.data() + static_cast<std::size_t>(kG0)
    );

    if (std::memcmp(idx_full.data(), idx_split.data(), idx_full.size() * sizeof(std::int32_t)) !=
            0 ||
        std::memcmp(w_full.data(), w_split.data(), w_full.size() * sizeof(double)) != 0 ||
        std::memcmp(err_full.data(), err_split.data(), err_full.size() * sizeof(double)) != 0 ||
        std::memcmp(rk_full.data(), rk_split.data(), rk_full.size() * sizeof(std::int32_t)) != 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 31]: RankCubeBatchView::root_seeds 1-call vs split-chunk mismatch\n"
        );
        return false;
    }

    // 3. Default (root_seeds == nullptr) must match explicit legacy derivation bit-for-bit.
    constexpr std::uint64_t kBaseSeed = 0x5150FACE1234ULL;
    std::vector<std::uint64_t> legacy_seeds(static_cast<std::size_t>(kG), 0ULL);
    for (int g = 0; g < kG; ++g) {
        legacy_seeds[static_cast<std::size_t>(g)] = kBaseSeed ^
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(g)) *
             std::uint64_t{0x9E3779B97F4A7C15ULL});
    }
    std::vector<std::int32_t> idx_def(static_cast<std::size_t>(kG * kTarget), -1);
    std::vector<double> w_def(static_cast<std::size_t>(kG * kTarget), 0.0);
    std::vector<std::int32_t> idx_leg(static_cast<std::size_t>(kG * kTarget), -1);
    std::vector<double> w_leg(static_cast<std::size_t>(kG * kTarget), 0.0);
    compress_rank_cube_batch(
        p_in.data(),
        phi_in.data(),
        valid_mask.data(),
        rare_mask.data(),
        kG,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        kBaseSeed,
        2,
        idx_def.data(),
        w_def.data()
    );
    compress_rank_cube_batch(
        p_in.data(),
        phi_in.data(),
        valid_mask.data(),
        rare_mask.data(),
        kG,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        0ULL,
        2,
        idx_leg.data(),
        w_leg.data(),
        nullptr,
        nullptr,
        legacy_seeds.data()
    );
    if (std::memcmp(idx_def.data(), idx_leg.data(), idx_def.size() * sizeof(std::int32_t)) != 0 ||
        std::memcmp(w_def.data(), w_leg.data(), w_def.size() * sizeof(double)) != 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 31]: RankCubeBatchView default seed vs explicit legacy root_seeds mismatch\n"
        );
        return false;
    }

    std::printf(
        "[TEST 31] Wave-143A RankCubeBatchView::root_seeds 1-call vs split-chunk & legacy "
        "0-ULP parity OK (G=%d, K=%d, k_target=%d)\n",
        kG,
        kK,
        kTarget
    );
    return true;
}

bool test_wave148e_fused_group_step_and_coalesce(const std::string& tables_dir) {
    constexpr int kCap = 192;
    constexpr int kG = 4;
    constexpr int kM = 3;
    const std::array<int, 3> k_worlds = {11, 11, 10};  // (132, 132, 120) asymmetric P=3 splits
    const std::vector<int> buckets = {16, 32, 48, 64, 96, 128, 160};
    const int kMaxInitBucket = 160;

    std::vector<float> flat_w(kH3Grp2PayloadFloats, 0.0F);
    for (std::size_t i = 0U; i < flat_w.size(); ++i) {
        const u64 h = splitmix64(0x148E0001ULL + static_cast<u64>(i));
        flat_w[i] = (static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F) * 0.14F;
    }
    H3Grp2Mlp vgrp;
    vgrp.set_flat_weights(flat_w.data(), flat_w.size());

    // Gather 4 real mid-round roots with >= 3 legal discard candidates and 32 worlds each.
    MahCuTpuPool seed_p(tables_dir, 24, 1, 2, 0x148E1000ULL, 0, 16);
    seed_p.reset_cohort(0, false, true);
    std::vector<i32> s_acts(24, 0);
    for (int stp = 0; stp < 18; ++stp) {
        const auto& bf = seed_p.buffers(0);
        for (int g = 0; g < 24; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            s_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((stp + g) % std::min(lc, 32))] : 0;
        }
        seed_p.step_and_encode(0, s_acts.data(), false, true, true);
    }
    std::vector<State> roots(kG);
    std::vector<i32> pair_roots;
    std::vector<i32> pair_cands;
    std::vector<u8> worlds32(static_cast<std::size_t>(kG * 32) * 148U, 0U);
    int found_g = 0;
    for (int g = 0; g < 24 && found_g < kG; ++g) {
        const State& st = seed_p.state(0, g);
        if (st.terminated) {
            continue;
        }
        std::vector<i32> legal_d;
        for (int a = 0; a < 34; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                legal_d.push_back(a);
            }
        }
        if (static_cast<int>(legal_d.size()) < kM) {
            continue;
        }
        roots[static_cast<std::size_t>(found_g)] = st;
        for (int mi = 0; mi < kM; ++mi) {
            pair_roots.push_back(found_g);
            pair_cands.push_back(legal_d[static_cast<std::size_t>(mi)]);
        }
        const auto sw = sample_conserved_worlds_b1_b2(
            seed_p.tables(),
            st,
            nullptr,
            nullptr,
            32,
            0x148E2000ULL + static_cast<u64>(found_g),
            1.35F,
            0,
            seed_p.rules()
        );
        std::memcpy(
            worlds32.data() + static_cast<std::size_t>(found_g * 32) * 148U,
            sw.worlds_4x37.data(),
            32U * 148U
        );
        ++found_g;
    }
    if (found_g != kG) {
        std::fprintf(stderr, "FAIL[TEST 32]: failed to gather %d roots\n", kG);
        return false;
    }

    // Slice worlds32 into 3 disjoint contiguous subsets of sizes (11, 11, 10).
    std::array<std::vector<u8>, 3> sub_worlds;
    std::array<std::vector<u8>, 3> sub_wvalid;
    std::array<std::vector<i32>, 3> sub_src_kw;
    std::array<std::vector<i32>, 3> sub_copy_idx;
    int w_off = 0;
    for (int k = 0; k < 3; ++k) {
        const int kw = k_worlds[static_cast<std::size_t>(k)];
        sub_worlds[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(kG * kw) * 148U);
        sub_wvalid[static_cast<std::size_t>(k)].assign(static_cast<std::size_t>(kG * kw), 1U);
        sub_src_kw[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(kG * kw));
        sub_copy_idx[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(kG * kw));
        for (int g = 0; g < kG; ++g) {
            std::memcpy(
                sub_worlds[static_cast<std::size_t>(k)].data() +
                    static_cast<std::size_t>(g * kw) * 148U,
                worlds32.data() + static_cast<std::size_t>(g * 32 + w_off) * 148U,
                static_cast<std::size_t>(kw) * 148U
            );
            for (int wi = 0; wi < kw; ++wi) {
                sub_src_kw[static_cast<std::size_t>(k)][static_cast<std::size_t>(g * kw + wi)] =
                    w_off + wi;
                sub_copy_idx[static_cast<std::size_t>(k)][static_cast<std::size_t>(g * kw + wi)] =
                    g;
            }
        }
        w_off += kw;
    }

    auto load_slot_k =
        [&](BeliefSearchPool& sp, int sid, int k_idx, int active_b, int min_b, u64 wseed) -> int {
        const auto ku = static_cast<std::size_t>(k_idx);
        Stage2WaveRaggedInput rin{};
        rin.root_states = roots.data();
        rin.G = kG;
        rin.K = k_worlds[ku];
        rin.n_pairs = static_cast<int>(pair_roots.size());
        rin.worlds_g_k_4x37 = sub_worlds[ku].data();
        rin.pair_root_idx = pair_roots.data();
        rin.pair_cand_actions = pair_cands.data();
        rin.world_valid_g_k = sub_wvalid[ku].data();
        rin.src_kw_g_k = sub_src_kw[ku].data();
        rin.copy_idx_g_k = sub_copy_idx[ku].data();
        rin.wave_seed = wseed;
        rin.payoff = kDefaultPayoffPl120;
        return sp.load_stage2_wave_ragged(sid, rin, active_b, true, min_b);
    };

    auto expect_throws_ex = []<typename Ex>(auto&& fn, const char* label) -> bool {
        try {
            fn();
        } catch (const Ex&) {
            return true;
        } catch (const std::exception& e) {
            std::fprintf(
                stderr,
                "FAIL[TEST 32]: %s threw unexpected exception: %s\n",
                label,
                e.what()
            );
            return false;
        }
        std::fprintf(stderr, "FAIL[TEST 32]: %s did not throw expected exception\n", label);
        return false;
    };

    // 1. Negative guards (unconfigured, n_slots bounds, duplicate slot_ids, unloaded slot,
    //    action_stride too small, dst_bucket too small, min_bucket OOB).
    {
        BeliefSearchPool sp_g(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kWireVersionV72, 4);
        const std::array<int, 3> sids = {0, 1, 2};
        const std::array<int, 3> dup_sids = {0, 1, 0};
        std::vector<i32> acts_g(3U * static_cast<std::size_t>(kCap), 0);
        if (!expect_throws_ex.template operator()<std::logic_error>(
                [&]() {
                    (void)sp_g
                        .step_fused_group_and_pack_pub_fast(sids.data(), 3, acts_g.data(), kCap);
                },
                "unconfigured step_fused_group_and_pack_pub_fast"
            )) {
            return false;
        }
        sp_g.configure_step_defaults(buckets, kDefaultPayoffPl120);
        if (!expect_throws_ex.template operator()<std::out_of_range>(
                [&]() {
                    (void)load_slot_k(sp_g, 0, 0, 160, -1, 0x148E3000ULL);
                },
                "load_stage2_wave_ragged min_bucket < 0"
            ) ||
            !expect_throws_ex.template operator()<std::out_of_range>(
                [&]() {
                    (void)load_slot_k(sp_g, 0, 0, 160, kCap + 1, 0x148E3000ULL);
                },
                "load_stage2_wave_ragged min_bucket > cap"
            )) {
            return false;
        }
        (void)load_slot_k(sp_g, 0, 0, 160, 0, 0x148E3000ULL);
        (void)load_slot_k(sp_g, 1, 1, 160, 0, 0x148E3000ULL);
        // Slot 2 intentionally left unloaded.
        if (!expect_throws_ex.template operator()<std::invalid_argument>(
                [&]() {
                    (void)sp_g
                        .step_fused_group_and_pack_pub_fast(sids.data(), 0, acts_g.data(), kCap);
                },
                "n_slots == 0"
            ) ||
            !expect_throws_ex.template operator()<std::invalid_argument>(
                [&]() {
                    (void)sp_g
                        .step_fused_group_and_pack_pub_fast(sids.data(), 4, acts_g.data(), kCap);
                },
                "n_slots == 4"
            ) ||
            !expect_throws_ex.template operator()<std::invalid_argument>(
                [&]() {
                    (void)sp_g.step_fused_group_and_pack_pub_fast(
                        dup_sids.data(),
                        3,
                        acts_g.data(),
                        kCap
                    );
                },
                "duplicate slot_ids"
            ) ||
            !expect_throws_ex.template operator()<std::logic_error>(
                [&]() {
                    (void)sp_g
                        .step_fused_group_and_pack_pub_fast(sids.data(), 3, acts_g.data(), kCap);
                },
                "unloaded slot 2"
            ) ||
            !expect_throws_ex.template operator()<std::invalid_argument>(
                [&]() {
                    (void)
                        sp_g.step_fused_group_and_pack_pub_fast(sids.data(), 2, acts_g.data(), 10);
                },
                "action_stride too small"
            ) ||
            !expect_throws_ex.template operator()<std::invalid_argument>(
                [&]() {
                    (void)sp_g.coalesce_slots_flat_pub_u32(sids.data(), 0, 64);
                },
                "coalesce n_slots == 0"
            ) ||
            !expect_throws_ex.template operator()<std::invalid_argument>(
                [&]() {
                    (void)sp_g.coalesce_slots_flat_pub_u32(dup_sids.data(), 3, 256);
                },
                "coalesce duplicate slot_ids"
            ) ||
            !expect_throws_ex.template operator()<std::logic_error>(
                [&]() {
                    (void)sp_g.coalesce_slots_flat_pub_u32(sids.data(), 3, 512);
                },
                "coalesce unloaded slot 2"
            ) ||
            !expect_throws_ex.template operator()<std::out_of_range>(
                [&]() {
                    (void)sp_g.coalesce_slots_flat_pub_u32(sids.data(), 2, 16);
                },
                "coalesce dst_bucket too small"
            )) {
            return false;
        }
    }

    auto verify_slot_pub_active_and_tail = [](const SearchSlotBank& ref_bk,
                                              const SearchSlotBank& got_bk,
                                              int ply,
                                              int k,
                                              const char* tag) -> bool {
        if (ref_bk.n_active != got_bk.n_active ||
            std::memcmp(ref_bk.active.ptr, got_bk.active.ptr, static_cast<std::size_t>(kCap)) !=
                0 ||
            std::memcmp(ref_bk.latched.ptr, got_bk.latched.ptr, static_cast<std::size_t>(kCap)) !=
                0 ||
            std::memcmp(
                ref_bk.leaf_util.ptr,
                got_bk.leaf_util.ptr,
                static_cast<std::size_t>(kCap) * sizeof(float)
            ) != 0 ||
            std::memcmp(
                ref_bk.leaf_util4.ptr,
                got_bk.leaf_util4.ptr,
                static_cast<std::size_t>(kCap) * 4U * sizeof(float)
            ) != 0 ||
            std::memcmp(
                ref_bk.leaf_rank4.ptr,
                got_bk.leaf_rank4.ptr,
                static_cast<std::size_t>(kCap) * 4U * sizeof(float)
            ) != 0) {
            std::fprintf(
                stderr,
                "FAIL[TEST 32 %s ply=%d slot=%d]: active/latched/leaf_util mismatch\n",
                tag,
                ply,
                k
            );
            return false;
        }
        if (ref_bk.n_active <= 0) {
            return true;
        }
        const FlatPartBuffer& fr =
            *(ref_bk.cur_pub_buf != nullptr ? ref_bk.cur_pub_buf : &ref_bk.flat_pub);
        const FlatPartBuffer& fg =
            *(got_bk.cur_pub_buf != nullptr ? got_bk.cur_pub_buf : &got_bk.flat_pub);
        const auto& Lr = fr.layout;
        const auto& Lg = fg.layout;
        const u32* br = fr.flat_u32.ptr;
        const u32* bg = fg.flat_u32.ptr;
        const bool packed = Lg.packed_tok_pub;
        const bool has_ext = wire_has_tok_ext(Lg.wire_version);
        const bool has_cf = wire_has_cand_feat(Lg.wire_version);
        const std::size_t evu = static_cast<std::size_t>(Lg.max_events);

        // Map orig_lane -> pub_slot for ref and got, compare every active lane 0-bit.
        std::array<int, kCap> ref_pos{};
        std::array<int, kCap> got_pos{};
        ref_pos.fill(-1);
        got_pos.fill(-1);
        for (int i = 0; i < ref_bk.n_compacted; ++i) {
            const int orig = ref_bk.compact_mode ? ref_bk.active_orig_idx.ptr[i] : i;
            if (ref_bk.active.ptr[orig] != 0U) {
                ref_pos[static_cast<std::size_t>(orig)] = i;
            }
        }
        for (int i = 0; i < got_bk.n_compacted; ++i) {
            const int orig = got_bk.compact_mode ? got_bk.active_orig_idx.ptr[i] : i;
            if (got_bk.active.ptr[orig] != 0U) {
                got_pos[static_cast<std::size_t>(orig)] = i;
            }
        }
        for (int orig = 0; orig < ref_bk.n_lanes; ++orig) {
            const int rp = ref_pos[static_cast<std::size_t>(orig)];
            const int gp = got_pos[static_cast<std::size_t>(orig)];
            if ((rp >= 0) != (gp >= 0)) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 32 %s ply=%d slot=%d]: orig=%d active map mismatch (%d vs %d)\n",
                    tag,
                    ply,
                    k,
                    orig,
                    rp,
                    gp
                );
                return false;
            }
            if (rp < 0) {
                continue;
            }
            const auto ru = static_cast<std::size_t>(rp);
            const auto gu = static_cast<std::size_t>(gp);
            if (packed) {
                if (std::memcmp(
                        bg + Lg.maj_tok_meta_u16.start +
                            gu * static_cast<std::size_t>(kTokMetaU32Words),
                        br + Lr.maj_tok_meta_u16.start +
                            ru * static_cast<std::size_t>(kTokMetaU32Words),
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        bg + Lg.maj_tok_tile_u32.start +
                            gu * static_cast<std::size_t>(kTokTileU32Words),
                        br + Lr.maj_tok_tile_u32.start +
                            ru * static_cast<std::size_t>(kTokTileU32Words),
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d slot=%d]: packed tok mismatch orig=%d\n",
                        tag,
                        ply,
                        k,
                        orig
                    );
                    return false;
                }
            } else if (
                std::memcmp(
                    bg + Lg.maj_tok_u16.start + gu * 39U * 64U,
                    br + Lr.maj_tok_u16.start + ru * 39U * 64U,
                    39U * 128U * sizeof(u16)
                ) != 0
            ) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 32 %s ply=%d slot=%d]: tok_pub mismatch orig=%d\n",
                    tag,
                    ply,
                    k,
                    orig
                );
                return false;
            }
            if (has_ext &&
                std::memcmp(
                    bg + Lg.maj_tok_ext_u16.start +
                        gu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    br + Lr.maj_tok_ext_u16.start +
                        ru * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                ) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 32 %s ply=%d slot=%d]: tok_ext mismatch orig=%d\n",
                    tag,
                    ply,
                    k,
                    orig
                );
                return false;
            }
            if (has_cf &&
                std::memcmp(
                    bg + Lg.maj_cand_feat_u16.start +
                        gu * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    br + Lr.maj_cand_feat_u16.start +
                        ru * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                ) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 32 %s ply=%d slot=%d]: cand_feat mismatch orig=%d\n",
                    tag,
                    ply,
                    k,
                    orig
                );
                return false;
            }
            if (std::memcmp(
                    bg + Lg.maj_ev_u32.start + gu * evu,
                    br + Lr.maj_ev_u32.start + ru * evu,
                    evu * sizeof(u32)
                ) != 0 ||
                std::memcmp(
                    bg + Lg.maj_desc_bk_i8.start + gu * 32U * 4U,
                    br + Lr.maj_desc_bk_i8.start + ru * 32U * 4U,
                    32U * 16U
                ) != 0 ||
                bg[Lg.meta_i32.start + gu] != br[Lr.meta_i32.start + ru] ||
                bg[Lg.meta_i32.start + static_cast<std::size_t>(Lg.b_maj) + gu] !=
                    br[Lr.meta_i32.start + static_cast<std::size_t>(Lr.b_maj) + ru]) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 32 %s ply=%d slot=%d]: ev/desc/meta mismatch orig=%d\n",
                    tag,
                    ply,
                    k,
                    orig
                );
                return false;
            }
        }
        // Verify padded tail [got_bk.n_compacted .. Lg.b_maj) is strictly zeroed with lc == 1.
        for (int p = got_bk.n_compacted; p < Lg.b_maj; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            const auto* el_p = reinterpret_cast<const i32*>(bg + Lg.meta_i32.start);
            const auto* lc_p = reinterpret_cast<const i32*>(
                bg + Lg.meta_i32.start + static_cast<std::size_t>(Lg.b_maj)
            );
            if (el_p[pu] != 0 || lc_p[pu] != 1) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 32 %s ply=%d slot=%d]: tail meta bad at p=%d (el=%d lc=%d)\n",
                    tag,
                    ply,
                    k,
                    p,
                    el_p[pu],
                    lc_p[pu]
                );
                return false;
            }
            if (packed) {
                for (int w = 0; w < kTokTileU32Words; ++w) {
                    if (bg[Lg.maj_tok_tile_u32.start +
                           pu * static_cast<std::size_t>(kTokTileU32Words) +
                           static_cast<std::size_t>(w)] != 0U) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 32 %s ply=%d slot=%d]: dirty tail tok_tile at p=%d\n",
                            tag,
                            ply,
                            k,
                            p
                        );
                        return false;
                    }
                }
            } else {
                for (std::size_t w = 0U; w < 39U * 64U; ++w) {
                    if (bg[Lg.maj_tok_u16.start + pu * 39U * 64U + w] != 0U) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 32 %s ply=%d slot=%d]: dirty tail tok_pub at p=%d\n",
                            tag,
                            ply,
                            k,
                            p
                        );
                        return false;
                    }
                }
            }
        }
        return true;
    };

    // Helper: manual SoA reference coalesce for verifying coalesce_slots_flat_pub_u32 0-bit.
    auto verify_coalesce_parity = [](BeliefSearchPool& sp,
                                     const int* sids,
                                     int n_sl,
                                     int dst_bucket,
                                     const char* tag) -> bool {
        const FlatPartBuffer& got = sp.coalesce_slots_flat_pub_u32(sids, n_sl, dst_bucket);
        const FlatPartLayout L =
            compute_flat_part_layout(dst_bucket, 0, sp.wire_version(), sp.packed_tok_pub());
        std::vector<u32> ref(L.total_words, 0U);
        const bool packed = L.packed_tok_pub;
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool has_cf = wire_has_cand_feat(L.wire_version);
        const std::size_t evu = static_cast<std::size_t>(L.max_events);
        const auto dbu = static_cast<std::size_t>(dst_bucket);
        int off = 0;
        for (int k = 0; k < n_sl; ++k) {
            const auto& bk = sp.slot_bank(sids[k]);
            const int nr = (bk.n_active > 0) ? bk.n_compacted : 0;
            if (nr <= 0) {
                continue;
            }
            const FlatPartBuffer& sfb =
                *(bk.cur_pub_buf != nullptr ? bk.cur_pub_buf : &bk.flat_pub);
            const auto& Ls = sfb.layout;
            const u32* bs = sfb.flat_u32.ptr;
            const auto du = static_cast<std::size_t>(off);
            const auto nu = static_cast<std::size_t>(nr);
            if (packed) {
                std::memcpy(
                    ref.data() + L.maj_tok_meta_u16.start +
                        du * static_cast<std::size_t>(kTokMetaU32Words),
                    bs + Ls.maj_tok_meta_u16.start,
                    nu * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memcpy(
                    ref.data() + L.maj_tok_tile_u32.start +
                        du * static_cast<std::size_t>(kTokTileU32Words),
                    bs + Ls.maj_tok_tile_u32.start,
                    nu * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memcpy(
                    ref.data() + L.maj_tok_u16.start + du * 39U * 64U,
                    bs + Ls.maj_tok_u16.start,
                    nu * 39U * 128U * sizeof(u16)
                );
            }
            if (has_ext) {
                std::memcpy(
                    ref.data() + L.maj_tok_ext_u16.start +
                        du * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    bs + Ls.maj_tok_ext_u16.start,
                    nu * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memcpy(
                    ref.data() + L.maj_cand_feat_u16.start +
                        du * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    bs + Ls.maj_cand_feat_u16.start,
                    nu * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memcpy(
                ref.data() + L.maj_ev_u32.start + du * evu,
                bs + Ls.maj_ev_u32.start,
                nu * evu * sizeof(u32)
            );
            std::memcpy(
                ref.data() + L.maj_desc_bk_i8.start + du * 32U * 4U,
                bs + Ls.maj_desc_bk_i8.start,
                nu * 32U * 16U
            );
            std::memcpy(ref.data() + L.meta_i32.start + du, bs + Ls.meta_i32.start, nu * 4U);
            const auto* src_lc = reinterpret_cast<const i32*>(
                bs + Ls.meta_i32.start + static_cast<std::size_t>(Ls.b_maj)
            );
            auto* dst_lc = reinterpret_cast<i32*>(ref.data() + L.meta_i32.start + dbu);
            for (int i = 0; i < nr; ++i) {
                dst_lc[du + static_cast<std::size_t>(i)] =
                    std::max(src_lc[static_cast<std::size_t>(i)], 1);
            }
            off += nr;
        }
        auto* dst_lc = reinterpret_cast<i32*>(ref.data() + L.meta_i32.start + dbu);
        for (int i = off; i < dst_bucket; ++i) {
            dst_lc[static_cast<std::size_t>(i)] = 1;
        }
        if (got.layout.total_words != L.total_words ||
            std::memcmp(got.flat_u32.ptr, ref.data(), L.total_words * sizeof(u32)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[TEST 32 %s]: coalesce_slots_flat_pub_u32 0-bit mismatch\n",
                tag
            );
            return false;
        }
        return true;
    };

    // 2. Full 40+ ply matrix across (wv=6, wv=8) x (packed=false, packed=true), plus v7 check.
    struct ConfigCase {
        int wv;
        bool packed;
        int n_plies;
        const char* name;
    };

    const std::array<ConfigCase, 5> cases = {{
        {kWireVersionV72, false, 44, "v6_unpacked"},
        {kWireVersionV72, true, 44, "v6_packed"},
        {kTpuWireVersionV8, false, 44, "v8_unpacked"},
        {kTpuWireVersionV8, true, 44, "v8_packed"},
        {kWireVersionV73, false, 6, "v7_unpacked"},
    }};

    int total_asym_prevented = 0;
    int total_s4w_parallel_plies = 0;
    int total_coalesce_checks = 0;
    const std::array<int, 3> sids3 = {0, 1, 2};

    for (const ConfigCase& cc : cases) {
        BeliefSearchPool
            sp_ref(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), cc.wv, 3, cc.packed);
        BeliefSearchPool
            sp_unlk(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), cc.wv, 3, cc.packed);
        BeliefSearchPool
            sp_lock(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), cc.wv, 3, cc.packed);
        for (BeliefSearchPool* sp : {&sp_ref, &sp_unlk, &sp_lock}) {
            sp->set_vgrp(vgrp);
            sp->configure_step_defaults(buckets, kDefaultPayoffPl120);
        }

        auto reload_all = [&](u64 wseed) -> bool {
            for (int k = 0; k < 3; ++k) {
                const int b0 = (k < 2) ? 160 : 128;  // Slot 2 naturally fits in 128 (< 160)!
                const int nr = load_slot_k(sp_ref, k, k, b0, 0, wseed);
                const int nu = load_slot_k(sp_unlk, k, k, b0, 0, wseed);
                const int nl = load_slot_k(sp_lock, k, k, b0, kMaxInitBucket, wseed);
                if (nr != nu || nr != nl || nr <= 0 ||
                    sp_lock.slot_bank(k).active_pub_bucket != kMaxInitBucket) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s]: reload_all mismatch k=%d (%d,%d,%d) b=%d\n",
                        cc.name,
                        k,
                        nr,
                        nu,
                        nl,
                        sp_lock.slot_bank(k).active_pub_bucket
                    );
                    return false;
                }
                (void)sp_ref.pop_finished_roots(k);
                (void)sp_unlk.pop_finished_roots(k);
                (void)sp_lock.pop_finished_roots(k);
            }
            return true;
        };

        int reload_idx = 0;
        if (!reload_all(0x148E4000ULL + static_cast<u64>(cc.wv) * 31ULL)) {
            return false;
        }

        // Verify zero-malloc reuse + dirty_maj tail zeroing on coalesce_slots_flat_pub_u32!
        {
            const std::array<int, 2> sids2 = {0, 2};
            const u32* ptr1 =
                sp_lock.coalesce_slots_flat_pub_u32(sids2.data(), 2, 288).flat_u32.ptr;
            if (!verify_coalesce_parity(sp_lock, sids2.data(), 2, 288, cc.name)) {
                return false;
            }
            const u32* ptr2 =
                sp_lock.coalesce_slots_flat_pub_u32(sids2.data(), 1, 288).flat_u32.ptr;
            if (ptr1 != ptr2 || !verify_coalesce_parity(sp_lock, sids2.data(), 1, 288, cc.name)) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 32 %s]: coalesce_slots_flat_pub_u32 reallocated or dirty tail\n",
                    cc.name
                );
                return false;
            }
            total_coalesce_checks += 2;
        }

        std::vector<i32> acts_ref(static_cast<std::size_t>(kCap), 0);
        std::vector<i32> acts_unlk_2d(3U * static_cast<std::size_t>(kCap), 0);
        std::vector<i32> acts_lock_2d(3U * static_cast<std::size_t>(kCap), 0);

        for (int ply = 0; ply < cc.n_plies; ++ply) {
            int max_act_now = 0;
            int sum_act_now = 0;
            bool all_le48 = true;
            for (int k = 0; k < 3; ++k) {
                const int na = sp_ref.slot_bank(k).n_active;
                max_act_now = std::max(max_act_now, na);
                sum_act_now += na;
                if (na > BeliefSearchPool::kStepSerialMaxWork) {
                    all_le48 = false;
                }
            }
            if (max_act_now <= 0) {
                ++reload_idx;
                if (!reload_all(
                        0x148E4000ULL + static_cast<u64>(cc.wv) * 31ULL +
                        static_cast<u64>(reload_idx) * 101ULL
                    )) {
                    return false;
                }
                continue;
            }
            if (all_le48 && sum_act_now > BeliefSearchPool::kStepSerialMaxWork) {
                ++total_s4w_parallel_plies;
            }

            // Pick deterministic actions keyed by orig lane so ref, unlk, and lock take the EXACT
            // same candidate action per orig lane even when pub_slot indices differ across buckets!
            auto fill_slot_acts = [&](const SearchSlotBank& bk, i32* dst) {
                const int nc = bk.n_compacted;
                const FlatPartBuffer& fb =
                    *(bk.cur_pub_buf != nullptr ? bk.cur_pub_buf : &bk.flat_pub);
                const auto* lc_p = reinterpret_cast<const i32*>(
                    fb.flat_u32.ptr + fb.layout.meta_i32.start +
                    static_cast<std::size_t>(fb.layout.b_maj)
                );
                for (int i = 0; i < nc; ++i) {
                    const int orig = bk.compact_mode ? bk.active_orig_idx.ptr[i] : i;
                    const int lc = lc_p[static_cast<std::size_t>(i)];
                    dst[i] = (lc > 0) ? ((ply * 5 + orig) % lc) : 0;
                }
            };

            std::array<StepAndPackResult, 3> r_seq{};
            std::array<std::vector<i32>, 3> done_seq;
            for (int k = 0; k < 3; ++k) {
                const auto& bk_r = sp_ref.slot_bank(k);
                fill_slot_acts(bk_r, acts_ref.data());
                fill_slot_acts(
                    sp_unlk.slot_bank(k),
                    acts_unlk_2d.data() +
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(kCap)
                );
                fill_slot_acts(
                    sp_lock.slot_bank(k),
                    acts_lock_2d.data() +
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(kCap)
                );
                if (bk_r.n_active > 0) {
                    r_seq[static_cast<std::size_t>(k)] = sp_ref.step_wave_and_pack_pub_fast(
                        k,
                        acts_ref.data(),
                        bk_r.n_compacted,
                        true,
                        true,
                        true
                    );
                    done_seq[static_cast<std::size_t>(k)] = sp_ref.pop_finished_roots(k);
                }
            }

            const FusedStepGroupResult r_unlk = sp_unlk.step_fused_group_and_pack_pub_fast(
                sids3.data(),
                3,
                acts_unlk_2d.data(),
                kCap,
                true,
                true,
                false
            );
            const FusedStepGroupResult r_lock = sp_lock.step_fused_group_and_pack_pub_fast(
                sids3.data(),
                3,
                acts_lock_2d.data(),
                kCap,
                true,
                true,
                true
            );

            bool seq_asym = false;
            int seq_b_first = -1;
            int any_nonempty = 0;
            for (int k = 0; k < 3; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                const int exp_act = r_seq[ku].n_active;
                const int exp_bkt = (exp_act > 0) ? r_seq[ku].bucket : 0;
                if (exp_act > 0) {
                    ++any_nonempty;
                    if (seq_b_first < 0) {
                        seq_b_first = exp_bkt;
                    } else if (exp_bkt != seq_b_first) {
                        seq_asym = true;
                    }
                }
                const auto d_unlk = sp_unlk.pop_finished_roots(k);
                const auto d_lock = sp_lock.pop_finished_roots(k);
                if (r_unlk.n_active[k] != exp_act || r_unlk.slot_bucket[k] != exp_bkt ||
                    r_unlk.n_newly_done_roots[k] != static_cast<int>(done_seq[ku].size()) ||
                    d_unlk != done_seq[ku]) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d k=%d]: unlocked mismatch (%d,%d) vs (%d,%d)\n",
                        cc.name,
                        ply,
                        k,
                        r_unlk.n_active[k],
                        r_unlk.slot_bucket[k],
                        exp_act,
                        exp_bkt
                    );
                    return false;
                }
                if (r_lock.n_active[k] != exp_act ||
                    r_lock.n_newly_done_roots[k] != static_cast<int>(done_seq[ku].size()) ||
                    d_lock != done_seq[ku]) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d k=%d]: locked n_active/done mismatch\n",
                        cc.name,
                        ply,
                        k
                    );
                    return false;
                }
                if (exp_act > 0 && r_lock.slot_bucket[k] != r_lock.fused_bucket) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d k=%d]: locked bucket %d != fused_bucket %d\n",
                        cc.name,
                        ply,
                        k,
                        r_lock.slot_bucket[k],
                        r_lock.fused_bucket
                    );
                    return false;
                }
                if (exp_act == 0 && r_lock.slot_bucket[k] != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d k=%d]: empty slot had non-zero bucket %d\n",
                        cc.name,
                        ply,
                        k,
                        r_lock.slot_bucket[k]
                    );
                    return false;
                }
                if (!verify_slot_pub_active_and_tail(
                        sp_ref.slot_bank(k),
                        sp_unlk.slot_bank(k),
                        ply,
                        k,
                        "unlocked"
                    ) ||
                    !verify_slot_pub_active_and_tail(
                        sp_ref.slot_bank(k),
                        sp_lock.slot_bank(k),
                        ply,
                        k,
                        "locked"
                    )) {
                    return false;
                }
                // Full flat_u32 0-bit check for unlocked mode (identical bucket & slot ordering).
                if (exp_act > 0) {
                    const FlatPartBuffer& f_r = sp_ref.pack_slot_flat_pub_u32(k, exp_bkt);
                    const FlatPartBuffer& f_u = sp_unlk.pack_slot_flat_pub_u32(k, exp_bkt);
                    if (f_r.layout.total_words != f_u.layout.total_words ||
                        std::memcmp(
                            f_r.flat_u32.ptr,
                            f_u.flat_u32.ptr,
                            f_r.layout.total_words * sizeof(u32)
                        ) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 32 %s ply=%d k=%d]: unlocked full flat_u32 mismatch\n",
                            cc.name,
                            ply,
                            k
                        );
                        return false;
                    }
                }
            }
            if (r_lock.fused_ok != (any_nonempty > 0)) {
                std::fprintf(stderr, "FAIL[TEST 32 %s ply=%d]: fused_ok mismatch\n", cc.name, ply);
                return false;
            }
            if (seq_asym && r_lock.fused_ok) {
                ++total_asym_prevented;
            }
            // Spot-check coalesce_slots_flat_pub_u32 whenever 3-slot tail fits <= 160.
            int sum_pub = 0;
            for (int k = 0; k < 3; ++k) {
                const auto& bkl = sp_lock.slot_bank(k);
                sum_pub += (bkl.n_active > 0) ? bkl.n_compacted : 0;
            }
            if (sum_pub > 0 && sum_pub <= 160 && (ply % 7) == 0) {
                int dst_b = 160;
                for (const int bi : buckets) {
                    if (bi >= sum_pub) {
                        dst_b = bi;
                        break;
                    }
                }
                if (!verify_coalesce_parity(sp_lock, sids3.data(), 3, dst_b, cc.name)) {
                    return false;
                }
                ++total_coalesce_checks;
            }
        }
    }

    if (total_asym_prevented <= 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 32]: expected >=1 asymmetric bucket split prevented across (11,11,10) runs\n"
        );
        return false;
    }

    std::printf(
        "[TEST 32] Wave-148E step_fused_group_and_pack_pub_fast + coalesce_slots_flat_pub_u32 OK: "
        "v6/v7/v8 packed+unpacked 0-bit parity, asym_splits_prevented=%d, "
        "s4w_parallel_plies=%d, coalesce_checks=%d, guards=OK\n",
        total_asym_prevented,
        total_s4w_parallel_plies,
        total_coalesce_checks
    );
    return true;
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    if (!test_h3grp2_mlp() || !test_worlds_and_ura_dealin(tables_dir) ||
        !test_belief_search_pool(tables_dir) || !test_zero_copy_active_bucket_pub(tables_dir) ||
        !test_parallel_boot_pack_and_indexed(tables_dir) ||
        !test_extract_true_worlds_batch(tables_dir) || !test_step_wave_skip_hero_turn(tables_dir) ||
        !test_eval_open_leaves_vgrp(tables_dir) ||
        !test_pack_slot_flat_pub_indexed_zero_tail(tables_dir) ||
        !test_refine_non_riichi_yaku_penalty(tables_dir) ||
        !test_load_stage2_wave_ragged_parity_and_per_lane_max_ply(tables_dir) ||
        !test_workpool_spin_wakeup_correctness() || !test_compute_world_physics_batch(tables_dir) ||
        !test_configurable_num_slots_three_slot_isolation(tables_dir) ||
        !test_dirty_lanes_tail_zeroing_indexed_pub(tables_dir) ||
        !test_auto_step_forced_and_fused_step_pack_parity(tables_dir) ||
        !test_compact_swap_multi_bucket_drop_v72_v73_parity(tables_dir) ||
        !test_pass4_avx512_vgrp_and_fast_kyoku_latch_parity(tables_dir) ||
        !test_south4_west_exact_playout(tables_dir) ||
        !test_compact_mode_guards_and_analytical_rb_ura(tables_dir) ||
        !test_safebayes_riichi_capture_and_batch_encode(tables_dir) ||
        !test_wave7_constructive_tenpai_gumbel_and_temp_furiten(tables_dir) ||
        !test_wave9_last_discard_safebayes(tables_dir) ||
        !test_nwm_b2_cal_and_batch_conservation(tables_dir) ||
        !test_wave14_leak_sinkhorn_lastcopy_and_rules(tables_dir) ||
        !test_wave16_lean_conformance_guards() ||
        !test_wave18_open_yaku_constructive_tenpai_and_red5_b1(tables_dir) ||
        !test_wave27_omote_word3_and_true_ron_settlement(tables_dir) ||
        !test_wave30_open_atodzuke_coverage_no_argmax_pruning(tables_dir) ||
        !test_wave143a_rank_cube_root_seeds_parity() ||
        !test_wave148e_fused_group_step_and_coalesce(tables_dir)) {
        return 1;
    }
    std::printf("ALL BELIEF/SEARCH HOST TESTS PASSED\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL EXCEPTION: %s\n", e.what());
    return 1;
}
