// Pure-CPU verification test for Hydra3 v7.2 MahCu TPU Host Pool:
//   1. Bit-exact parity (0 mismatches) vs reference encode_actor_tokens_v72 / encode_priv_tokens_v72.
//   2. Independent adjacent-game opening hand check (~3.87 shared tiles, Commit A).
//   3. Cross-kyoku CRN fork wall pairing (identical actions across kyoku boundary => identical next walls, Commit E P0.1).
//   4. Zero overflow under static max_TC = 16 * B + 2-cohort ping-pong throughput check.
//   12. TPU-4 regression: clone_crn_pairs stale termination flag reset + alias/bounds validation.
//   13. TPU-5 regression: compact_descriptors tight max_tc overflow + stale tail zeroing.
//   14. Per-seat draw queues: 100.00% Chi/Pon non-caller draw-sync on forks & 0 main-cohort drift.
//   15. VR-2 20-channel AIVAT: finiteness, zero-mean check, telescoping conservation, exact Ura/Kan.
//   16. VR-2 materialize_imag_deals & rollout capture: 136-tile conservation + bit-exact PrivQ wire.
//   17. TPU-DEF-1 live_wall kyoku-boundary detection + verified ds4_pts 100-pt unit contract.
//   18. B-2a same-turn ippatsu push + Pon-desynchronized river + dealer-order fallback parity.
//   19. B-2b opponent open/closed melds dora, ura-dora, and red-5 parity (fact_a=false & true).
//   20. B-2c strictly public Ryuuiisou guard v72_s3_full_perm_allowed (zero hidden-hand leak).
//   21. TPU-DEF-3 WorkPool::busy_ fail-fast nested & concurrent reentrancy guard.
//   35. Wave-52A fused pack+stage (flat_u32, split-BF16, 3opp, step_encode_and_pack) + C++ TV uniform_into parity.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "ext_eval_pool_tpu.hpp"
#include "mahcu_tpu_belief_search.hpp"
#include "mahcu_tpu_pool.hpp"
#include "tests/mahcu_tpu_host/host_tests.hpp"

using namespace hydra3::tpu_host;
using namespace hydra3_tpu_tests::mahcu_tpu_host;

int main(int argc, char** argv) try {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    constexpr int B = 512;
    MahCuTpuPool pool(tables_dir, B, 3, 8, 91000ULL, 0, 16);
    pool.reset_cohort(0, true);
    pool.reset_cohort(1, true);
    std::vector<u16> ref_pub(kTokenFloatsV72);
    std::vector<u16> ref_priv(kTokenCountV72 * kPrivTokenWidthV72);

    if (!test_opening_hand_shared_tiles(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_wire_bit_parity_v72(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_crn_fork_wall_pairing(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_multi_wave_fork_snap_freeze(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_factorization_a_privq_parity(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_layer2_stop_at_kyoku_freeze(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_oversampled_candidates_and_indexed_forks(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_black_called_aka5_meld_red_flag(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_crn_group_shared_quad_wall_and_reset_parity(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_chankan_red_safety_and_eval_quad_seed_parity(
            tables_dir,
            pool,
            B,
            ref_pub,
            ref_priv
        ) ||
        !test_wire_expansion_score_ladder_and_features(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_tpu4_clone_crn_pairs_stale_reset_guards(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_tpu5_compact_descriptors_overflow_tail_zeroing(
            tables_dir,
            pool,
            B,
            ref_pub,
            ref_priv
        ) ||
        !test_per_seat_queues_draw_sync(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_vr2_aivat_20channels_and_ura_kan(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_vr2_imag_deals_and_capture(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_tpu_def1_live_wall_kyoku_boundary(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_b2a_ippatsu_river_and_draw_order(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_b2b_opponent_meld_dora_and_red5(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_b2c_public_ryuuiisou_guard(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_tpu_def3_workpool_reentrancy_guard(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_prelaunch_bug_gate_regressions(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_stage2b_wire128_parity_and_dama_yaku(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_stage2b_zero_abi_slots_parity(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_stage_s4_wire73_gate_g2(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_s3_suit_equivariance_flush_d1(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_h3grp2_mlp_standalone_parity(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_vr3_imag_deal_anti_disjointness(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_vr3_aivat28_zero_mean_and_rollout(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_vr3_draw_cv37_unseen_accounting(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_infoset_leak_fuzzer(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_s3_permutation_equivariance_fuzzer(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_encode_belief_false_skip_parity(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_report5_wire8_breakthroughs(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_wave52a_fused_pack_stage_and_tv_uniform(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_wave57a_single_barrier_league_and_bridge(tables_dir, pool, B, ref_pub, ref_priv) ||
        !test_wave64a_single_barrier_3opp_split(tables_dir, pool, B, ref_pub, ref_priv)) {
        return 1;
    }

    if (!test_ext_eval_mixed_seat_patterns(tables_dir)) {
        return 1;
    }
    if (!test_ext_eval_hanchan_snap_exact_resume(tables_dir)) {
        return 1;
    }
    if (!test_search_slot_leaf_util4_invariants(tables_dir)) {
        return 1;
    }
    if (!test_step_defaults_and_scaled_threads_parity(tables_dir)) {
        return 1;
    }
    if (!test_wave143a_fix_c_primitives(tables_dir)) {
        return 1;
    }
    if (!test_wave145d_packed_tok_pub_wiring(tables_dir)) {
        return 1;
    }
    if (!test_wave146f_packed_tv_bridge(tables_dir)) {
        return 1;
    }
    if (!test_resample_unseen_wall_crn_forks(tables_dir)) {
        return 1;
    }

    std::printf("ALL MAHCU TPU HOST TESTS PASSED!\n");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", ex.what());
    return 1;
}
