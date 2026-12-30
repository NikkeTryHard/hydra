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
#include "tests/belief_search_host/host_tests.hpp"
#include "v8_rank_cube_batch.hpp"

using namespace hydra3::tpu_host;
using namespace hydra3_tpu_tests::belief_search_host;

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
