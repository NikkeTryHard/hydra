#pragma once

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

namespace hydra3_tpu_tests::belief_search_host {
using namespace hydra3::tpu_host;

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

bool approx(float a, float b, float tol = 1.0e-5F) noexcept;
H3Grp2Mlp make_test_vgrp();
bool test_h3grp2_mlp();
bool check_conservation_and_riichi(
    const Tables& tables,
    const State& st,
    const SampledWorldsResult& res
);
bool test_worlds_and_ura_dealin(const std::string& tables_dir);
bool test_belief_search_pool(const std::string& tables_dir);
bool compare_flat_pub_lanes(
    const FlatPartBuffer& fb,
    const SearchSlotBank& ref_bk,
    int bucket,
    int n_ref_lanes,
    const char* tag
);
bool test_zero_copy_active_bucket_pub(const std::string& tables_dir);
bool test_parallel_boot_pack_and_indexed(const std::string& tables_dir);
bool test_extract_true_worlds_batch(const std::string& tables_dir);
bool test_step_wave_skip_hero_turn(const std::string& tables_dir);
bool test_eval_open_leaves_vgrp(const std::string& tables_dir);
bool test_pack_slot_flat_pub_indexed_zero_tail(const std::string& tables_dir);
bool test_refine_non_riichi_yaku_penalty(const std::string& tables_dir);
bool test_load_stage2_wave_ragged_parity_and_per_lane_max_ply(const std::string& tables_dir);
bool test_workpool_spin_wakeup_correctness();
UnpackedWorldPhys unpack_world_phys(const u32* w) noexcept;
bool test_compute_world_physics_batch(const std::string& tables_dir);
bool test_configurable_num_slots_three_slot_isolation(const std::string& tables_dir);
bool test_dirty_lanes_tail_zeroing_indexed_pub(const std::string& tables_dir);
bool test_auto_step_forced_and_fused_step_pack_parity(const std::string& tables_dir);
bool test_compact_swap_multi_bucket_drop_v72_v73_parity(const std::string& tables_dir);
bool test_pass4_avx512_vgrp_and_fast_kyoku_latch_parity(const std::string& tables_dir);
bool test_south4_west_exact_playout(const std::string& tables_dir);
bool test_compact_mode_guards_and_analytical_rb_ura(const std::string& tables_dir);
bool test_safebayes_riichi_capture_and_batch_encode(const std::string& tables_dir);
bool test_wave7_constructive_tenpai_gumbel_and_temp_furiten(const std::string& tables_dir);
bool test_wave9_last_discard_safebayes(const std::string& tables_dir);
bool test_nwm_b2_cal_and_batch_conservation(const std::string& tables_dir);
bool test_wave14_leak_sinkhorn_lastcopy_and_rules(const std::string& tables_dir);
bool test_wave16_lean_conformance_guards();
bool test_wave18_open_yaku_constructive_tenpai_and_red5_b1(const std::string& tables_dir);
bool test_wave27_omote_word3_and_true_ron_settlement(const std::string& tables_dir);
bool test_wave30_open_atodzuke_coverage_no_argmax_pruning(const std::string& tables_dir);
bool test_wave143a_rank_cube_root_seeds_parity();
bool test_wave148e_fused_group_step_and_coalesce(const std::string& tables_dir);
bool check_world_physics_fixtures(BeliefSearchPool& sp, const RuleConfig& rules);
bool check_world_physics_sampled_worlds(
    const std::string& tables_dir,
    BeliefSearchPool& sp,
    const RuleConfig& rules
);
bool check_pass4_avx512_mlp_parity(const H3Grp2Mlp& vgrp);
bool check_pass4_fast_kyoku_latch_parity(const std::string& tables_dir, const H3Grp2Mlp& vgrp);
bool verify_compact_mode_guards(const std::string& tables_dir, const H3Grp2Mlp& vgrp);
bool verify_analytical_rb_ura(const std::string& tables_dir, const H3Grp2Mlp& vgrp);
bool verify_riichi_snap_scrub_zero_leak(const std::string& tables_dir);
bool verify_ext_eval_riichi_transitions(const std::string& tables_dir);
bool verify_safebayes_riichi_live_capture_and_synthetic(const std::string& tables_dir);
bool verify_wave7_gumbel_and_temporary_furiten(const Tables& tb, const RuleConfig& rules, int K);
bool verify_wave9_last_discard_capture(const std::string& tables_dir);
bool verify_wave9_last_discard_batch_encode(const std::string& tables_dir);
bool verify_wave14_pending_and_kan(BeliefSearchPool& sp, const Tables& tb, const RuleConfig& rules);
bool verify_wave14_sinkhorn_and_last_copy(const Tables& tb);
bool verify_wave14_nagashi_pao_and_snap(
    const std::string& tables_dir,
    BeliefSearchPool& sp,
    const Tables& tb,
    const RuleConfig& rules,
    const H3Grp2Mlp& vgrp
);
bool verify_wave18_open_yaku_archetypes(
    const std::string& tables_dir,
    BeliefSearchPool& sp,
    const Tables& tb,
    const RuleConfig& rules,
    std::vector<State>& arch_states,
    int& total_checked,
    int& con_red5_hits,
    int& con_5m_hands,
    int& raw_red5_hits
);
bool verify_wave18_wave21a_wave22b_regressions(const Tables& tb, const RuleConfig& rules);
bool verify_wave18_wave24_speed_kernels(
    BeliefSearchPool& sp,
    const Tables& tb,
    const RuleConfig& rules,
    const std::vector<State>& arch_states,
    int& parity_worlds_checked,
    int& non_riichi_cmask_hits
);
bool verify_slot_pub_active_and_tail(
    const SearchSlotBank& ref_bk,
    const SearchSlotBank& got_bk,
    int ply,
    int k,
    const char* tag
);
bool verify_coalesce_parity(
    BeliefSearchPool& sp,
    const int* sids,
    int n_sl,
    int dst_bucket,
    const char* tag
);

template <typename Ex, typename Fn>
bool expect_throws_ex(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const Ex&) {
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL[TEST 32]: %s threw unexpected exception: %s\n", label, e.what());
        return false;
    }
    std::fprintf(stderr, "FAIL[TEST 32]: %s did not throw expected exception\n", label);
    return false;
}
}  // namespace hydra3_tpu_tests::belief_search_host
