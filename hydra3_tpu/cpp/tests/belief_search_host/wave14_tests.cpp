#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_wave14_leak_sinkhorn_lastcopy_and_rules(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 256, 2);

    const H3Grp2Mlp vgrp = make_test_vgrp();

    sp.set_vgrp(vgrp);

    const Tables& tb = sp.tables();

    const RuleConfig rules = sp.rules();
    if (!verify_wave14_pending_and_kan(sp, tb, rules)) {
        return false;
    }
    if (!verify_wave14_sinkhorn_and_last_copy(tb)) {
        return false;
    }
    if (!verify_wave14_nagashi_pao_and_snap(tables_dir, sp, tb, rules, vgrp)) {
        return false;
    }

    std::printf(
        "[TEST 26] Wave-14 fixes: P0-1 pending_winners scrub & bit-exact world_phys_u32, "
        "4-kan claim guard, P1-1/P2-1 gauge-invariant 12-iter Sinkhorn, P1-2 zero +ln(2) 5m bias, "
        "Wave-12A cf==0 constructive tenpai, P1-3 Nagashi & Pao, P2-3 CRN salt invariance, "
        "P2-5 river overflow b1_cd1_u8, and get_hero_riichi_snaps(include_last_disc) OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
