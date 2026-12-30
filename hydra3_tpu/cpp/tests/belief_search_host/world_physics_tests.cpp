#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_compute_world_physics_batch(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);

    const RuleConfig& rules = sp.rules();
    if (!check_world_physics_fixtures(sp, rules)) {
        return false;
    }
    if (!check_world_physics_sampled_worlds(tables_dir, sp, rules)) {
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
