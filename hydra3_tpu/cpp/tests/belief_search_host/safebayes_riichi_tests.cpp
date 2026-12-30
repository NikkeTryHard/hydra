#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_safebayes_riichi_capture_and_batch_encode(const std::string& tables_dir) {
    static_assert(std::is_trivially_copyable_v<RiichiSnapSlot>);

    static_assert(sizeof(RiichiSnapSlot) == sizeof(State) + 4U);
    if (!verify_riichi_snap_scrub_zero_leak(tables_dir)) {
        return false;
    }
    if (!verify_ext_eval_riichi_transitions(tables_dir)) {
        return false;
    }
    if (!verify_safebayes_riichi_live_capture_and_synthetic(tables_dir)) {
        return false;
    }

    std::printf(
        "[TEST 22] SafeBayes RiichiSnapSlot zero-leak scrub + live ExtEvalPool capture/ankan/"
        "kyoku-clear/2-step + K=64 SWAR v6/v7 batch encode + Hand A/B & post-t_R furiten OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
