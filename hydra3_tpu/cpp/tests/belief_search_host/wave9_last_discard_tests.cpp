#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_wave9_last_discard_safebayes(const std::string& tables_dir) {
    static_assert(std::is_trivially_copyable_v<RiichiSnapSlot>);

    static_assert(sizeof(RiichiSnapSlot) == sizeof(State) + 4U);
    if (!verify_wave9_last_discard_capture(tables_dir)) {
        return false;
    }
    if (!verify_wave9_last_discard_batch_encode(tables_dir)) {
        return false;
    }

    std::printf(
        "[TEST 24] Wave-9 Last-Discard (t_last->t) SafeBayes ExtEvalPool capture/call-clear/"
        "post-call-recapture/riichi-preserve/kyoku-clear + 0-byte backward parity + K=64 "
        "2-meld/kuikae/dama v6&v7 encode OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
