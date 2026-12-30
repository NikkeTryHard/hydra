// Standalone host unit test & microbenchmark for v8_search_select_batch.hpp:
// 1. select_halving_survivors_batch_f64: keep_k, pin_incumbent T/F, exact ties, zero-weight
//    uniform fallback, residual CV, leakage-aware & margin-gate halving, 1T == 4T, OOB guards.
// 2. select_final_actions_batch_f64: plain God-Equation, MP-Leakage piKL (det T/F, Defect #1
//    negative q_tilde continuous tilt, Defect #4 stoch_flipped, small-tilt Bregman KL, GGSE blend),
//    Constant-Sum Margin Gate (blocking/allowing, Defect #2 KL anchor, GGSE), pure GGSE,
//    prior_kl_floor < 0, paired CRN SE with partial NaN worlds & CV, zero/neg/NaN weights, 1T == 4T.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "tests/v8_search_select_host/host_tests.hpp"
#include "v8_search_select_batch.hpp"

using namespace hydra3_tpu_tests::v8_search_select_host;

int main() {
    test_halving_survivors();
    test_final_actions_all_regimes();
    bench_and_mt_determinism();
    return 0;
}
