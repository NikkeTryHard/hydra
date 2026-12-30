// Standalone host test & benchmark for v8_rank_cube_batch.hpp:
// 1. Moment conservation (< 1e-12) across 128 Mahjong roots (K=192, D=12 -> 32, rank_cap T/F).
// 2. Monte Carlo marginal unbiasedness (40,000 seeds, K=16, D=4 -> 6, |z| < 4.0).
// 3. Bit-for-bit determinism (1T == 8T == 18T) + Lean #169 rare_mask stratified prefix invariant.
// 4. Edge cases (G=0, zero/NaN/-inf p, n_act<=k_target, D=0, r=1, duplicates, r>=k_target).
// 5. Microbenchmark: G=128, K=192, D=12, k_target=32 at 1T and auto MT.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "tests/v8_rank_cube_host/host_tests.hpp"
#include "v8_rank_cube_batch.hpp"

using namespace hydra3_tpu_tests::v8_rank_cube_host;

int main() {
    constexpr int kG = 128, kK = 192, kD = 12, kT = 32;
    const auto b = make_batch(kG, kK, kD, 0x20261227CAFEBABEULL);
    const double max_rel = test_moments(b, kT), max_z = test_unbiasedness();
    test_det_and_lean169(b, kT);
    test_edges();
    const auto [kahan_err, p03_z] = test_audit_regressions();
    const double ctrl_err = test_stage0_settlement_and_moments();
    test_stage2_recompression();
    RunOut o{std::vector<std::int32_t>(kG * kT), {}, std::vector<double>(kG * kT), {}};
    auto bench = [&](int thr, int iters) {
        for (int w = 0; w < 3; ++w) {
            invoke(b, kT, 7, static_cast<std::uint64_t>(w), thr, o);
        }
        const auto t0 = std::chrono::steady_clock::now();
        double chk = 0.0;
        for (int it = 0; it < iters; ++it) {
            invoke(b, kT, 7, static_cast<std::uint64_t>(it + 100), thr, o);
            chk += o.w[0];
        }
        req(chk > 0.0, "bench chk");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count() /
            iters;
    };
    const double ms1 = bench(1, 40), msm = bench(0, 120);
    std::printf(
        "PASS v8_rank_cube_host | G=%d K=%d D=%d -> %d | max_rel_err=%.3e | max_z=%.2f | "
        "kahan_err=%.3e | p03_z=%.2f | ctrl_err=%.3e | 1T=%.3f ms (%.2f us/root) | auto_MT=%.3f "
        "ms (%.2f us/root)\n",
        kG,
        kK,
        kD,
        kT,
        max_rel,
        max_z,
        kahan_err,
        p03_z,
        ctrl_err,
        ms1,
        ms1 * 1000.0 / kG,
        msm,
        msm * 1000.0 / kG
    );
    return 0;
}
