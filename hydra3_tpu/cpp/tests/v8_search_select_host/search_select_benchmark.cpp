#include "tests/v8_search_select_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_search_select_host {

void bench_and_mt_determinism() {
    constexpr int kG = 64, kM = 4, kK = 64;
    const auto gu = static_cast<std::size_t>(kG), mu = static_cast<std::size_t>(kM),
               ku = static_cast<std::size_t>(kK);
    std::vector<double> lp(gu * mu), q(gu * mu * ku), qo(gu * 3U * mu * ku), w(gu * ku);
    std::vector<double> cvm(gu * mu), cvw(gu * mu * ku);
    std::vector<std::uint64_t> rs(gu);
    std::uint64_t rng = 0x1486CAFE00000042ULL;
    for (int g = 0; g < kG; ++g) {
        rs[static_cast<std::size_t>(g)] =
            derive_anti_gridlock_root_seed_u64(91000ULL, g, g & 3, 10);
        for (int k = 0; k < kK; ++k) {
            w[static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k)] = 0.2 + u01_test(rng);
        }
        for (int m = 0; m < kM; ++m) {
            const auto gm = static_cast<std::size_t>(g) * mu + static_cast<std::size_t>(m);
            lp[gm] = -0.3 * m - u01_test(rng);
            cvm[gm] = -0.05 * u01_test(rng);
            for (int k = 0; k < kK; ++k) {
                q[gm * ku + static_cast<std::size_t>(k)] = u01_test(rng) * 2.0 - 1.0;
                cvw[gm * ku + static_cast<std::size_t>(k)] = -0.1 * u01_test(rng);
                for (int o = 0; o < 3; ++o) {
                    qo[((static_cast<std::size_t>(g) * 3U + static_cast<std::size_t>(o)) * mu +
                        static_cast<std::size_t>(m)) *
                           ku +
                       static_cast<std::size_t>(k)] = u01_test(rng) * 2.0 - 1.0;
                }
            }
        }
    }
    SearchSelectBatchView in{
        lp.data(),
        q.data(),
        qo.data(),
        w.data(),
        cvm.data(),
        cvw.data(),
        nullptr,
        nullptr,
        nullptr,
        rs.data(),
        kG,
        kM,
        kK
    };
    SearchSelectConfig cfg{};
    cfg.mp_pikl_tau = 0.05;
    cfg.mp_pikl_leak_weight = 0.25;
    cfg.pin_incumbent = true;
    FinalOutBuf o1(kG), o4(kG);
    auto v1 = o1.view(), v4 = o4.view();
    select_final_actions_batch_f64(in, cfg, v1, 1);
    select_final_actions_batch_f64(in, cfg, v4, 4);
    req(o1 == o4, "final mp_pikl+CV 1T == 4T");

    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 200;
    std::int64_t chk = 0;
    for (int it = 0; it < kIters; ++it) {
        select_final_actions_batch_f64(in, cfg, v1, 1);
        chk += o1.pos[0];
    }
    const double us_1t =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
        kIters;
    req(chk >= 0, "bench chk");
    std::printf(
        "PASS v8_search_select_host | G=%d M=%d K=%d | 1T=%.2f us/batch (%.2f us/root)\n",
        kG,
        kM,
        kK,
        us_1t,
        us_1t / kG
    );
}

}  // namespace hydra3_tpu_tests::v8_search_select_host
