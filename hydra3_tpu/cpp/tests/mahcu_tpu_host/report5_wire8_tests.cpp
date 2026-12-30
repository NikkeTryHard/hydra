#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_report5_wire8_breakthroughs(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
) {
    (void)tables_dir;
    (void)pool;
    (void)B;
    (void)ref_pub;
    (void)ref_priv;
    return [&]() -> int {
        static_assert(kTpuWireVersionV8 == 8 && kTpuMaxEventsV8 == 72 && kTpuV8ExtWidth == 16);
        TableSet ts34;
        std::string err34;
        if (!load_tables(tables_dir, ts34, err34)) {
            std::fprintf(stderr, "FAIL: TEST 34 load_tables failed: %s\n", err34.c_str());
            return 1;
        }
        const Tables& tbl34 = ts34.view;
        const RuleConfig rules34 = RuleConfig::tenhou_houou();
        V72EncodeMeta meta34{};
        meta34.privq_factorization_a = true;

        std::vector<State> live_v8_states;
        live_v8_states.reserve(200U);
        int v6_v8_mm_out = 0;
        int v8_ext_nonzero_out = 0;
        if (!verify_report5_wire8_pool_parity(
                tables_dir,
                tbl34,
                rules34,
                meta34,
                live_v8_states,
                v6_v8_mm_out,
                v8_ext_nonzero_out
            )) {
            return 1;
        }
        if (!verify_report5_wire8_features(
                tbl34,
                rules34,
                meta34,
                live_v8_states,
                v6_v8_mm_out,
                v8_ext_nonzero_out
            )) {
            return 1;
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
