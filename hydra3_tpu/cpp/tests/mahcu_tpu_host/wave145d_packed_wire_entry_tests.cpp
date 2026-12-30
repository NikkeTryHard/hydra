#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_wave145d_packed_tok_pub_wiring(const std::string& tables_dir) {
    std::size_t ref_tw_init = 0U;
    std::size_t pk_tw_init = 0U;
    double sp_ratio = 0.0;
    int sp_bucket_drops = 0;
    std::size_t r1_ref_total = 0U;
    std::size_t r1_pk_total = 0U;
    int total_tv_captured = 0;
    if (!verify_wave145d_packed_wire_part1(
            tables_dir,
            ref_tw_init,
            pk_tw_init,
            sp_ratio,
            sp_bucket_drops
        )) {
        return false;
    }
    if (!verify_wave145d_packed_wire_part2(
            tables_dir,
            r1_ref_total,
            r1_pk_total,
            total_tv_captured
        )) {
        return false;
    }
    std::printf(
        "[TEST 43] Wave-145D packed_tok_pub wiring OK: "
        "BeliefSearchPool(40p, 0-bit, tw=%zu->%zu %.2fx, bdrops=%d, v6+v8+boot+idx) + "
        "MahCuTpuPool(B=64x20, 0-bit raw1+rawK4+league+v8, tw=%zu->%zu, TV_captured=%d 0-bit)\n",
        ref_tw_init,
        pk_tw_init,
        sp_ratio,
        sp_bucket_drops,
        r1_ref_total,
        r1_pk_total,
        total_tv_captured
    );
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
