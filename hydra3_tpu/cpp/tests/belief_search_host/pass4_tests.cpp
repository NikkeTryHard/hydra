#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_pass4_avx512_vgrp_and_fast_kyoku_latch_parity(const std::string& tables_dir) {
    // Part A: Transposed AVX-512 H3Grp2Mlp::eval_mlp_only vs reference scalar dot-product
    // (0-byte memcmp identity across 256 diverse states + copy/load_bytes round-trip).
    const H3Grp2Mlp vgrp = make_test_vgrp();
    if (!check_pass4_avx512_mlp_parity(vgrp)) {
        return false;
    }
    if (!check_pass4_fast_kyoku_latch_parity(tables_dir, vgrp)) {
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
