// Pure-CPU bit-exact verification for Hydra3 v7.2 packed tok_pub wire (2,816 B/lane):
//   1. ABI size invariants + memset(0) cleared lane -> exact all-zero [39, 128].
//   2. Exhaustive 0-ULP arithmetic/LUT domains: div7, rec18, div3, TurnLut[0..31],
//      StepLut[0..255], col63 (0..136 x 1..136), col108, col104, and s3_zero_suited_green.
//   3. Extreme corner states: 13-wait Kokushi, 9-wait Chuuren, 4-kan, South-4/West/Oorasu,
//      public_view, terminal, v8 tok_ext, and V72SharedForV73 parity.
//   4. 10,000+ real simulated game states asserting 0 bit mismatches across >= 49,920,000 BF16s.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "mahcu/tables_io.hpp"
#include "mahcu_tpu_wire_packed.hpp"
#include "tests/tok_pub_packed_host/host_tests.hpp"

using namespace hydra3::tpu_host;
using namespace hydra3_tpu_tests::tok_pub_packed_host;

int main(int argc, char** argv) {
    const std::string tables_dir = resolve_tables_dir(argc, argv);
    TableSet tset;
    std::string err;
    if (!load_tables(tables_dir, tset, err)) {
        std::fprintf(stderr, "FAIL: load_tables(%s): %s\n", tables_dir.c_str(), err.c_str());
        return 1;
    }

    test_1_memset_zero();
    test_2_exhaustive_domains();
    test_3_extreme_corner_states(tset.view);
    test_4_simulated_10k_states(tset.view);
    std::printf("ALL TOK_PUB_PACKED HOST TESTS PASSED!\n");
    return 0;
}
