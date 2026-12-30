// Standalone pure-CPU verification test for Hydra3 v7.2 Mortal v4 (`0308`) TPU host encoder:
//   1. Opening-hand obs shape, finiteness, tehai/rank/kyoku/shanten planes, and mask46 consistency.
//   2. Exact bit-for-bit transpose identity between nlc_layout=true [34, 1012] and false [1012, 34].
//   3. Quick-eval bypass for forced tsumogiri and non-decision states.
//   4. SP EV/tp/wp/ukeire channels on tenpai, 1-shanten, 2-shanten, and Pass-4A T<=cur_sh pruning.
//   5. Pass-1 decode, rule_based_agari_guard (with/without Tables), Step-2 Riichi, Pass-2 kan.
//   6. Multi-threaded MortalBatchEncoder vs single-threaded encode_mortal_single bit-exact parity.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "ext_mortal_tpu.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/round.hpp"
#include "mahcu/tables_io.hpp"
#include "tests/ext_mortal_host/host_tests.hpp"

using namespace hydra3_tpu_tests::ext_mortal_host;

int main(int argc, char** argv) try {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    TableSet tset{};
    std::string err;
    if (!load_tables(tables_dir, tset, err)) {
        std::fprintf(stderr, "FAIL: load_tables(%s): %s\n", tables_dir.c_str(), err.c_str());
        return 1;
    }
    const Tables& tables = tset.view;

    if (!test_opening_hands_and_mask(tables)) {
        return 1;
    }
    if (!test_nlc_vs_nchw_transpose(tables)) {
        return 1;
    }
    if (!test_quick_eval_bypass(tables)) {
        return 1;
    }
    if (!test_sp_ev_channels(tables)) {
        return 1;
    }
    if (!test_decode_agari_guard_and_pass2(tables)) {
        return 1;
    }
    if (!test_multithreaded_batch_parity(tables)) {
        return 1;
    }

    std::printf("ALL Mortal v4 TPU host tests PASSED!\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", e.what());
    return 1;
}
