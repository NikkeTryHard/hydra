// Minimal self-test for the core: table loading, hand predicates and shanten.
// The real behavioural gate is tests/parity_mahjax.py; this binary exists so
// the C++ build fails loudly before a Python process is involved.
#include <cstdio>
#include <string>

#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#include "test_core_support.hpp"

int main(int argc, char** argv) {
    const std::string directory = argc > 1 ? argv[1] : "mahcu/assets";
    mahcu::TableSet set;
    std::string error;
    if (!mahcu::load_tables(directory, set, error)) {
        std::printf("FAIL tables: %s\n", error.c_str());
        return 1;
    }
    const mahcu::Tables& tables = set.view;

    mahcu_selftest::run_core_basics(tables);
    mahcu_selftest::run_core_rulesets(tables);
    mahcu_selftest::run_core_wire_contracts(tables);
    mahcu_selftest::run_core_stage2b_offer(tables);
    mahcu_selftest::run_core_stage2b_plus(tables);

    if (mahcu_selftest::failures == 0) {
        std::printf("OK: core self-test passed\n");
        return 0;
    }
    return 1;
}
