// Device/host differential test for the rule core.
//
// Both engines receive the same physical walls and the same actions. A single
// field difference is a rule bug, not an RNG difference, which is exactly what
// the CUDA port needs checked after every change.
#include <cstdio>
#include <string>

#include "mahcu/engine.hpp"
#include "mahcu/tables_io.hpp"
#include "parity_support.hpp"

int main(int argc, char** argv) {
    using namespace mahcu_parity_test;

    const std::string tables_dir = argc > 1 ? argv[1] : "mahcu/assets";
    mahcu::TableSet tables;
    std::string error;
    if (!mahcu::load_tables(tables_dir, tables, error)) {
        std::printf("tables: %s\n", error.c_str());
        return 1;
    }
    mahcu::EngineConfig config;
    if (!run_state_parity(tables.view, config)) {
        return 1;
    }
    if (!run_self_play_parity(tables, config)) {
        return 1;
    }
    const mahcu::u64 sp_seed = 20261123ULL;
    if (!run_external_step_parity(tables, config, sp_seed)) {
        return 1;
    }
    if (!run_illegal_action_parity(tables, config, sp_seed)) {
        return 1;
    }
    if (!run_lookahead_parity(tables, config, sp_seed)) {
        return 1;
    }
    return 0;
}
