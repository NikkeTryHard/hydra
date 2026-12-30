// Per-seat draw queues (KoutaChan/Epsilon CRN) CPU/CUDA parity, overflow
// stress, marginal uniformity, and paired Chi/Pon fork synchronization tests.
#include "cuda_parity_support.cuh"

using namespace cuda_parity_test;

int main(int argc, char** argv) {
    const std::string tables_dir = argc > 1 ? argv[1] : "mahcu/assets";
    mahcu::TableSet tables;
    std::string error;
    if (!mahcu::load_tables(tables_dir, tables, error)) {
        std::printf("tables: %s\n", error.c_str());
        return 1;
    }

    if (!run_self_play_2048_parity(tables.view)) {
        return 1;
    }
    if (!run_forced_meld_kan_overflow_stress(tables.view)) {
        return 1;
    }
    if (!run_zero_call_identity_test(tables.view)) {
        return 1;
    }
    if (!run_marginal_uniformity_100k(tables.view)) {
        return 1;
    }
    if (!run_chi_pon_crn_sync_test(tables.view)) {
        return 1;
    }

    std::printf("ALL PER-SEAT DRAW QUEUE PARITY, UNIFORMITY, AND CRN SYNC TESTS PASSED!\n");
    return 0;
}
