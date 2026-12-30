#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_wave64a_summary(
    int split_mm,
    int gids_mm,
    int comb_mm,
    int rk_mm,
    int stats_mm,
    int spin_mm,
    int ovf_mm,
    int exc_mm,
    const int seen_regime[4],
    u32 kyoku_cnt37,
    u32 term_cnt37,
    int n_strag_total37,
    u32 ev_trunc_total37
) {
    (void)split_mm;
    (void)gids_mm;
    (void)comb_mm;
    (void)rk_mm;
    (void)stats_mm;
    (void)spin_mm;
    (void)ovf_mm;
    (void)exc_mm;
    (void)seen_regime;
    (void)kyoku_cnt37;
    (void)term_cnt37;
    (void)n_strag_total37;
    (void)ev_trunc_total37;
    std::printf(
        "[TEST 37] Wave-64A 1-barrier 3-opp split & rollout_spin_us OK: "
        "split_mm=%d gids_mm=%d comb_mm=%d rk_mm=%d stats_mm=%d spin_mm=%d "
        "ovf_mm=%d exc_mm=%d regimes=(%d,%d,%d,%d) kyoku=%u term=%u "
        "n_strag=%d ev_trunc=%u\n",
        split_mm,
        gids_mm,
        comb_mm,
        rk_mm,
        stats_mm,
        spin_mm,
        ovf_mm,
        exc_mm,
        seen_regime[0],
        seen_regime[1],
        seen_regime[2],
        seen_regime[3],
        kyoku_cnt37,
        term_cnt37,
        n_strag_total37,
        ev_trunc_total37
    );
    if (split_mm != 0 || gids_mm != 0 || comb_mm != 0 || rk_mm != 0 || stats_mm != 0 ||
        spin_mm != 0 || ovf_mm != 0 || exc_mm != 0 || seen_regime[0] == 0 || seen_regime[1] == 0 ||
        seen_regime[2] == 0 || seen_regime[3] == 0 || term_cnt37 == 0U || n_strag_total37 == 0) {
        std::fprintf(
            stderr,
            "FAIL: TEST 37 Wave-64A 3-opp check failed! "
            "split=%d gids=%d comb=%d rk=%d stats=%d spin=%d ovf=%d exc=%d "
            "regimes=(%d,%d,%d,%d) term=%u n_strag=%d\n",
            split_mm,
            gids_mm,
            comb_mm,
            rk_mm,
            stats_mm,
            spin_mm,
            ovf_mm,
            exc_mm,
            seen_regime[0],
            seen_regime[1],
            seen_regime[2],
            seen_regime[3],
            term_cnt37,
            n_strag_total37
        );
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
