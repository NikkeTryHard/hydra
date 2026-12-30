#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_compact_mode_guards_and_analytical_rb_ura(const std::string& tables_dir) {
    H3Grp2Mlp vgrp{};

    {
        std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
        for (std::size_t i = 0U; i < flat.size(); ++i) {
            const u64 h = splitmix64(0x483347525032ULL + static_cast<u64>(i));
            const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
            flat[i] = u * 0.65F;
        }
        vgrp.set_flat_weights(flat.data(), flat.size());
    }
    if (!verify_compact_mode_guards(tables_dir, vgrp)) {
        return false;
    }
    if (!verify_analytical_rb_ura(tables_dir, vgrp)) {
        return false;
    }

    std::printf(
        "[TEST 21] compact_mode fail-closed logic_error guards (5/5) + exact Analytical RB-Ura "
        "(Riichi Tsumo, tobi-crossing, Riichi Ron, Kiriage, pending-Ron Pass, multi-kan fallback "
        "<= 1e-5 vs brute-force) OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
