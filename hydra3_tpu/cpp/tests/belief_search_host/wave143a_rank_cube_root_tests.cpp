#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_wave143a_rank_cube_root_seeds_parity() {
    using hydra3::tpu::v8::compress_rank_cube_batch;

    constexpr int kG = 12;
    constexpr int kG0 = 5;
    constexpr int kG1 = kG - kG0;
    constexpr int kK = 64;
    constexpr int kD = 8;
    constexpr int kTarget = 16;

    std::vector<double> p_in(static_cast<std::size_t>(kG * kK), 0.0);
    std::vector<double> phi_in(static_cast<std::size_t>(kG * kK * kD), 0.0);
    std::vector<std::uint8_t> valid_mask(static_cast<std::size_t>(kG * kK), 1U);
    std::vector<std::uint8_t> rare_mask(static_cast<std::size_t>(kG * kK), 0U);
    std::vector<std::uint64_t> root_seeds(static_cast<std::size_t>(kG), 0ULL);

    for (int g = 0; g < kG; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        root_seeds[gu] = splitmix64(0x143AC0BE0000ULL + static_cast<u64>(g) * 17ULL);
        for (int k = 0; k < kK; ++k) {
            const auto gku = gu * static_cast<std::size_t>(kK) + static_cast<std::size_t>(k);
            const u64 h = splitmix64(0x143A0100ULL + static_cast<u64>(gku));
            valid_mask[gku] = ((k % 19) == 0 && g > 0) ? 0U : 1U;
            rare_mask[gku] = ((k % 7) == 0) ? 1U : 0U;
            p_in[gku] = (valid_mask[gku] != 0U)
                ? (0.05 + static_cast<double>(h & 0xFFFFULL) / 65536.0)
                : 0.0;
            for (int d = 0; d < kD; ++d) {
                const u64 hd = splitmix64(0x143A0200ULL + static_cast<u64>(gku * kD + d));
                phi_in[gku * static_cast<std::size_t>(kD) + static_cast<std::size_t>(d)] =
                    static_cast<double>(hd >> 11U) * (1.0 / 9007199254740992.0) - 0.5;
            }
        }
    }

    // 1. Single combined call with explicit per-root seeds.
    std::vector<std::int32_t> idx_full(static_cast<std::size_t>(kG * kTarget), -1);
    std::vector<double> w_full(static_cast<std::size_t>(kG * kTarget), 0.0);
    std::vector<double> err_full(static_cast<std::size_t>(kG), 0.0);
    std::vector<std::int32_t> rk_full(static_cast<std::size_t>(kG), 0);
    compress_rank_cube_batch(
        p_in.data(),
        phi_in.data(),
        valid_mask.data(),
        rare_mask.data(),
        kG,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        0xDEADBEEFULL,
        4,
        idx_full.data(),
        w_full.data(),
        err_full.data(),
        rk_full.data(),
        root_seeds.data()
    );

    // 2. Two split chunk calls ([0..kG0) and [kG0..kG)) with the same per-root seeds.
    std::vector<std::int32_t> idx_split(static_cast<std::size_t>(kG * kTarget), -1);
    std::vector<double> w_split(static_cast<std::size_t>(kG * kTarget), 0.0);
    std::vector<double> err_split(static_cast<std::size_t>(kG), 0.0);
    std::vector<std::int32_t> rk_split(static_cast<std::size_t>(kG), 0);
    compress_rank_cube_batch(
        p_in.data(),
        phi_in.data(),
        valid_mask.data(),
        rare_mask.data(),
        kG0,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        0x1111ULL,
        1,
        idx_split.data(),
        w_split.data(),
        err_split.data(),
        rk_split.data(),
        root_seeds.data()
    );
    compress_rank_cube_batch(
        p_in.data() + static_cast<std::size_t>(kG0 * kK),
        phi_in.data() + static_cast<std::size_t>(kG0 * kK * kD),
        valid_mask.data() + static_cast<std::size_t>(kG0 * kK),
        rare_mask.data() + static_cast<std::size_t>(kG0 * kK),
        kG1,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        0x2222ULL,
        2,
        idx_split.data() + static_cast<std::size_t>(kG0 * kTarget),
        w_split.data() + static_cast<std::size_t>(kG0 * kTarget),
        err_split.data() + static_cast<std::size_t>(kG0),
        rk_split.data() + static_cast<std::size_t>(kG0),
        root_seeds.data() + static_cast<std::size_t>(kG0)
    );

    if (std::memcmp(idx_full.data(), idx_split.data(), idx_full.size() * sizeof(std::int32_t)) !=
            0 ||
        std::memcmp(w_full.data(), w_split.data(), w_full.size() * sizeof(double)) != 0 ||
        std::memcmp(err_full.data(), err_split.data(), err_full.size() * sizeof(double)) != 0 ||
        std::memcmp(rk_full.data(), rk_split.data(), rk_full.size() * sizeof(std::int32_t)) != 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 31]: RankCubeBatchView::root_seeds 1-call vs split-chunk mismatch\n"
        );
        return false;
    }

    // 3. Default (root_seeds == nullptr) must match explicit legacy derivation bit-for-bit.
    constexpr std::uint64_t kBaseSeed = 0x5150FACE1234ULL;
    std::vector<std::uint64_t> legacy_seeds(static_cast<std::size_t>(kG), 0ULL);
    for (int g = 0; g < kG; ++g) {
        legacy_seeds[static_cast<std::size_t>(g)] = kBaseSeed ^
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(g)) *
             std::uint64_t{0x9E3779B97F4A7C15ULL});
    }
    std::vector<std::int32_t> idx_def(static_cast<std::size_t>(kG * kTarget), -1);
    std::vector<double> w_def(static_cast<std::size_t>(kG * kTarget), 0.0);
    std::vector<std::int32_t> idx_leg(static_cast<std::size_t>(kG * kTarget), -1);
    std::vector<double> w_leg(static_cast<std::size_t>(kG * kTarget), 0.0);
    compress_rank_cube_batch(
        p_in.data(),
        phi_in.data(),
        valid_mask.data(),
        rare_mask.data(),
        kG,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        kBaseSeed,
        2,
        idx_def.data(),
        w_def.data()
    );
    compress_rank_cube_batch(
        p_in.data(),
        phi_in.data(),
        valid_mask.data(),
        rare_mask.data(),
        kG,
        kK,
        kD,
        kTarget,
        true,
        8,
        1.0e-12,
        0ULL,
        2,
        idx_leg.data(),
        w_leg.data(),
        nullptr,
        nullptr,
        legacy_seeds.data()
    );
    if (std::memcmp(idx_def.data(), idx_leg.data(), idx_def.size() * sizeof(std::int32_t)) != 0 ||
        std::memcmp(w_def.data(), w_leg.data(), w_def.size() * sizeof(double)) != 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 31]: RankCubeBatchView default seed vs explicit legacy root_seeds mismatch\n"
        );
        return false;
    }

    std::printf(
        "[TEST 31] Wave-143A RankCubeBatchView::root_seeds 1-call vs split-chunk & legacy "
        "0-ULP parity OK (G=%d, K=%d, k_target=%d)\n",
        kG,
        kK,
        kTarget
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
