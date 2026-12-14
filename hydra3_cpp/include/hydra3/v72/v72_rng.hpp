#pragma once

#include <cmath>
#include <cstdint>

namespace hydra3::v72 {

#if defined(__CUDACC__)
#define HYDRA3_V72_RNG_HD __host__ __device__ __forceinline__
#else
#define HYDRA3_V72_RNG_HD inline
#endif

// Counter-based Random123 Philox-4x32-10 PRNG (Salmon et al., SC11).
// Every sampling coordinate (action, game, monotonic decision step, stream/rank/policy)
// occupies its own disjoint counter lane, eliminating XOR cancellation and Weyl-increment
// stream overlap across consecutive steps, games, ranks, and league policies.

enum class V72RngDomain : std::uint8_t {
    ActorRollout = 0U,
    LeagueOpponent = 1U,
    ForkAlt = 2U,
    ForkRollout = 3U,
    Eval = 4U,
    DistillTeacher = 5U,
    TvCapture = 6U,
    TvGather = 7U,
};

constexpr std::uint32_t make_v72_rng_stream(
    V72RngDomain domain,
    int gpu_rank,
    int policy_slot
) noexcept {
    return (static_cast<std::uint32_t>(domain) << 24U) |
        ((static_cast<std::uint32_t>(gpu_rank) & 0xFFU) << 16U) |
        (static_cast<std::uint32_t>(policy_slot) & 0xFFFFU);
}

struct Philox4x32Out {
    std::uint32_t v0;
    std::uint32_t v1;
    std::uint32_t v2;
    std::uint32_t v3;
};

HYDRA3_V72_RNG_HD void philox4x32_round(
    std::uint32_t& c0,
    std::uint32_t& c1,
    std::uint32_t& c2,
    std::uint32_t& c3,
    std::uint32_t k0,
    std::uint32_t k1
) noexcept {
    constexpr std::uint64_t kMul0 = 0xD2511F53ULL;
    constexpr std::uint64_t kMul1 = 0xCD9E8D57ULL;
    const std::uint64_t p0 = kMul0 * static_cast<std::uint64_t>(c0);
    const std::uint64_t p1 = kMul1 * static_cast<std::uint64_t>(c2);
    const std::uint32_t hi0 = static_cast<std::uint32_t>(p0 >> 32U);
    const std::uint32_t lo0 = static_cast<std::uint32_t>(p0);
    const std::uint32_t hi1 = static_cast<std::uint32_t>(p1 >> 32U);
    const std::uint32_t lo1 = static_cast<std::uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
}

HYDRA3_V72_RNG_HD Philox4x32Out philox4x32_10(
    std::uint32_t c0,
    std::uint32_t c1,
    std::uint32_t c2,
    std::uint32_t c3,
    std::uint32_t k0,
    std::uint32_t k1
) noexcept {
    constexpr std::uint32_t kWeyl0 = 0x9E3779B9U;
    constexpr std::uint32_t kWeyl1 = 0xBB67AE85U;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    return Philox4x32Out{c0, c1, c2, c3};
}

// Convert 32 random bits to a strictly open (0, 1) IEEE-754 float with exact 23-bit
// midpoint spacing in [2^-24, 1 - 2^-24]: (8388607 + 0.5f) is exact in 24-bit significand,
// so 0xFFFFFFFFu maps to 0.9999999403953552f (strictly < 1.0f), guaranteeing finite
// -log(-log(u)) Gumbel noise for all 2^32 uint32 inputs.
HYDRA3_V72_RNG_HD float philox_u01_open(std::uint32_t bits) noexcept {
    return (static_cast<float>(bits >> 9U) + 0.5F) * (1.0F / 8388608.0F);
}

HYDRA3_V72_RNG_HD std::uint32_t philox_u32(
    std::uint32_t action_idx,
    std::uint32_t game_idx,
    std::uint64_t rng_step,
    std::uint32_t stream_id,
    std::uint64_t run_seed
) noexcept {
    const std::uint32_t step_lo = static_cast<std::uint32_t>(rng_step);
    const std::uint32_t step_hi = static_cast<std::uint32_t>(rng_step >> 32U);
    const std::uint32_t k0 = static_cast<std::uint32_t>(run_seed) + step_hi * 0x9E3779B9U;
    const std::uint32_t k1 = static_cast<std::uint32_t>(run_seed >> 32U) + step_hi * 0xBB67AE85U;
    return philox4x32_10(action_idx, game_idx, step_lo, stream_id, k0, k1).v0;
}

HYDRA3_V72_RNG_HD float philox_uniform_open(
    std::uint32_t action_idx,
    std::uint32_t game_idx,
    std::uint64_t rng_step,
    std::uint32_t stream_id,
    std::uint64_t run_seed
) noexcept {
    const std::uint32_t step_lo = static_cast<std::uint32_t>(rng_step);
    const std::uint32_t step_hi = static_cast<std::uint32_t>(rng_step >> 32U);
    const std::uint32_t k0 = static_cast<std::uint32_t>(run_seed) + step_hi * 0x9E3779B9U;
    const std::uint32_t k1 = static_cast<std::uint32_t>(run_seed >> 32U) + step_hi * 0xBB67AE85U;
    const Philox4x32Out r = philox4x32_10(action_idx, game_idx, step_lo, stream_id, k0, k1);
    return philox_u01_open(r.v0);
}

HYDRA3_V72_RNG_HD float philox_gumbel(
    std::uint32_t action_idx,
    std::uint32_t game_idx,
    std::uint64_t rng_step,
    std::uint32_t stream_id,
    std::uint64_t run_seed
) noexcept {
    const float u = philox_uniform_open(action_idx, game_idx, rng_step, stream_id, run_seed);
#if defined(__CUDA_ARCH__)
    return -logf(-logf(u));
#else
    return -std::log(-std::log(u));
#endif
}

#undef HYDRA3_V72_RNG_HD

}  // namespace hydra3::v72
