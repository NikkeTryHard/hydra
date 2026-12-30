#pragma once

namespace hydra3::tpu::v8 {

inline void compress_rank_cube_slice(
    const RankCubeBatchView& v,
    std::int32_t g0,
    std::int32_t g1
) noexcept {
    if (v.G <= 0 || !v.out_idx || !v.out_w || v.k_target < 1 || v.k_target > kMaxRankCubeTarget) {
        return;
    }
    detail::RootWorkspace ws;
    for (std::int32_t g = std::max<std::int32_t>(0, g0), hi = std::min(v.G, g1); g < hi; ++g) {
        detail::compress_root(v, g, ws);
    }
}

inline void compress_rank_cube_batch(
    const double* p_in,
    const double* phi_in,
    const std::uint8_t* valid_mask,
    const std::uint8_t* rare_mask,
    std::int32_t G,
    std::int32_t K,
    std::int32_t D,
    std::int32_t k_target,
    bool rank_cap_mode,
    std::int32_t prefix_k,
    double tol,
    std::uint64_t seed,
    std::int32_t num_threads,
    std::int32_t* out_idx,
    double* out_w,
    double* out_max_moment_err = nullptr,
    std::int32_t* out_effective_rank = nullptr,
    const std::uint64_t* root_seeds = nullptr
) {
    if (G <= 0 || !out_idx || !out_w || k_target < 1 || k_target > kMaxRankCubeTarget) {
        return;
    }
    const RankCubeBatchView view{
        p_in,
        phi_in,
        valid_mask,
        rare_mask,
        G,
        K,
        D,
        k_target,
        prefix_k,
        rank_cap_mode,
        tol,
        seed,
        out_idx,
        out_effective_rank,
        out_w,
        out_max_moment_err,
        root_seeds
    };
    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = std::max(1, std::min<int>(hw_raw > 0U ? static_cast<int>(hw_raw) : 1, 32));
    const int req_t = (num_threads <= 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);
    const int eff = std::min<int>(static_cast<int>(G), std::max(1, req_t));
    std::atomic<std::int64_t> next{0};
    const std::int64_t g_lim = static_cast<std::int64_t>(G);
    const std::int64_t ch = (eff <= 1)
        ? g_lim
        : std::clamp<std::int64_t>(g_lim / (static_cast<std::int64_t>(eff) * 4LL), 1LL, 4LL);
    auto work = [&]() noexcept {
        detail::RootWorkspace ws;
        for (std::int64_t lo = next.fetch_add(ch, std::memory_order_relaxed); lo < g_lim;
             lo = next.fetch_add(ch, std::memory_order_relaxed)) {
            for (std::int64_t g = lo, hi = std::min(lo + ch, g_lim); g < hi; ++g) {
                detail::compress_root(view, static_cast<std::int32_t>(g), ws);
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 1; t < eff; ++t) {
        try {
            ths.emplace_back(work);
        } catch (...) {
            break;
        }
    }
    work();
    for (std::thread& th : ths) {
        th.join();
    }
}

inline constexpr std::size_t kRankCubeWorldBytes = 4U * 37U;
inline constexpr std::size_t kRankCubePhysU32Stride = 3U * 4U;
inline constexpr std::size_t kRankCubeTokRows = 39U;
inline constexpr std::size_t kRankCubeTokCols = 128U;
inline constexpr std::size_t kRankCubeTokStride = kRankCubeTokRows * kRankCubeTokCols;

// Bit-exact C++ twin of hydra3_v8/joint_dfa_proposal.py::derive_joint_root_seed_u64.
inline std::uint64_t derive_joint_root_seed_u64(
    std::uint64_t base_seed,
    std::uint64_t root_uid
) noexcept {
    const std::uint64_t mix = root_uid * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    std::uint64_t s = base_seed ^ mix;
    return detail::splitmix64(s);
}

// Configuration for fused sparse settlement control + Stage-0 (and optional Stage-1) Rank-Cube.
// `seed` is the cube base seed (e.g. `seed_u64 ^ 0x43554245ULL` from `_runtime.py`): when
// `root_uids` is provided, Stage-0 uses `derive_joint_root_seed_u64(seed, root_uids[g])` and
// Stage-1 uses `rs0 ^ 0x9E3779B97F4A7C15ULL` for 0-ULP parity with `compress_worlds_two_stage_np`.
struct RankCubeStage0Config {
    double temp = 1.0;
    double tol = 1.0e-12;
    double payoff[4] = {1.0, 0.6, 0.0, -1.2};
    std::int32_t k0 = 32;
    std::int32_t k1 = 32;
    std::int32_t prefix_k = 16;
    std::uint64_t seed = 0ULL;
    bool rank_cap_mode = true;
    bool stage0_only = true;
};

struct RankCubeStage0Inputs {
    const std::uint8_t* w_raw = nullptr;
    const std::uint8_t* wv_raw = nullptr;
    const double* lw_final = nullptr;
    const std::uint32_t* phys_u32 = nullptr;
    const std::uint16_t* tok_h = nullptr;
    const std::int32_t* sl_faces = nullptr;
    const std::uint8_t* has_non_discard = nullptr;
    const std::uint64_t* root_uids = nullptr;
    std::int32_t G = 0;
    std::int32_t K_prop = 0;
    std::int32_t M_sl = 0;
};

struct RankCubeStage0Outputs {
    std::uint8_t* worlds_out = nullptr;
    std::uint8_t* wv_out = nullptr;
    double* weights_out = nullptr;
    double* p_norm_out = nullptr;
    double* ctrl_all_out = nullptr;
    double* ess_frac_out = nullptr;
    double* ess_slot0_out = nullptr;
    double* ess_hid0_out = nullptr;
    std::int32_t* idx_out = nullptr;
};

struct RankCubeStage2RecompInput {
    const std::uint8_t* w_raw = nullptr;
    const std::uint8_t* wv_raw = nullptr;
    const double* p_norm = nullptr;
    const double* ctrl_all = nullptr;
    const std::int32_t* global_roots = nullptr;
    const std::int32_t* local_roots = nullptr;
    const std::int32_t* surv_cols = nullptr;
    const std::uint64_t* root_seeds = nullptr;
    std::int32_t n_sel = 0;
    std::int32_t K_prop = 0;
    std::int32_t M_sl = 0;
    std::int32_t k0 = 32;
    std::int32_t k1 = 32;
    std::int32_t G_global = -1;
    std::int32_t G_local = -1;
    std::uint64_t seed = 0ULL;
    const std::uint8_t* valid_mask = nullptr;
};
}  // namespace hydra3::tpu::v8

namespace hydra3::tpu::v8 {
namespace detail {

inline constexpr std::size_t kTokSeatRowBase = 34U;
inline constexpr std::size_t kTokSeatColIsDealer = 4U;
inline constexpr std::size_t kTokSeatColScore = 12U;
inline constexpr std::size_t kTokMatchRow = 38U;
inline constexpr std::size_t kTokMatchColRoundProg = 7U;
inline constexpr std::size_t kTokMatchColHonba = 12U;
inline constexpr std::size_t kTokMatchColKyotaku = 13U;
inline constexpr int kMaxStackShortlist = 64;

inline float bf16_u16_to_f32(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

inline double rint_even_nonneg(double x) noexcept {
    if (!(x > 0.0) || !std::isfinite(x)) {
        return 0.0;
    }
    return std::nearbyint(x);
}

inline std::uint64_t face_to_bit(std::int32_t face) noexcept {
    return (face >= 0 && face < 34) ? (std::uint64_t{1} << static_cast<unsigned>(face)) : 0ULL;
}

inline double soft_placement_utility(
    double s0,
    double s1,
    double s2,
    double s3,
    double sigma,
    const double payoff[4]
) noexcept {
    auto pair_p = [sigma](double opp_s, double hero_s) noexcept {
        const double diff = (opp_s - hero_s) / sigma;
        const double z = std::exp(-std::abs(diff));
        return ((diff >= 0.0) ? 1.0 : z) / (1.0 + z);
    };
    const double p1 = pair_p(s1, s0);
    const double p2 = pair_p(s2, s0);
    const double p3 = pair_p(s3, s0);
    const double q1 = 1.0 - p1;
    const double q2 = 1.0 - p2;
    const double q3 = 1.0 - p3;
    const double r0 = q1 * q2 * q3;
    const double r1 = p1 * q2 * q3 + q1 * p2 * q3 + q1 * q2 * p3;
    const double r2 = p1 * p2 * q3 + p1 * q2 * p3 + q1 * p2 * p3;
    const double r3 = p1 * p2 * p3;
    return payoff[0] * r0 + payoff[1] * r1 + payoff[2] * r2 + payoff[3] * r3;
}

struct RootPublicState {
    double scores[4]{25000.0, 25000.0, 25000.0, 25000.0};
    std::int64_t mult[3]{4LL, 4LL, 4LL};
    double honba_pts = 0.0;
    double bonus_pts = 0.0;
    double sigma = 3750.0;
    double u_base = 0.0;
};

inline RootPublicState unpack_root_public_state(
    const std::uint16_t* tok_g,
    const double payoff[4]
) noexcept {
    RootPublicState st;
    double round_prog = 0.5;
    if (tok_g != nullptr) {
        for (std::size_t s = 0U; s < 4U; ++s) {
            const double raw = static_cast<double>(
                bf16_u16_to_f32(tok_g[(kTokSeatRowBase + s) * kRankCubeTokCols + kTokSeatColScore])
            );
            st.scores[s] = raw * 100000.0;
        }
        for (std::size_t o = 0U; o < 3U; ++o) {
            const float is_d = bf16_u16_to_f32(
                tok_g[(kTokSeatRowBase + 1U + o) * kRankCubeTokCols + kTokSeatColIsDealer]
            );
            st.mult[o] = (is_d > 0.5f) ? 6LL : 4LL;
        }
        const double honba = rint_even_nonneg(
            static_cast<double>(
                bf16_u16_to_f32(tok_g[kTokMatchRow * kRankCubeTokCols + kTokMatchColHonba])
            ) *
            8.0
        );
        const double kyotaku = rint_even_nonneg(
            static_cast<double>(
                bf16_u16_to_f32(tok_g[kTokMatchRow * kRankCubeTokCols + kTokMatchColKyotaku])
            ) *
            4.0
        );
        st.honba_pts = honba * 300.0;
        st.bonus_pts = st.honba_pts + kyotaku * 1000.0;
        const double rp_raw = static_cast<double>(
            bf16_u16_to_f32(tok_g[kTokMatchRow * kRankCubeTokCols + kTokMatchColRoundProg])
        );
        round_prog = std::isfinite(rp_raw) ? std::clamp(rp_raw, 0.0, 1.0) : 0.5;
    }
    st.sigma = 1500.0 + 4500.0 * (1.0 - round_prog);
    st.u_base = soft_placement_utility(
        st.scores[0],
        st.scores[1],
        st.scores[2],
        st.scores[3],
        st.sigma,
        payoff
    );
    return st;
}
}  // namespace detail
}  // namespace hydra3::tpu::v8
