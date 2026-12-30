#pragma once

namespace hydra3::tpu::v8 {

struct SearchSelectConfig {
    double tau = 0.025, prior_kl_floor = 0.0, mp_pikl_tau = 0.0, mp_pikl_leak_weight = 0.0,
           margin_gate_tau_m = -1.0, ggse_eps = 0.0;
    int keep_k = 2;
    bool mp_pikl_deterministic = false, pin_incumbent = false;
};

struct SearchSelectBatchView {
    const double *log_pi = nullptr, *q_acc = nullptr, *q_opps_acc = nullptr, *weights = nullptr,
                 *cv_mean = nullptr, *cv_worlds = nullptr;
    const std::int32_t *surv_in = nullptr, *surv_cnt = nullptr, *k_used = nullptr;
    const std::uint64_t* root_seeds = nullptr;
    int G = 0, M_max = 0, K_tot = 0;
};

struct SearchFinalSelectOut {
    std::int32_t* chosen_cand_pos = nullptr;
    double *ess_ratio = nullptr, *jensen_gap = nullptr, *crn_se = nullptr, *kl_div = nullptr,
           *chosen_leakage = nullptr;
    std::uint8_t *margin_blocked = nullptr, *stoch_flipped = nullptr;
};

inline std::uint64_t splitmix64_select(std::uint64_t x) noexcept {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

// Bit-exact C++ twin of search_v8_tpu.py::derive_anti_gridlock_root_seed.
inline std::uint64_t derive_anti_gridlock_root_seed_u64(
    std::uint64_t base_seed,
    std::uint64_t root_copy_id,
    std::int32_t hero_seat,
    std::uint64_t root_step = 0ULL
) noexcept {
    std::uint64_t h = splitmix64_select(base_seed);
    h = splitmix64_select(h ^ root_copy_id);
    h = splitmix64_select(h ^ (static_cast<std::uint64_t>(hero_seat & 3) * 0x9E3779B97F4A7C15ULL));
    return splitmix64_select(h ^ root_step);
}
}  // namespace hydra3::tpu::v8
