#pragma once

#include "nb_common.hpp"
#include "nb_work_pool_cache.hpp"
#include "v8_joint_dfa_sampler.hpp"

namespace hydra3::tpu_nb {

static_assert(kJointDfaFaces == hydra3::v8_joint_dfa::kTileFaces);
static_assert(kJointDfaOpps == hydra3::v8_joint_dfa::kOpponents);

struct ThreadLocalJointDfaState {
    hydra3::v8_joint_dfa::JointDfaWorkspace ws{};
    hydra3::v8_joint_dfa::ScarcityPlan plan{};
};

inline ThreadLocalJointDfaState& get_tls_joint_dfa_state() {
    thread_local std::unique_ptr<ThreadLocalJointDfaState> state;
    if (!state) {
        state = std::make_unique<ThreadLocalJointDfaState>();
    }
    return *state;
}

inline std::uint64_t derive_joint_root_seed(std::uint64_t base_seed, int root_g) noexcept {
    std::uint64_t s = base_seed ^
        (static_cast<std::uint64_t>(root_g) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    return hydra3::v8_dfa::detail::splitmix64_next(s);
}

inline std::uint64_t derive_joint_chain_seed(std::uint64_t root_seed, int chain_idx) noexcept {
    std::uint64_t s = root_seed ^
        (static_cast<std::uint64_t>(chain_idx) * 0x94D049BB133111EBULL + 0x2545F4914F6CDD1DULL);
    return hydra3::v8_dfa::detail::splitmix64_next(s);
}

inline int joint_seat_complexity_rank(const hydra3::v8_joint_dfa::SeatSpec& s) noexcept {
    if (!s.tenpai_required && !s.use_tenpai_mixture) {
        return 0;
    }
    const bool needs_marked = (s.genbutsu_mask != 0ULL) ||
        (s.rc_o == hydra3::v8_joint_dfa::kMaxConcealed && (!s.allow_chiitoi || !s.allow_kokushi));
    return needs_marked ? 2 : 1;
}

inline std::array<std::uint8_t, kJointDfaOpps> choose_scarcity_seat_order(
    const hydra3::v8_joint_dfa::JointTableSpec& spec
) noexcept {
    std::array<std::uint8_t, kJointDfaOpps> ord = {0U, 1U, 2U};
    for (int i = 0; i < kJointDfaOpps; ++i) {
        for (int j = i + 1; j < kJointDfaOpps; ++j) {
            const auto ui = static_cast<std::size_t>(ord[static_cast<std::size_t>(i)]);
            const auto uj = static_cast<std::size_t>(ord[static_cast<std::size_t>(j)]);
            const int ri = joint_seat_complexity_rank(spec.seats[ui]);
            const int rj = joint_seat_complexity_rank(spec.seats[uj]);
            const bool swap_ij = (rj > ri) ||
                (rj == ri && spec.seats[uj].rc_o > spec.seats[ui].rc_o) ||
                (rj == ri && spec.seats[uj].rc_o == spec.seats[ui].rc_o && uj < ui);
            if (swap_ij) {
                const std::uint8_t tmp = ord[static_cast<std::size_t>(i)];
                ord[static_cast<std::size_t>(i)] = ord[static_cast<std::size_t>(j)];
                ord[static_cast<std::size_t>(j)] = tmp;
            }
        }
    }
    return ord;
}

inline std::uint64_t derive_joint_mode_seed(
    std::uint64_t base_seed,
    int root_g,
    int mode_idx
) noexcept {
    std::uint64_t s = derive_joint_root_seed(base_seed, root_g) ^
        (static_cast<std::uint64_t>(mode_idx) * 0xD6E8FEB86659FD93ULL + 0xA0761D6478BD642FULL);
    return hydra3::v8_dfa::detail::splitmix64_next(s);
}

inline std::uint64_t derive_joint_lift_seed(std::uint64_t mode_seed, int local_k) noexcept {
    std::uint64_t s = mode_seed ^
        (static_cast<std::uint64_t>(local_k) * 0xE7037ED1A0B428DBULL + 0x517CC1B727220A95ULL);
    return hydra3::v8_dfa::detail::splitmix64_next(s);
}

inline void allocate_mode_counts(
    const double (&p_ten)[kJointDfaOpps],
    int riichi_mask,
    int K,
    int (&k_mode)[8]
) noexcept {
    double pm[8] = {};
    double pm_sum = 0.0;
    for (int m = 0; m < 8; ++m) {
        double w = 1.0;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            w *= (((m >> s) & 1) != 0) ? p_ten[s] : (1.0 - p_ten[s]);
        }
        pm[m] = w;
        pm_sum += w;
    }
    if (pm_sum > 0.0) {
        for (int m = 0; m < 8; ++m) {
            pm[m] /= pm_sum;
        }
    } else {
        pm[riichi_mask & 7] = 1.0;
    }

    double rem[8] = {};
    int assigned = 0;
    for (int m = 0; m < 8; ++m) {
        const double exact = pm[m] * static_cast<double>(K);
        const int fl = std::min(static_cast<int>(std::floor(exact)), K - assigned);
        k_mode[m] = fl;
        rem[m] = exact - static_cast<double>(fl);
        assigned += fl;
    }
    const int left = K - assigned;
    if (left <= 0) {
        return;
    }
    std::array<int, 8> order = {0, 1, 2, 3, 4, 5, 6, 7};
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const bool pos_a = (pm[a] > 0.0);
        const bool pos_b = (pm[b] > 0.0);
        if (pos_a != pos_b) {
            return pos_a;
        }
        if (rem[a] != rem[b]) {
            return rem[a] > rem[b];
        }
        if (pm[a] != pm[b]) {
            return pm[a] > pm[b];
        }
        return a < b;
    });
    for (int i = 0; i < left; ++i) {
        ++k_mode[order[static_cast<std::size_t>(i % 8)]];
    }
}

enum class JointDfaBatchMode : std::uint8_t {
    kImh,
    kSeq,
    kBesagCliffordImh,
};

}  // namespace hydra3::tpu_nb
