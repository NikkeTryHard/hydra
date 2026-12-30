#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail_v8_mwd {

inline constexpr u64 kMask34 = (1ULL << 34U) - 1ULL;
inline constexpr u32 kInvalidPair = 0xFFFFFFFFU;
inline constexpr int kNumDoraStates = 4;
inline constexpr int kRedFaces[3] = {4, 13, 22};

struct alignas(32) DoraVec {
    double v[kNumDoraStates];

    constexpr double& operator[](std::size_t i) noexcept {
        return v[i];
    }

    constexpr const double& operator[](std::size_t i) const noexcept {
        return v[i];
    }

    constexpr double* data() noexcept {
        return v;
    }

    constexpr const double* data() const noexcept {
        return v;
    }
};

static_assert(
    sizeof(DoraVec) == 32U && alignof(DoraVec) == 32U,
    "DoraVec must be 32-byte aligned for AVX2"
);

inline constexpr double kNegInf = hydra3::v8_joint_dfa::detail::kNegInf;
inline constexpr double kPosInf = hydra3::v8_joint_dfa::detail::kPosInf;

// Compact enumeration of all reachable (agg_G, agg_Gp) inter-group state pairs when
// G subseteq Gp. Because adding forbidden waits never changes deadness or structural shape
// and only flips Ok -> Forb flags, each agg_G pairs with at most 4 flip variants, yielding
// exactly 59 live pairs total (12 standard pairs x 5 chiitoi pairs - 1 both-dead pair).
inline constexpr int kNumAggFlip = 59;
inline constexpr u8 kInvalidAggFlip = 255U;

struct AggFlipTables {
    std::array<u8, kNumAggFlip> agg_g{};
    std::array<u8, kNumAggFlip> agg_gp{};
    std::array<u8, kNumAggFlip> flipped{};
    std::array<std::array<u8, 4>, kMarkedNumLiveAgg> to_idx{};

    constexpr AggFlipTables() noexcept {
        for (int a = 0; a < kMarkedNumLiveAgg; ++a) {
            for (int f = 0; f < 4; ++f) {
                to_idx[static_cast<std::size_t>(a)][static_cast<std::size_t>(f)] = kInvalidAggFlip;
            }
        }
        int cursor = 0;
        for (u8 a = 0U; a < kMarkedNumLiveAgg; ++a) {
            const u8 sa = static_cast<u8>(a / 4U);
            const u8 ca = static_cast<u8>(a % 4U);
            const bool std_can = (sa == kMSaDoneOk || sa == kMSaW0Ok || sa == kMSaCpW0Ok);
            const bool chii_can = (ca == kMCaOneOk);
            for (u8 fl = 0U; fl < 4U; ++fl) {
                if (((fl & 1U) != 0U && !std_can) || ((fl & 2U) != 0U && !chii_can)) {
                    continue;
                }
                const u8 nsa = ((fl & 1U) != 0U) ? static_cast<u8>(sa + 1U) : sa;
                const u8 nca = ((fl & 2U) != 0U) ? static_cast<u8>(ca + 1U) : ca;
                const u8 agp = static_cast<u8>(nsa * 4U + nca);
                agg_g[static_cast<std::size_t>(cursor)] = a;
                agg_gp[static_cast<std::size_t>(cursor)] = agp;
                flipped[static_cast<std::size_t>(cursor)] = (fl != 0U) ? 1U : 0U;
                to_idx[static_cast<std::size_t>(a)][static_cast<std::size_t>(fl)] =
                    static_cast<u8>(cursor);
                ++cursor;
            }
        }
        assert(cursor == kNumAggFlip);
    }
};

inline constexpr AggFlipTables kAggFlip{};

inline u8 lookup_agg_flip_idx(u8 na_g, u8 na_gp) noexcept {
    assert(na_g < kMarkedNumLiveAgg && na_gp < kMarkedNumLiveAgg);
    const u8 sa_g = static_cast<u8>(na_g / 4U);
    const u8 ca_g = static_cast<u8>(na_g % 4U);
    const u8 sa_gp = static_cast<u8>(na_gp / 4U);
    const u8 ca_gp = static_cast<u8>(na_gp % 4U);
    const u8 fl = static_cast<u8>(((sa_gp != sa_g) ? 1U : 0U) | ((ca_gp != ca_g) ? 2U : 0U));
    const u8 idx = kAggFlip.to_idx[static_cast<std::size_t>(na_g)][static_cast<std::size_t>(fl)];
    assert(idx < kNumAggFlip);
    return idx;
}

inline int face_to_group(int face) noexcept {
    return (face < 27) ? (face / 9) : 3;
}

inline int group_face_offset(int g) noexcept {
    return (g < 3) ? (g * 9) : 27;
}

inline int group_layer_count(int g) noexcept {
    return (g < 3) ? kSuitRanks : kHonorFaces;
}

inline u16 group_mask(u64 mask34, int g) noexcept {
    if (g < 3) {
        return static_cast<u16>((mask34 >> static_cast<unsigned>(g * 9)) & 0x1FFU);
    }
    return static_cast<u16>((mask34 >> 27U) & 0x7FU);
}

inline int red_suit_of_face(int face) noexcept {
    if (face == kRedFaces[0]) {
        return 0;
    }
    if (face == kRedFaces[1]) {
        return 1;
    }
    if (face == kRedFaces[2]) {
        return 2;
    }
    return -1;
}

inline int sat3_add(int a, int b) noexcept {
    const int s = a + b;
    return (s >= 3) ? 3 : s;
}

inline double clamp_prob01(double p) noexcept {
    if (!std::isfinite(p) || p <= 0.0) {
        return 0.0;
    }
    return (p >= 1.0) ? 1.0 : p;
}
}  // namespace detail_v8_mwd
}  // namespace hydra3::v8_joint_dfa
