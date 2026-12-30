#pragma once

namespace hydra3::tpu_ext {
namespace detail {
struct alignas(32) SpCpuCacheKey {
    u32 gen = 0U;
    u32 val_off = 0U;
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    u32 drawn_key = 0U;
    u32 kind_sh = 0U;
};

static_assert(sizeof(SpCpuCacheKey) == 32U, "SpCpuCacheKey must be 32 bytes");

struct MortalPoint {
    int ron = 0;
    int tsumo_oya = 0;
    int tsumo_ko = 0;
    int tsumo_total = 0;
};

inline constexpr std::array<u8, 34> kFaceSuit = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
};

consteval std::array<int, 34> make_face_group_delta_lut() noexcept {
    std::array<int, 34> lut{};
    for (int f = 0; f < 34; ++f) {
        lut[static_cast<std::size_t>(f)] = (f < 27) ? pow5(f % 9) : pow5((f - 27) + 2);
    }
    return lut;
}

inline constexpr std::array<int, 34> kFaceGroupDelta = make_face_group_delta_lut();

inline constexpr std::array<u8, 34> kFaceIsOrphan = {
    1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
};

inline constexpr std::array<u8, 34> kFaceDoraNext = {
    1, 2,  3,  4,  5,  6,  7,  8,  0,  10, 11, 12, 13, 14, 15, 16, 17,
    9, 19, 20, 21, 22, 23, 24, 25, 26, 18, 28, 29, 30, 27, 32, 33, 31,
};

inline constexpr std::array<u8, 34> kFaceDoraPrev = {
    8,  0,  1,  2,  3,  4,  5,  6,  7,  17, 9,  10, 11, 12, 13, 14, 15,
    16, 26, 18, 19, 20, 21, 22, 23, 24, 25, 30, 27, 28, 29, 33, 31, 32,
};

inline int dora_next(int f34) noexcept {
    return static_cast<int>(kFaceDoraNext[static_cast<std::size_t>(f34)]);
}

inline int dora_prev(int f34) noexcept {
    return static_cast<int>(kFaceDoraPrev[static_cast<std::size_t>(f34)]);
}

// Exact libriichi::Tile::cmp_discard_priority key (higher wins).
consteval std::array<int, 37> make_discard_priority_lut() noexcept {
    std::array<int, 37> lut{};
    for (int t37 = 0; t37 < 37; ++t37) {
        int pri = 0;
        if (t37 >= 34) {
            pri = 1;
        } else if (t37 >= 27) {
            pri = 7;
        } else {
            const int r = t37 % 9;
            const int dist = (r <= 4) ? (4 - r) : (r - 4);
            pri = 2 + dist;
        }
        lut[static_cast<std::size_t>(t37)] = (pri << 8) | (63 - t37);
    }
    return lut;
}

inline constexpr std::array<int, 37> kDiscardPriKey = make_discard_priority_lut();

inline int discard_priority_key(int t37) noexcept {
    if (static_cast<unsigned>(t37) >= 37U) {
        return 0;
    }
    return kDiscardPriKey[static_cast<std::size_t>(t37)];
}

inline bool is_orphan_face(int f) noexcept {
    return kFaceIsOrphan[static_cast<std::size_t>(f)] != 0U;
}

// One-time exact libm std::exp(-0.2F * d) LUT for kawa decay (0 ULP diff, eliminates 72 expf/hand).
inline const float* kawa_exp_decay_lut() noexcept {
    static const std::array<float, 32> kLut = []() {
        std::array<float, 32> a{};
        for (int d = 0; d < 32; ++d) {
            a[static_cast<std::size_t>(d)] = std::exp(-0.2F * static_cast<float>(d));
        }
        return a;
    }();
    return kLut.data();
}

inline int swar_cnt(u32 hm, u32 hp, u32 hs, u32 hz, int f) noexcept {
    if (f < 9) {
        return static_cast<int>((hm >> static_cast<u32>(f * 3)) & 7U);
    }
    if (f < 18) {
        return static_cast<int>((hp >> static_cast<u32>((f - 9) * 3)) & 7U);
    }
    if (f < 27) {
        return static_cast<int>((hs >> static_cast<u32>((f - 18) * 3)) & 7U);
    }
    return static_cast<int>((hz >> static_cast<u32>((f - 27) * 3)) & 7U);
}

inline void swar_add(u32& hm, u32& hp, u32& hs, u32& hz, int f, int d) noexcept {
    const u32 du = static_cast<u32>(d);
    if (f < 9) {
        hm += (du << static_cast<u32>(f * 3)) + (du << 27U);
    } else if (f < 18) {
        hp += (du << static_cast<u32>((f - 9) * 3)) + (du << 27U);
    } else if (f < 27) {
        hs += (du << static_cast<u32>((f - 18) * 3)) + (du << 27U);
    } else {
        hz += (du << static_cast<u32>((f - 27) * 3));
    }
}

inline void swar_sub_t37(u32& hm, u32& hp, u32& hs, u32& hz, int t37) noexcept {
    if (t37 < 0 || t37 >= 37) {
        return;
    }
    const int f = to_tile_type(t37);
    swar_add(hm, hp, hs, hz, f, -1);
    if (t37 >= 34) {
        hz &= ~(1U << static_cast<u32>(21 + (t37 - 34)));
    }
}

inline void swar_add_t37(u32& hm, u32& hp, u32& hs, u32& hz, int t37) noexcept {
    if (t37 < 0 || t37 >= 37) {
        return;
    }
    const int f = to_tile_type(t37);
    swar_add(hm, hp, hs, hz, f, 1);
    if (t37 >= 34) {
        hz |= (1U << static_cast<u32>(21 + (t37 - 34)));
    }
}

inline void pack_player_swar_hand(
    const State& st,
    int p,
    u32& hm,
    u32& hp,
    u32& hs,
    u32& hz
) noexcept {
    hm = 0U;
    hp = 0U;
    hs = 0U;
    hz = 0U;
    u32 sm = 0U;
    u32 sp = 0U;
    u32 ss = 0U;
    for (int r = 0; r < 9; ++r) {
        const u32 cm = static_cast<u32>(clamp_int(static_cast<int>(st.players.hand[p][r]), 0, 4));
        const u32 cp =
            static_cast<u32>(clamp_int(static_cast<int>(st.players.hand[p][9 + r]), 0, 4));
        const u32 cs =
            static_cast<u32>(clamp_int(static_cast<int>(st.players.hand[p][18 + r]), 0, 4));
        hm |= cm << static_cast<u32>(r * 3);
        hp |= cp << static_cast<u32>(r * 3);
        hs |= cs << static_cast<u32>(r * 3);
        sm += cm;
        sp += cp;
        ss += cs;
    }
    hm |= sm << 27U;
    hp |= sp << 27U;
    hs |= ss << 27U;
    for (int h = 0; h < 7; ++h) {
        const u32 cz =
            static_cast<u32>(clamp_int(static_cast<int>(st.players.hand[p][27 + h]), 0, 4));
        hz |= cz << static_cast<u32>(h * 3);
    }
    if (st.players.hand_with_red[p][34] > 0) {
        hz |= 1U << 21U;
    }
    if (st.players.hand_with_red[p][35] > 0) {
        hz |= 1U << 22U;
    }
    if (st.players.hand_with_red[p][36] > 0) {
        hz |= 1U << 23U;
    }
    hz |= (static_cast<u32>(st.players.meld_counts[p]) & 7U) << 24U;
    hz |= (static_cast<u32>(st.players.n_kan[p]) & 7U) << 27U;
}

inline void swar_to_h37(u32 hm, u32 hp, u32 hs, u32 hz, i8* out37) noexcept {
    for (int f = 0; f < 34; ++f) {
        out37[f] = static_cast<i8>(swar_cnt(hm, hp, hs, hz, f));
    }
    const int r0 = static_cast<int>((hz >> 21U) & 1U);
    const int r1 = static_cast<int>((hz >> 22U) & 1U);
    const int r2 = static_cast<int>((hz >> 23U) & 1U);
    out37[34] = static_cast<i8>(r0);
    out37[35] = static_cast<i8>(r1);
    out37[36] = static_cast<i8>(r2);
    out37[4] = static_cast<i8>(out37[4] - r0);
    out37[13] = static_cast<i8>(out37[13] - r1);
    out37[22] = static_cast<i8>(out37[22] - r2);
}

inline int suit_code9(u32 w) noexcept {
    int code = 0;
    for (int r = 0; r < 9; ++r) {
        code += static_cast<int>((w >> static_cast<u32>(r * 3)) & 7U) *
            kFaceGroupDelta[static_cast<std::size_t>(r)];
    }
    return code;
}

inline int honor_code7(u32 hz) noexcept {
    int code = static_cast<int>(kSuitCodeCount);
    for (int r = 0; r < 7; ++r) {
        code += static_cast<int>((hz >> static_cast<u32>(r * 3)) & 7U) *
            kFaceGroupDelta[static_cast<std::size_t>(27 + r)];
    }
    return code;
}

inline u32 swar_honor_sum(u32 hz) noexcept {
    const u32 z0 = hz & 0x001FFFFFU;
    const u32 z1 = (z0 & 0x001C71C7U) + ((z0 >> 3U) & 0x000071C7U);
    const u32 z2 = (z1 + (z1 >> 6U)) & 0x0003F03FU;
    return (z2 + (z2 >> 12U)) & 0x3FU;
}

// 2 KiB L1d-resident prefix-sum LUT unpacking four 2-bit shanten marginal deltas into
// 5 cumulative bytes [0, v1, v2, v3, v4] + three 127 sentinels for branchless SIMD merges.
consteval std::array<u64, 256> make_sh_prefix_lut() noexcept {
    std::array<u64, 256> lut{};
    for (u32 x = 0U; x < 256U; ++x) {
        const u64 v1 = static_cast<u64>(x & 3U);
        const u64 v2 = v1 + static_cast<u64>((x >> 2U) & 3U);
        const u64 v3 = v2 + static_cast<u64>((x >> 4U) & 3U);
        const u64 v4 = v3 + static_cast<u64>((x >> 6U) & 3U);
        lut[x] = (v1 << 8U) | (v2 << 16U) | (v3 << 24U) | (v4 << 32U) | (127ULL << 40U) |
            (127ULL << 48U) | (127ULL << 56U);
    }
    return lut;
}

inline constexpr std::array<u64, 256> kShPrefixLut = make_sh_prefix_lut();
inline constexpr std::array<u64, 4> kShBcastU64 = {
    0x0000000000000000ULL,
    0x0000000101010101ULL,
    0x0000000202020202ULL,
    0x0000000303030303ULL,
};

inline bool sh_d0_is_zero(u32 w, u32 k) noexcept {
    return (w & ((1U << (2U * k)) - 1U)) == 0U;
}

inline bool sh_d1_is_zero(u32 w, u32 k) noexcept {
    return (w & (((1U << (2U * (k + 1U))) - 1U) << 8U)) == 0U;
}

inline bool sh_d0_is_one(u32 w, u32 k) noexcept {
    const u32 x = w & ((1U << (2U * k)) - 1U);
    return ((x & 0xAAU) == 0U) && (x != 0U) && ((x & (x - 1U)) == 0U);
}

inline bool sh_d1_is_one(u32 w, u32 k) noexcept {
    const u32 x = (w >> 8U) & ((1U << (2U * (k + 1U))) - 1U);
    return ((x & 0x2AAU) == 0U) && (x != 0U) && ((x & (x - 1U)) == 0U);
}

}  // namespace detail
}  // namespace hydra3::tpu_ext
