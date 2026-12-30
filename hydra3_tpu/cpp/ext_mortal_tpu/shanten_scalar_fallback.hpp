#pragma once

namespace hydra3::tpu_ext {
namespace detail {
#if !HYDRA3_MORTAL_SIMD_X86

struct alignas(16) ShantenBase6 {
    int code[4] = {};
    u32 row_w[4] = {};
    u8 base_pairs = 0U;
    u8 base_kinds = 0U;
    u8 base_opairs = 0U;
    u8 base_okinds = 0U;
    u8 len_div3 = 4U;
    u8 excl_valid = 0U;
    u8 excl0[4][5] = {};
    u8 excl1[4][5] = {};
    u8 m01_0[5] = {};
    u8 m01_1[5] = {};
    u8 m23_0[5] = {};
    u8 m23_1[5] = {};
};

inline void unpack_sh_row_u8(u32 packed, u8 d0[5], u8 d1[5]) noexcept {
    const u64 lo = kShPrefixLut[packed & 0xFFU];
    const u64 hi = kShPrefixLut[(packed >> 10U) & 0xFFU] + kShBcastU64[(packed >> 8U) & 3U];
    std::memcpy(d0, &lo, 5U);
    std::memcpy(d1, &hi, 5U);
}

inline void merge_sh_dp_u8(
    const u8 a0[5],
    const u8 a1[5],
    const u8 b0[5],
    const u8 b1[5],
    u8 o0[5],
    u8 o1[5]
) noexcept {
    o0[0] = 0U;
    o1[0] = (a1[0] < b1[0]) ? a1[0] : b1[0];
    for (int s = 1; s < 5; ++s) {
        u32 best0 = 63U;
        u32 best1 = 63U;
        for (int k = 0; k <= s; ++k) {
            const u32 a0v = static_cast<u32>(a0[s - k]);
            const u32 a1v = static_cast<u32>(a1[s - k]);
            const u32 b0v = static_cast<u32>(b0[k]);
            const u32 b1v = static_cast<u32>(b1[k]);
            const u32 c0 = a0v + b0v;
            best0 = (c0 < best0) ? c0 : best0;
            const u32 c1a = a1v + b0v;
            const u32 c1b = a0v + b1v;
            const u32 c1 = (c1a < c1b) ? c1a : c1b;
            best1 = (c1 < best1) ? c1 : best1;
        }
        o0[s] = static_cast<u8>(best0);
        o1[s] = static_cast<u8>(best1);
    }
}

template <int kTsets>
inline int combine_sh_dp_u8(
    const u8 n0[5],
    const u8 n1[5],
    const u8 e0[5],
    const u8 e1[5]
) noexcept {
    int best = 255;
    for (int i = 0; i <= kTsets; ++i) {
        const int a = static_cast<int>(n0[i]) + static_cast<int>(e1[kTsets - i]);
        const int b = static_cast<int>(n1[i]) + static_cast<int>(e0[kTsets - i]);
        const int m = (a < b) ? a : b;
        best = (m < best) ? m : best;
    }
    return best;
}

inline int combine_sh_dp_u8_dyn(
    const u8 n0[5],
    const u8 n1[5],
    const u8 e0[5],
    const u8 e1[5],
    int len_div3
) noexcept {
    switch (len_div3) {
        case 0:
            return combine_sh_dp_u8<0>(n0, n1, e0, e1);
        case 1:
            return combine_sh_dp_u8<1>(n0, n1, e0, e1);
        case 2:
            return combine_sh_dp_u8<2>(n0, n1, e0, e1);
        case 3:
            return combine_sh_dp_u8<3>(n0, n1, e0, e1);
        default:
            return combine_sh_dp_u8<4>(n0, n1, e0, e1);
    }
}

inline void shanten_base_finish_excl_from_words(ShantenBase6& sb) noexcept {
    u8 d0_0[5];
    u8 d0_1[5];
    u8 d1_0[5];
    u8 d1_1[5];
    u8 d2_0[5];
    u8 d2_1[5];
    u8 d3_0[5];
    u8 d3_1[5];
    unpack_sh_row_u8(sb.row_w[0], d0_0, d0_1);
    unpack_sh_row_u8(sb.row_w[1], d1_0, d1_1);
    unpack_sh_row_u8(sb.row_w[2], d2_0, d2_1);
    unpack_sh_row_u8(sb.row_w[3], d3_0, d3_1);

    merge_sh_dp_u8(d0_0, d0_1, d1_0, d1_1, sb.m01_0, sb.m01_1);
    merge_sh_dp_u8(d2_0, d2_1, d3_0, d3_1, sb.m23_0, sb.m23_1);

    merge_sh_dp_u8(d1_0, d1_1, sb.m23_0, sb.m23_1, sb.excl0[0], sb.excl1[0]);
    merge_sh_dp_u8(d0_0, d0_1, sb.m23_0, sb.m23_1, sb.excl0[1], sb.excl1[1]);
    merge_sh_dp_u8(sb.m01_0, sb.m01_1, d3_0, d3_1, sb.excl0[2], sb.excl1[2]);
    merge_sh_dp_u8(sb.m01_0, sb.m01_1, d2_0, d2_1, sb.excl0[3], sb.excl1[3]);
    sb.excl_valid = 1U;
}

inline void shanten_base_finish_excl_from_parent(
    const ShantenBase6& parent,
    int s,
    ShantenBase6& out
) noexcept {
    if (parent.excl_valid == 0U) {
        shanten_base_finish_excl_from_words(out);
        return;
    }
    u8 d0_0[5];
    u8 d0_1[5];
    u8 d1_0[5];
    u8 d1_1[5];
    u8 d2_0[5];
    u8 d2_1[5];
    u8 d3_0[5];
    u8 d3_1[5];
    unpack_sh_row_u8(out.row_w[0], d0_0, d0_1);
    unpack_sh_row_u8(out.row_w[1], d1_0, d1_1);
    unpack_sh_row_u8(out.row_w[2], d2_0, d2_1);
    unpack_sh_row_u8(out.row_w[3], d3_0, d3_1);

    std::memcpy(out.excl0[s], parent.excl0[s], 5U);
    std::memcpy(out.excl1[s], parent.excl1[s], 5U);
    if (s < 2) {
        std::memcpy(out.m23_0, parent.m23_0, 5U);
        std::memcpy(out.m23_1, parent.m23_1, 5U);
        merge_sh_dp_u8(d0_0, d0_1, d1_0, d1_1, out.m01_0, out.m01_1);
        if (s == 0) {
            merge_sh_dp_u8(d0_0, d0_1, out.m23_0, out.m23_1, out.excl0[1], out.excl1[1]);
        } else {
            merge_sh_dp_u8(d1_0, d1_1, out.m23_0, out.m23_1, out.excl0[0], out.excl1[0]);
        }
        merge_sh_dp_u8(out.m01_0, out.m01_1, d3_0, d3_1, out.excl0[2], out.excl1[2]);
        merge_sh_dp_u8(out.m01_0, out.m01_1, d2_0, d2_1, out.excl0[3], out.excl1[3]);
    } else {
        std::memcpy(out.m01_0, parent.m01_0, 5U);
        std::memcpy(out.m01_1, parent.m01_1, 5U);
        merge_sh_dp_u8(d2_0, d2_1, d3_0, d3_1, out.m23_0, out.m23_1);
        merge_sh_dp_u8(d1_0, d1_1, out.m23_0, out.m23_1, out.excl0[0], out.excl1[0]);
        merge_sh_dp_u8(d0_0, d0_1, out.m23_0, out.m23_1, out.excl0[1], out.excl1[1]);
        if (s == 2) {
            merge_sh_dp_u8(out.m01_0, out.m01_1, d2_0, d2_1, out.excl0[3], out.excl1[3]);
        } else {
            merge_sh_dp_u8(out.m01_0, out.m01_1, d3_0, d3_1, out.excl0[2], out.excl1[2]);
        }
    }
    out.excl_valid = 1U;
}

inline int shanten_std_from_word_fast(const ShantenBase6& sb, int s, u32 new_w) noexcept {
    u8 n0[5];
    u8 n1[5];
    unpack_sh_row_u8(new_w, n0, n1);
    return combine_sh_dp_u8_dyn(n0, n1, sb.excl0[s], sb.excl1[s], static_cast<int>(sb.len_div3)) -
        1;
}

inline bool shanten_std_le_target_fast(
    const ShantenBase6& sb,
    int s,
    u32 new_w,
    int target_cost
) noexcept {
    u8 n0[5];
    u8 n1[5];
    unpack_sh_row_u8(new_w, n0, n1);
    return combine_sh_dp_u8_dyn(n0, n1, sb.excl0[s], sb.excl1[s], static_cast<int>(sb.len_div3)) <=
        target_cost;
}

inline int shanten_std_from_sb_halves(const ShantenBase6& sb) noexcept {
    return combine_sh_dp_u8_dyn(
               sb.m01_0,
               sb.m01_1,
               sb.m23_0,
               sb.m23_1,
               static_cast<int>(sb.len_div3)
           ) -
        1;
}

#endif
}  // namespace detail
}  // namespace hydra3::tpu_ext
