#pragma once

namespace hydra3::tpu_ext {
namespace detail {

using mahcu::i16;
using mahcu::i32;
using mahcu::i8;
using mahcu::u16;
using mahcu::u32;
using mahcu::u64;
using mahcu::u8;

// Exact round-to-nearest-even float32 -> BF16 -> float32 (matches CUDA __bfloat162float(__float2bfloat16)).
inline float bf16_pre(float x) noexcept {
    u32 bits = std::bit_cast<u32>(x);
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        return std::bit_cast<float>(bits & 0xFFFF0000U);
    }
    const u32 lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return std::bit_cast<float>(bits & 0xFFFF0000U);
}

// Prevent FMA contraction to match CUDA `__fsub_rn(__fmul_rn(9.0F, __fdiv_rn(a, 9.0F)), 1.0F)`.
inline float eps_unnorm_sh(int sh_min_val) noexcept {
    const volatile float ratio = static_cast<float>(sh_min_val + 1) / 9.0F;
    const volatile float prod = 9.0F * static_cast<float>(ratio);
    return static_cast<float>(prod) - 1.0F;
}

inline float eps_unnorm_uk(int live_uk_val) noexcept {
    const volatile float ratio = static_cast<float>(live_uk_val) / 136.0F;
    const volatile float prod = 136.0F * static_cast<float>(ratio);
    return static_cast<float>(prod);
}

inline int eps_ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

inline int eps_dora_next(int f34) noexcept {
    if (f34 < 27) {
        const int s = f34 / 9;
        const int r = f34 - s * 9;
        return s * 9 + ((r == 8) ? 0 : (r + 1));
    }
    if (f34 < 31) {
        return 27 + ((f34 == 30) ? 0 : (f34 - 26));
    }
    return 31 + ((f34 == 33) ? 0 : (f34 - 30));
}

inline bool eps_is_term_or_hon(int f34) noexcept {
    if (f34 >= 27) {
        return true;
    }
    const int r = f34 % 9;
    return (r == 0 || r == 8);
}

inline int suit_of_five(int f) noexcept {
    return (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
}

inline bool eps_above(int sw, int aw, int sl, int al) noexcept {
    return (sw > sl) || (sw == sl && aw < al);
}

inline int eps_rank0(int s0, int s1, int s2, int s3, int a0, int a1, int a2, int a3) noexcept {
    int r = 0;
    if (eps_above(s1, a1, s0, a0)) {
        ++r;
    }
    if (eps_above(s2, a2, s0, a0)) {
        ++r;
    }
    if (eps_above(s3, a3, s0, a0)) {
        ++r;
    }
    return r;
}

inline bool eps_hanchan_finished(
    int s0,
    int s1,
    int s2,
    int s3,
    int a0,
    int a1,
    int a2,
    int a3,
    int kyoku,
    int rel_dealer
) noexcept {
    if (s0 < 0 || s1 < 0 || s2 < 0 || s3 < 0) {
        return true;
    }
    if (kyoku >= 11) {
        return true;
    }
    if (kyoku < 7) {
        return false;
    }
    if (rel_dealer != 0) {
        return (s0 >= 30000 || s1 >= 30000 || s2 >= 30000 || s3 >= 30000);
    }
    return (s0 >= 30000) && (eps_rank0(s0, s1, s2, s3, a0, a1, a2, a3) == 0);
}

inline int eps_normal_base(int han, int fu) noexcept {
    if (han >= 13) {
        return 8000;
    }
    if (han >= 11) {
        return 6000;
    }
    if (han >= 8) {
        return 4000;
    }
    if (han >= 6) {
        return 3000;
    }
    if (han >= 5) {
        return 2000;
    }
    const int raw = fu << (han + 2);
    return (raw < 2000) ? raw : 2000;
}

inline int eps_score_ladder_grade(
    const i32 scores[4],
    const u8 abs_seat[4],
    int rel_dealer,
    int honba,
    int kyotaku,
    int winner,
    int loser,
    bool is_tsumo,
    bool loser_pays
) noexcept {
    if (eps_above(scores[winner], abs_seat[winner], scores[loser], abs_seat[loser])) {
        return 1;  // NOT_NEEDED
    }
    constexpr int kBases[12] = {240, 320, 480, 640, 960, 1280, 1920, 2000, 3000, 4000, 6000, 8000};
    const bool dwin = (winner == rel_dealer);
    for (int g = 0; g < 12; ++g) {
        const int base = kBases[g];
        const int ron = eps_ceil100(base * (dwin ? 6 : 4)) + 300 * honba;
        const int tg =
            (dwin ? (3 * eps_ceil100(2 * base)) : (eps_ceil100(2 * base) + 2 * eps_ceil100(base))) +
            300 * honba;
        const int tl = eps_ceil100(base * ((dwin || loser == rel_dealer) ? 2 : 1)) + 100 * honba;
        const int win_d = (is_tsumo ? tg : ron) + 1000 * kyotaku;
        const int los_d = (!loser_pays) ? 0 : (is_tsumo ? tl : ron);
        if (eps_above(
                scores[winner] + win_d,
                abs_seat[winner],
                scores[loser] - los_d,
                abs_seat[loser]
            )) {
            return g + 2;
        }
    }
    return 14;  // UNREACHABLE
}

inline int eps_tile_rel_23(int q, int k) noexcept {
    if (q == k) {
        return 0;
    }
    if (q < 27 && k < 27) {
        if (q / 9 == k / 9) {
            const int d = k - q;
            return (d < 0) ? (d + 9) : (d + 8);
        }
        return (q % 9 == k % 9) ? 17 : 18;
    }
    if (q < 27 || k < 27) {
        return 22;
    }
    if (q < 31 && k < 31) {
        return 19;
    }
    if (q >= 31 && k >= 31) {
        return 20;
    }
    return 21;
}

inline u16 eps_meld_to_mahcu(u8 kind, u8 base, u8 called, i8 src, u8 aka_src) noexcept {
    const int s = (src > 0 && src < 4) ? static_cast<int>(src) : 1;
    if (kind == 0U) {  // CHI
        const int ci = static_cast<int>(called) - static_cast<int>(base);
        const int act = mahcu::kActionChiL + ci * 2 + ((aka_src == 2U) ? 1 : 0);
        const int tgt =
            (aka_src == 1U) ? mahcu::to_red(static_cast<int>(called)) : static_cast<int>(called);
        return mahcu::meld_make(act, tgt, 3);
    }
    if (kind == 1U) {  // PON
        const int act = (aka_src == 2U) ? mahcu::kActionPonRed : mahcu::kActionPon;
        const int tgt =
            (aka_src == 1U) ? mahcu::to_red(static_cast<int>(base)) : static_cast<int>(base);
        return mahcu::meld_make(act, tgt, s);
    }
    if (kind == 2U) {  // DAIMINKAN
        const int tgt =
            (aka_src == 1U) ? mahcu::to_red(static_cast<int>(base)) : static_cast<int>(base);
        return mahcu::meld_make(mahcu::kActionOpenKan, tgt, s);
    }
    if (kind == 3U) {  // ANKAN
        return mahcu::meld_make(
            mahcu::kTileTypesWithRed + static_cast<int>(base),
            static_cast<int>(base),
            0
        );
    }
    // KAKAN
    return mahcu::meld_make(
        mahcu::kTileTypesWithRed + static_cast<int>(base),
        static_cast<int>(base),
        s
    );
}

inline u8 eps_role_of_kind(u8 kind) noexcept {
    switch (kind) {
        case 0U:
            return 0U;  // DISCARD
        case 6U:
            return 1U;  // RIICHI
        case 1U:
        case 2U:
        case 3U:
            return 2U;  // CALL
        case 4U:
        case 5U:
            return 3U;  // KAN
        case 7U:
            return 4U;  // TSUMO
        case 8U:
            return 5U;  // RON
        case 10U:
            return 6U;  // KYUSHU
        default:
            return 7U;  // PASS
    }
}

// Fast exact bit-packed 6-bit-per-slot DP shanten matching `mortal_shanten_all4_swar`.
struct ShDp32 {
    u32 w0;
    u32 w1;
};

inline ShDp32 unpack_dp32(u32 packed) noexcept {
    u32 w0 = 0U;
    u32 s0 = 0U;
    u32 s1 = (packed >> 8U) & 3U;
    u32 w1 = s1;
    for (int s = 1; s <= 4; ++s) {
        s0 += (packed >> static_cast<u32>((s - 1) * 2)) & 3U;
        s1 += (packed >> static_cast<u32>((4 + s) * 2)) & 3U;
        w0 |= s0 << static_cast<u32>(s * 6);
        w1 |= s1 << static_cast<u32>(s * 6);
    }
    return ShDp32{w0, w1};
}

inline ShDp32 merge_dp32(ShDp32 a, ShDp32 b) noexcept {
    u32 o0 = 0U;
    u32 o1 = 0U;
    for (int s = 0; s <= 4; ++s) {
        u32 best0 = 63U;
        u32 best1 = 63U;
        for (int k = 0; k <= s; ++k) {
            const u32 sa = static_cast<u32>((s - k) * 6);
            const u32 sb = static_cast<u32>(k * 6);
            const u32 a0 = (a.w0 >> sa) & 0x3FU;
            const u32 a1 = (a.w1 >> sa) & 0x3FU;
            const u32 b0 = (b.w0 >> sb) & 0x3FU;
            const u32 b1 = (b.w1 >> sb) & 0x3FU;
            const u32 c0 = a0 + b0;
            if (c0 < best0) {
                best0 = c0;
            }
            const u32 c1a = a1 + b0;
            const u32 c1b = a0 + b1;
            const u32 c1 = (c1a < c1b) ? c1a : c1b;
            if (c1 < best1) {
                best1 = c1;
            }
        }
        o0 |= best0 << static_cast<u32>(s * 6);
        o1 |= best1 << static_cast<u32>(s * 6);
    }
    return ShDp32{o0, o1};
}

inline int combine_at_t32(ShDp32 a, ShDp32 b, int t) noexcept {
    const int lim = mahcu::clamp_int(t, 0, 4);
    u32 best = 63U;
    for (int k = 0; k <= lim; ++k) {
        const u32 sa = static_cast<u32>((lim - k) * 6);
        const u32 sb = static_cast<u32>(k * 6);
        const u32 a0 = (a.w0 >> sa) & 0x3FU;
        const u32 a1 = (a.w1 >> sa) & 0x3FU;
        const u32 b0 = (b.w0 >> sb) & 0x3FU;
        const u32 b1 = (b.w1 >> sb) & 0x3FU;
        const u32 c1a = a1 + b0;
        const u32 c1b = a0 + b1;
        const u32 c1 = (c1a < c1b) ? c1a : c1b;
        if (c1 < best) {
            best = c1;
        }
    }
    return static_cast<int>(best);
}

inline int shanten_group_pow5(int f) noexcept {
    return (f < 27) ? mahcu::pow5(f % 9) : mahcu::pow5((f - 27) + 2);
}

struct Shanten4 {
    int min_sh;
    int std_sh;
    int chii_sh;
    int koku_sh;
};

struct ShantenBaseCpu {
    int code[4] = {};
    ShDp32 excl[4] = {};
    int base_pairs = 0;
    int base_kinds = 0;
    int base_opairs = 0;
    int base_okinds = 0;
    Shanten4 full{};
};

inline void init_shanten_base_cpu(
    const mahcu::Tables& tables,
    const u8 h34[34],
    int len_div3,
    ShantenBaseCpu& sb
) noexcept {
    sb.code[0] = 0;
    sb.code[1] = 0;
    sb.code[2] = 0;
    for (int r = 0; r < 9; ++r) {
        const int p5 = mahcu::pow5(r);
        sb.code[0] += static_cast<int>(h34[r]) * p5;
        sb.code[1] += static_cast<int>(h34[9 + r]) * p5;
        sb.code[2] += static_cast<int>(h34[18 + r]) * p5;
    }
    sb.code[3] = static_cast<int>(mahcu::kSuitCodeCount);
    for (int h = 0; h < 7; ++h) {
        sb.code[3] += static_cast<int>(h34[27 + h]) * mahcu::pow5(h + 2);
    }

    const ShDp32 d0 = unpack_dp32(mahcu::shanten_word(tables, sb.code[0]));
    const ShDp32 d1 = unpack_dp32(mahcu::shanten_word(tables, sb.code[1]));
    const ShDp32 d2 = unpack_dp32(mahcu::shanten_word(tables, sb.code[2]));
    const ShDp32 d3 = unpack_dp32(mahcu::shanten_word(tables, sb.code[3]));

    const ShDp32 m01 = merge_dp32(d0, d1);
    const ShDp32 m23 = merge_dp32(d2, d3);
    sb.excl[0] = merge_dp32(d1, m23);
    sb.excl[1] = merge_dp32(d0, m23);
    sb.excl[2] = merge_dp32(m01, d3);
    sb.excl[3] = merge_dp32(m01, d2);

    const int std_sh = combine_at_t32(m01, m23, len_div3) - 1;
    int best = std_sh;
    int dp = 99;
    int dor = 99;

    sb.base_pairs = 0;
    sb.base_kinds = 0;
    sb.base_opairs = 0;
    sb.base_okinds = 0;
    if (len_div3 == 4) {
        for (int f = 0; f < 34; ++f) {
            const int c = static_cast<int>(h34[f]);
            if (c > 0) {
                ++sb.base_kinds;
                if (c >= 2) {
                    ++sb.base_pairs;
                }
                if (eps_is_term_or_hon(f)) {
                    ++sb.base_okinds;
                    if (c >= 2) {
                        ++sb.base_opairs;
                    }
                }
            }
        }
        const int mk = (sb.base_kinds < 7) ? (7 - sb.base_kinds) : 0;
        dp = 6 - sb.base_pairs + mk;
        dor = 13 - sb.base_okinds - ((sb.base_opairs > 0) ? 1 : 0);
        if (dp < best) {
            best = dp;
        }
        if (dor < best) {
            best = dor;
        }
    }
    sb.full = Shanten4{best, std_sh, dp, dor};
}

inline int shanten_inc_1tile_cpu(
    const mahcu::Tables& tables,
    const ShantenBaseCpu& sb,
    int f,
    int old_c,
    int delta,
    int len_div3
) noexcept {
    const int s = (f < 27) ? (f / 9) : 3;
    const int new_code = sb.code[s] + delta * shanten_group_pow5(f);
    const ShDp32 ndp = unpack_dp32(mahcu::shanten_word(tables, new_code));
    int best = combine_at_t32(ndp, sb.excl[s], len_div3) - 1;
    if (len_div3 == 4) {
        const int new_c = old_c + delta;
        const int d_p = ((new_c >= 2) ? 1 : 0) - ((old_c >= 2) ? 1 : 0);
        const int d_k = ((new_c > 0) ? 1 : 0) - ((old_c > 0) ? 1 : 0);
        const int pairs = sb.base_pairs + d_p;
        const int kinds = sb.base_kinds + d_k;
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        if (dp < best) {
            best = dp;
        }
        const bool is_o = eps_is_term_or_hon(f);
        const int opairs = sb.base_opairs + (is_o ? d_p : 0);
        const int okinds = sb.base_okinds + (is_o ? d_k : 0);
        const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

inline void hand34_to_h37_with_red(const u8 h34[34], u8 red_mask, i8 out37[37]) noexcept {
    for (int f = 0; f < 34; ++f) {
        out37[f] = static_cast<i8>(h34[f]);
    }
    const int r0 = ((red_mask & 1U) != 0U) ? 1 : 0;
    const int r1 = (((red_mask >> 1U) & 1U) != 0U) ? 1 : 0;
    const int r2 = (((red_mask >> 2U) & 1U) != 0U) ? 1 : 0;
    out37[34] = static_cast<i8>(r0);
    out37[35] = static_cast<i8>(r1);
    out37[36] = static_cast<i8>(r2);
    out37[4] = static_cast<i8>(out37[4] - r0);
    out37[13] = static_cast<i8>(out37[13] - r1);
    out37[22] = static_cast<i8>(out37[22] - r2);
}

}  // namespace detail
}  // namespace hydra3::tpu_ext
