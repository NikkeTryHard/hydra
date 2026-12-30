#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline void shanten_base_init_header(
    const Tables& tables,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int len_div3,
    ShantenBase6& sb
) noexcept {
    sb.code[0] = suit_code9(hm);
    sb.code[1] = suit_code9(hp);
    sb.code[2] = suit_code9(hs);
    sb.code[3] = honor_code7(hz);

    sb.row_w[0] = tables.shanten[sb.code[0]];
    sb.row_w[1] = tables.shanten[sb.code[1]];
    sb.row_w[2] = tables.shanten[sb.code[2]];
    sb.row_w[3] = tables.shanten[sb.code[3]];
    sb.len_div3 = static_cast<u8>(len_div3);
    sb.excl_valid = 0U;

    if (len_div3 == 4) {
        constexpr u32 kSuitLsb = 0x01249249U;
        constexpr u32 kHonorLsb = 0x00049249U;
        constexpr u32 kTermLsb = 0x01000001U;
        const u32 pm = ((hm >> 1U) | (hm >> 2U)) & kSuitLsb;
        const u32 pp = ((hp >> 1U) | (hp >> 2U)) & kSuitLsb;
        const u32 ps = ((hs >> 1U) | (hs >> 2U)) & kSuitLsb;
        const u32 pz = ((hz >> 1U) | (hz >> 2U)) & kHonorLsb;
        const u32 km = (hm | (hm >> 1U) | (hm >> 2U)) & kSuitLsb;
        const u32 kp = (hp | (hp >> 1U) | (hp >> 2U)) & kSuitLsb;
        const u32 ks = (hs | (hs >> 1U) | (hs >> 2U)) & kSuitLsb;
        const u32 kz = (hz | (hz >> 1U) | (hz >> 2U)) & kHonorLsb;
        const int pz_c = std::popcount(pz);
        const int kz_c = std::popcount(kz);
        sb.base_pairs = static_cast<u8>(std::popcount(pm | (pp << 1U) | (ps << 2U)) + pz_c);
        sb.base_kinds = static_cast<u8>(std::popcount(km | (kp << 1U) | (ks << 2U)) + kz_c);
        sb.base_opairs = static_cast<u8>(
            std::popcount((pm & kTermLsb) | ((pp & kTermLsb) << 1U) | ((ps & kTermLsb) << 2U)) +
            pz_c
        );
        sb.base_okinds = static_cast<u8>(
            std::popcount((km & kTermLsb) | ((kp & kTermLsb) << 1U) | ((ks & kTermLsb) << 2U)) +
            kz_c
        );
    } else {
        sb.base_pairs = 0U;
        sb.base_kinds = 0U;
        sb.base_opairs = 0U;
        sb.base_okinds = 0U;
    }
}

inline void shanten_base_init(
    const Tables& tables,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int len_div3,
    ShantenBase6& sb
) noexcept {
    shanten_base_init_header(tables, hm, hp, hs, hz, len_div3, sb);
    shanten_base_finish_excl_from_words(sb);
}

inline void shanten_base_step_header_from_parent(
    const ShantenBase6& parent,
    int f,
    int old_c,
    int delta,
    u32 new_w,
    int len_div3,
    ShantenBase6& out
) noexcept {
    const auto fu = static_cast<std::size_t>(f);
    const int s = static_cast<int>(kFaceSuit[fu]);
    for (int g = 0; g < 4; ++g) {
        out.code[g] = parent.code[g];
        out.row_w[g] = parent.row_w[g];
    }
    out.code[s] = parent.code[s] + delta * kFaceGroupDelta[fu];
    out.row_w[s] = new_w;
    out.len_div3 = static_cast<u8>(len_div3);
    out.excl_valid = 0U;

    if (len_div3 == 4) {
        const int new_c = old_c + delta;
        const int d_p = ((new_c >= 2) ? 1 : 0) - ((old_c >= 2) ? 1 : 0);
        const int d_k = ((new_c > 0) ? 1 : 0) - ((old_c > 0) ? 1 : 0);
        out.base_pairs = static_cast<u8>(static_cast<int>(parent.base_pairs) + d_p);
        out.base_kinds = static_cast<u8>(static_cast<int>(parent.base_kinds) + d_k);
        if (kFaceIsOrphan[fu] != 0U) {
            out.base_opairs = static_cast<u8>(static_cast<int>(parent.base_opairs) + d_p);
            out.base_okinds = static_cast<u8>(static_cast<int>(parent.base_okinds) + d_k);
        } else {
            out.base_opairs = parent.base_opairs;
            out.base_okinds = parent.base_okinds;
        }
    } else {
        out.base_pairs = 0U;
        out.base_kinds = 0U;
        out.base_opairs = 0U;
        out.base_okinds = 0U;
    }
}

inline void shanten_base_step_from_parent(
    const ShantenBase6& parent,
    int f,
    int old_c,
    int delta,
    u32 new_w,
    int len_div3,
    ShantenBase6& out
) noexcept {
    shanten_base_step_header_from_parent(parent, f, old_c, delta, new_w, len_div3, out);
    const int s = static_cast<int>(kFaceSuit[static_cast<std::size_t>(f)]);
    shanten_base_finish_excl_from_parent(parent, s, out);
}

inline int shanten_inc_1tile_from_word(
    const ShantenBase6& sb,
    int f,
    int old_c,
    int delta,
    int len_div3,
    u32 new_w
) noexcept {
    const auto fu = static_cast<std::size_t>(f);
    const int s = static_cast<int>(kFaceSuit[fu]);
    int best = shanten_std_from_word_fast(sb, s, new_w);
    if (len_div3 == 4) {
        const int new_c = old_c + delta;
        const int d_p = ((new_c >= 2) ? 1 : 0) - ((old_c >= 2) ? 1 : 0);
        const int d_k = ((new_c > 0) ? 1 : 0) - ((old_c > 0) ? 1 : 0);
        const int pairs = static_cast<int>(sb.base_pairs) + d_p;
        const int kinds = static_cast<int>(sb.base_kinds) + d_k;
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        if (dp < best) {
            best = dp;
        }
        if (kFaceIsOrphan[fu] != 0U) {
            const int opairs = static_cast<int>(sb.base_opairs) + d_p;
            const int okinds = static_cast<int>(sb.base_okinds) + d_k;
            const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
            if (dor < best) {
                best = dor;
            }
        } else {
            const int dor = 13 - static_cast<int>(sb.base_okinds) - ((sb.base_opairs > 0U) ? 1 : 0);
            if (dor < best) {
                best = dor;
            }
        }
    }
    return best;
}

inline int shanten_inc_1tile(
    const Tables& tables,
    const ShantenBase6& sb,
    int f,
    int old_c,
    int delta,
    int len_div3
) noexcept {
    const auto fu = static_cast<std::size_t>(f);
    const int s = static_cast<int>(kFaceSuit[fu]);
    const int new_code = sb.code[s] + delta * kFaceGroupDelta[fu];
    return shanten_inc_1tile_from_word(sb, f, old_c, delta, len_div3, tables.shanten[new_code]);
}

inline int shanten_swar(
    const Tables& tables,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int len_div3
) noexcept {
#if HYDRA3_MORTAL_SIMD_X86
    const __m128i d0 = unpack_sh_row_sse(tables.shanten[suit_code9(hm)]);
    const __m128i d1 = unpack_sh_row_sse(tables.shanten[suit_code9(hp)]);
    const __m128i d2 = unpack_sh_row_sse(tables.shanten[suit_code9(hs)]);
    const __m128i d3 = unpack_sh_row_sse(tables.shanten[honor_code7(hz)]);
    const int ld = clamp_int(len_div3, 0, 4);
    const __m128i rmask = _mm_load_si128(reinterpret_cast<const __m128i*>(kShRevCombMask[ld]));
#if defined(__AVX2__)
    const __m256i mp = merge_sh_dp_avx2_pair(_mm256_set_m128i(d2, d0), _mm256_set_m128i(d3, d1));
    const __m128i m01 = _mm256_castsi256_si128(mp);
    const __m128i m23 = _mm256_extracti128_si256(mp, 1);
#else
    const __m128i m01 = merge_sh_dp_sse(d0, d1);
    const __m128i m23 = merge_sh_dp_sse(d2, d3);
#endif
    int best = combine_sh_dp_sse(m01, _mm_shuffle_epi8(m23, rmask)) - 1;
#else
    u8 d0_0[5];
    u8 d0_1[5];
    u8 d1_0[5];
    u8 d1_1[5];
    u8 d2_0[5];
    u8 d2_1[5];
    u8 d3_0[5];
    u8 d3_1[5];
    unpack_sh_row_u8(tables.shanten[suit_code9(hm)], d0_0, d0_1);
    unpack_sh_row_u8(tables.shanten[suit_code9(hp)], d1_0, d1_1);
    unpack_sh_row_u8(tables.shanten[suit_code9(hs)], d2_0, d2_1);
    unpack_sh_row_u8(tables.shanten[honor_code7(hz)], d3_0, d3_1);
    u8 m01_0[5];
    u8 m01_1[5];
    u8 m23_0[5];
    u8 m23_1[5];
    merge_sh_dp_u8(d0_0, d0_1, d1_0, d1_1, m01_0, m01_1);
    merge_sh_dp_u8(d2_0, d2_1, d3_0, d3_1, m23_0, m23_1);
    int best = combine_sh_dp_u8_dyn(m01_0, m01_1, m23_0, m23_1, len_div3) - 1;
#endif
    if (len_div3 == 4) {
        constexpr u32 kSuitLsb = 0x01249249U;
        constexpr u32 kHonorLsb = 0x00049249U;
        constexpr u32 kTermLsb = 0x01000001U;
        const u32 pm = ((hm >> 1U) | (hm >> 2U)) & kSuitLsb;
        const u32 pp = ((hp >> 1U) | (hp >> 2U)) & kSuitLsb;
        const u32 ps = ((hs >> 1U) | (hs >> 2U)) & kSuitLsb;
        const u32 pz = ((hz >> 1U) | (hz >> 2U)) & kHonorLsb;
        const u32 km = (hm | (hm >> 1U) | (hm >> 2U)) & kSuitLsb;
        const u32 kp = (hp | (hp >> 1U) | (hp >> 2U)) & kSuitLsb;
        const u32 ks = (hs | (hs >> 1U) | (hs >> 2U)) & kSuitLsb;
        const u32 kz = (hz | (hz >> 1U) | (hz >> 2U)) & kHonorLsb;
        const int pz_c = std::popcount(pz);
        const int kz_c = std::popcount(kz);
        const int pairs = std::popcount(pm | (pp << 1U) | (ps << 2U)) + pz_c;
        const int kinds = std::popcount(km | (kp << 1U) | (ks << 2U)) + kz_c;
        const int opairs =
            std::popcount((pm & kTermLsb) | ((pp & kTermLsb) << 1U) | ((ps & kTermLsb) << 2U)) +
            pz_c;
        const int okinds =
            std::popcount((km & kTermLsb) | ((kp & kTermLsb) << 1U) | ((ks & kTermLsb) << 2U)) +
            kz_c;
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dp < best) {
            best = dp;
        }
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

// Table-free exact standard meld decomposition for a single suit (used only when tables==nullptr).
inline bool suit_all_melds_rec(int c[9], int r) noexcept {
    while (r < 9 && c[r] == 0) {
        ++r;
    }
    if (r >= 9) {
        return true;
    }
    if (c[r] >= 3) {
        c[r] -= 3;
        const bool ok = suit_all_melds_rec(c, r);
        c[r] += 3;
        if (ok) {
            return true;
        }
    }
    if (r <= 6 && c[r + 1] > 0 && c[r + 2] > 0) {
        --c[r];
        --c[r + 1];
        --c[r + 2];
        const bool ok = suit_all_melds_rec(c, r);
        ++c[r];
        ++c[r + 1];
        ++c[r + 2];
        if (ok) {
            return true;
        }
    }
    return false;
}

inline bool suit_can_complete_no_tables(const int src[9], bool need_pair) noexcept {
    int c[9];
    for (int r = 0; r < 9; ++r) {
        c[r] = src[r];
    }
    if (!need_pair) {
        return suit_all_melds_rec(c, 0);
    }
    for (int r = 0; r < 9; ++r) {
        if (c[r] >= 2) {
            c[r] -= 2;
            const bool ok = suit_all_melds_rec(c, 0);
            c[r] += 2;
            if (ok) {
                return true;
            }
        }
    }
    return false;
}

// Exact table-free shanten == 0 check for a (3 * len_div3 + 1)-tile hand (matching tables.shanten).
inline bool is_tenpai_no_tables(u32 hm, u32 hp, u32 hs, u32 hz, int len_div3) noexcept {
    int cnt[34];
    int pairs = 0;
    int kinds = 0;
    int opairs = 0;
    int okinds = 0;
    for (int f = 0; f < 34; ++f) {
        const int c = swar_cnt(hm, hp, hs, hz, f);
        cnt[f] = c;
        if (c > 0) {
            ++kinds;
            if (c >= 2) {
                ++pairs;
            }
            if (is_orphan_face(f)) {
                ++okinds;
                if (c >= 2) {
                    ++opairs;
                }
            }
        }
    }
    if (len_div3 == 4) {
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        if (6 - pairs + mk == 0) {
            return true;
        }
        if (13 - okinds - ((opairs > 0) ? 1 : 0) == 0) {
            return true;
        }
    }
    int suit_sum[3] = {0, 0, 0};
    for (int s = 0; s < 3; ++s) {
        for (int r = 0; r < 9; ++r) {
            suit_sum[s] += cnt[s * 9 + r];
        }
    }
    for (int w = 0; w < 34; ++w) {
        if (cnt[w] >= 4) {
            continue;
        }
        ++cnt[w];
        if (w < 27) {
            ++suit_sum[w / 9];
        }
        int honor_pairs = 0;
        bool honor_ok = true;
        for (int h = 27; h < 34; ++h) {
            if (cnt[h] == 2) {
                ++honor_pairs;
            } else if (cnt[h] != 0 && cnt[h] != 3) {
                honor_ok = false;
                break;
            }
        }
        if (honor_ok && honor_pairs <= 1) {
            int rem2_suits = 0;
            bool rem_ok = true;
            for (int s = 0; s < 3; ++s) {
                const int r = suit_sum[s] % 3;
                if (r == 1) {
                    rem_ok = false;
                    break;
                }
                if (r == 2) {
                    ++rem2_suits;
                }
            }
            if (rem_ok && (honor_pairs + rem2_suits == 1)) {
                bool all_ok = true;
                for (int s = 0; s < 3; ++s) {
                    if (!suit_can_complete_no_tables(cnt + s * 9, (suit_sum[s] % 3) == 2)) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    return true;
                }
            }
        }
        if (w < 27) {
            --suit_sum[w / 9];
        }
        --cnt[w];
    }
    return false;
}

inline int ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

inline MortalPoint point_from_base(bool is_oya, int base) noexcept {
    MortalPoint pt{};
    if (is_oya) {
        pt.ron = ceil100(base * 6);
        pt.tsumo_ko = ceil100(base * 2);
        pt.tsumo_oya = 0;
        pt.tsumo_total = pt.tsumo_ko * 3;
    } else {
        pt.ron = ceil100(base * 4);
        pt.tsumo_oya = ceil100(base * 2);
        pt.tsumo_ko = ceil100(base);
        pt.tsumo_total = pt.tsumo_oya + pt.tsumo_ko * 2;
    }
    return pt;
}

inline MortalPoint point_calc(bool is_oya, int fu, int han) noexcept {
    int base = 0;
    if (han >= 13) {
        base = 8000;
    } else if (han >= 11) {
        base = 6000;
    } else if (han >= 8) {
        base = 4000;
    } else if (han >= 6) {
        base = 3000;
    } else if (han >= 5) {
        base = 2000;
    } else {
        const int raw = fu << (han + 2);
        base = (raw > 2000) ? 2000 : raw;
    }
    return point_from_base(is_oya, base);
}

inline float tsumo_pts_fast(bool is_oya, int fu_idx, int fu, int han) noexcept {
    const int oya = is_oya ? 1 : 0;
    if (han >= 5) {
        const int hi = (han >= 13) ? 8 : (han - 5);
        return kTsumoPtsHiLut[oya][hi];
    }
    if (fu_idx >= 0) {
        const int li = (han <= 1) ? 0 : (han - 1);
        return kTsumoPtsLoLut[oya][fu_idx][li];
    }
    return static_cast<float>(point_calc(is_oya, fu, han).tsumo_total);
}

inline bool pmask_bit(u32 m0, u32 m1, u32 m2, int bit) noexcept {
    if (bit < 32) {
        return ((m0 >> static_cast<u32>(bit)) & 1U) != 0U;
    }
    if (bit < 64) {
        return ((m1 >> static_cast<u32>(bit - 32)) & 1U) != 0U;
    }
    return ((m2 >> static_cast<u32>(bit - 64)) & 1U) != 0U;
}

inline void pack_action_mask87(const u8* mask87, u32& m0, u32& m1, u32& m2) noexcept {
    m0 = 0U;
    m1 = 0U;
    m2 = 0U;
    for (int a = 0; a < 32; ++a) {
        if (mask87[a] != 0U) {
            m0 |= 1U << static_cast<u32>(a);
        }
    }
    for (int a = 0; a < 32; ++a) {
        if (mask87[32 + a] != 0U) {
            m1 |= 1U << static_cast<u32>(a);
        }
    }
    for (int a = 0; a < kMaxActions - 64; ++a) {
        if (mask87[64 + a] != 0U) {
            m2 |= 1U << static_cast<u32>(a);
        }
    }
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
