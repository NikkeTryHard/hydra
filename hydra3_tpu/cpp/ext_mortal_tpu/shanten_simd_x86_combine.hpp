#pragma once

namespace hydra3::tpu_ext {
namespace detail {
#if HYDRA3_MORTAL_SIMD_X86

inline int combine_sh_dp_sse(__m128i n_vec, __m128i excl_comb) noexcept {
    const __m128i v = _mm_adds_epu8(n_vec, excl_comb);
    const __m128i m8 = _mm_min_epu8(v, _mm_srli_si128(v, 8));
#if defined(__SSE4_1__)
    const __m128i mp = _mm_minpos_epu16(_mm_cvtepu8_epi16(m8));
    return _mm_cvtsi128_si32(mp) & 0xFFFF;
#else
    const __m128i m4 = _mm_min_epu8(m8, _mm_srli_si128(m8, 4));
    const __m128i m2 = _mm_min_epu8(m4, _mm_srli_si128(m4, 2));
    const __m128i m1 = _mm_min_epu8(m2, _mm_srli_si128(m2, 1));
    return _mm_cvtsi128_si32(m1) & 0xFF;
#endif
}

// Branchless 4-instruction test: exists i in 0..15 with n_vec[i] + excl_comb[i] <= target_cost.
HYDRA3_MORTAL_ALWAYS_INLINE bool combine_sh_dp_le_sse(
    __m128i n_vec,
    __m128i excl_comb,
    __m128i target_v
) noexcept {
    const __m128i v = _mm_adds_epu8(n_vec, excl_comb);
    const __m128i eq = _mm_cmpeq_epi8(_mm_subs_epu8(v, target_v), _mm_setzero_si128());
    return _mm_movemask_epi8(eq) != 0;
}

#if defined(__AVX2__)
// Tests 2 candidates in the same suit simultaneously: low 16 bits = cand0, high 16 bits = cand1.
HYDRA3_MORTAL_ALWAYS_INLINE u32 combine_sh_dp_le_avx2_pair(
    __m128i n0,
    __m128i n1,
    __m256i excl2,
    __m256i target2,
    __m256i zero2
) noexcept {
    const __m256i nv = _mm256_set_m128i(n1, n0);
    const __m256i v = _mm256_adds_epu8(nv, excl2);
    const __m256i eq = _mm256_cmpeq_epi8(_mm256_subs_epu8(v, target2), zero2);
    return static_cast<u32>(_mm256_movemask_epi8(eq));
}
#endif

struct alignas(16) ShantenBase6 {
    int code[4] = {};
    u32 row_w[4] = {};
    u8 base_pairs = 0U;
    u8 base_kinds = 0U;
    u8 base_opairs = 0U;
    u8 base_okinds = 0U;
    u8 len_div3 = 4U;
    u8 excl_valid = 0U;
    alignas(16) __m128i m01 = {};
    alignas(16) __m128i m23 = {};
    alignas(16) __m128i excl_comb[4] = {};
};

inline void shanten_base_finish_excl_from_words(ShantenBase6& sb) noexcept {
    const __m128i d0 = unpack_sh_row_sse(sb.row_w[0]);
    const __m128i d1 = unpack_sh_row_sse(sb.row_w[1]);
    const __m128i d2 = unpack_sh_row_sse(sb.row_w[2]);
    const __m128i d3 = unpack_sh_row_sse(sb.row_w[3]);
    const int ld = clamp_int(static_cast<int>(sb.len_div3), 0, 4);
    const __m128i rmask = _mm_load_si128(reinterpret_cast<const __m128i*>(kShRevCombMask[ld]));

#if defined(__AVX2__)
    const __m256i m_pair =
        merge_sh_dp_avx2_pair(_mm256_set_m128i(d2, d0), _mm256_set_m128i(d3, d1));
    const __m128i m01 = _mm256_castsi256_si128(m_pair);
    const __m128i m23 = _mm256_extracti128_si256(m_pair, 1);
    sb.m01 = m01;
    sb.m23 = m23;
    const __m256i rmask2 = _mm256_broadcastsi128_si256(rmask);
    const __m256i e01 = _mm256_shuffle_epi8(
        merge_sh_dp_avx2_pair(_mm256_set_m128i(d0, d1), _mm256_set_m128i(m23, m23)),
        rmask2
    );
    const __m256i e23 = _mm256_shuffle_epi8(
        merge_sh_dp_avx2_pair(_mm256_set_m128i(m01, m01), _mm256_set_m128i(d2, d3)),
        rmask2
    );
    sb.excl_comb[0] = _mm256_castsi256_si128(e01);
    sb.excl_comb[1] = _mm256_extracti128_si256(e01, 1);
    sb.excl_comb[2] = _mm256_castsi256_si128(e23);
    sb.excl_comb[3] = _mm256_extracti128_si256(e23, 1);
#else
    sb.m01 = merge_sh_dp_sse(d0, d1);
    sb.m23 = merge_sh_dp_sse(d2, d3);
    sb.excl_comb[0] = _mm_shuffle_epi8(merge_sh_dp_sse(d1, sb.m23), rmask);
    sb.excl_comb[1] = _mm_shuffle_epi8(merge_sh_dp_sse(d0, sb.m23), rmask);
    sb.excl_comb[2] = _mm_shuffle_epi8(merge_sh_dp_sse(sb.m01, d3), rmask);
    sb.excl_comb[3] = _mm_shuffle_epi8(merge_sh_dp_sse(sb.m01, d2), rmask);
#endif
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
    const __m128i d0 = unpack_sh_row_sse(out.row_w[0]);
    const __m128i d1 = unpack_sh_row_sse(out.row_w[1]);
    const __m128i d2 = unpack_sh_row_sse(out.row_w[2]);
    const __m128i d3 = unpack_sh_row_sse(out.row_w[3]);
    const int ld = clamp_int(static_cast<int>(out.len_div3), 0, 4);
    const __m128i rmask = _mm_load_si128(reinterpret_cast<const __m128i*>(kShRevCombMask[ld]));

    out.excl_comb[s] = parent.excl_comb[s];
#if defined(__AVX2__)
    const __m256i rmask2 = _mm256_broadcastsi128_si256(rmask);
    if (s < 2) {
        const __m128i m23 = parent.m23;
        out.m23 = m23;
        const __m128i ds = (s == 0) ? d0 : d1;
        const __m256i p1 =
            merge_sh_dp_avx2_pair(_mm256_set_m128i(ds, d0), _mm256_set_m128i(m23, d1));
        const __m128i m01 = _mm256_castsi256_si128(p1);
        out.m01 = m01;
        out.excl_comb[1 - s] = _mm_shuffle_epi8(_mm256_extracti128_si256(p1, 1), rmask);
        const __m256i e23 = _mm256_shuffle_epi8(
            merge_sh_dp_avx2_pair(_mm256_set_m128i(m01, m01), _mm256_set_m128i(d2, d3)),
            rmask2
        );
        out.excl_comb[2] = _mm256_castsi256_si128(e23);
        out.excl_comb[3] = _mm256_extracti128_si256(e23, 1);
    } else {
        const __m128i m01 = parent.m01;
        out.m01 = m01;
        const __m128i ds = (s == 2) ? d2 : d3;
        const __m256i p1 =
            merge_sh_dp_avx2_pair(_mm256_set_m128i(m01, d2), _mm256_set_m128i(ds, d3));
        const __m128i m23 = _mm256_castsi256_si128(p1);
        out.m23 = m23;
        out.excl_comb[5 - s] = _mm_shuffle_epi8(_mm256_extracti128_si256(p1, 1), rmask);
        const __m256i e01 = _mm256_shuffle_epi8(
            merge_sh_dp_avx2_pair(_mm256_set_m128i(d0, d1), _mm256_set_m128i(m23, m23)),
            rmask2
        );
        out.excl_comb[0] = _mm256_castsi256_si128(e01);
        out.excl_comb[1] = _mm256_extracti128_si256(e01, 1);
    }
#else
    if (s < 2) {
        out.m23 = parent.m23;
        out.m01 = merge_sh_dp_sse(d0, d1);
        if (s == 0) {
            out.excl_comb[1] = _mm_shuffle_epi8(merge_sh_dp_sse(d0, out.m23), rmask);
        } else {
            out.excl_comb[0] = _mm_shuffle_epi8(merge_sh_dp_sse(d1, out.m23), rmask);
        }
        out.excl_comb[2] = _mm_shuffle_epi8(merge_sh_dp_sse(out.m01, d3), rmask);
        out.excl_comb[3] = _mm_shuffle_epi8(merge_sh_dp_sse(out.m01, d2), rmask);
    } else {
        out.m01 = parent.m01;
        out.m23 = merge_sh_dp_sse(d2, d3);
        out.excl_comb[0] = _mm_shuffle_epi8(merge_sh_dp_sse(d1, out.m23), rmask);
        out.excl_comb[1] = _mm_shuffle_epi8(merge_sh_dp_sse(d0, out.m23), rmask);
        if (s == 2) {
            out.excl_comb[3] = _mm_shuffle_epi8(merge_sh_dp_sse(out.m01, d2), rmask);
        } else {
            out.excl_comb[2] = _mm_shuffle_epi8(merge_sh_dp_sse(out.m01, d3), rmask);
        }
    }
#endif
    out.excl_valid = 1U;
}

inline int shanten_std_from_word_fast(const ShantenBase6& sb, int s, u32 new_w) noexcept {
    return combine_sh_dp_sse(unpack_sh_row_sse(new_w), sb.excl_comb[s]) - 1;
}

inline bool shanten_std_le_target_fast(
    const ShantenBase6& sb,
    int s,
    u32 new_w,
    __m128i target_v
) noexcept {
    return combine_sh_dp_le_sse(unpack_sh_row_sse(new_w), sb.excl_comb[s], target_v);
}

inline int shanten_std_from_sb_halves(const ShantenBase6& sb) noexcept {
    const int ld = clamp_int(static_cast<int>(sb.len_div3), 0, 4);
    const __m128i rmask = _mm_load_si128(reinterpret_cast<const __m128i*>(kShRevCombMask[ld]));
    return combine_sh_dp_sse(sb.m01, _mm_shuffle_epi8(sb.m23, rmask)) - 1;
}

#endif
}  // namespace detail
}  // namespace hydra3::tpu_ext
