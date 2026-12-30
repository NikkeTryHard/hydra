#pragma once

namespace hydra3::tpu_ext {
namespace detail {
#if HYDRA3_MORTAL_SIMD_X86

alignas(16) inline constexpr u8 kShRevCombMask[5][16] = {
    {8, 7, 7, 7, 7, 7, 7, 7, 0, 7, 7, 7, 7, 7, 7, 7},
    {9, 8, 7, 7, 7, 7, 7, 7, 1, 0, 7, 7, 7, 7, 7, 7},
    {10, 9, 8, 7, 7, 7, 7, 7, 2, 1, 0, 7, 7, 7, 7, 7},
    {11, 10, 9, 8, 7, 7, 7, 7, 3, 2, 1, 0, 7, 7, 7, 7},
    {12, 11, 10, 9, 8, 7, 7, 7, 4, 3, 2, 1, 0, 7, 7, 7},
};

inline __m128i unpack_sh_row_sse(u32 packed) noexcept {
    const u64 lo = kShPrefixLut[packed & 0xFFU];
    const u64 hi = kShPrefixLut[(packed >> 10U) & 0xFFU] + kShBcastU64[(packed >> 8U) & 3U];
    return _mm_set_epi64x(static_cast<long long>(hi), static_cast<long long>(lo));
}

inline __m128i merge_sh_dp_sse(__m128i a, __m128i b) noexcept {
    const __m128i b1_0 =
        _mm_shuffle_epi8(b, _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 7, 7, 7));
    __m128i res = _mm_min_epu8(a, _mm_adds_epu8(_mm_slli_si128(a, 8), b1_0));

    const __m128i a1 =
        _mm_shuffle_epi8(a, _mm_setr_epi8(7, 0, 1, 2, 3, 7, 7, 7, 7, 8, 9, 10, 11, 7, 7, 7));
    res = _mm_min_epu8(
        res,
        _mm_min_epu8(
            _mm_adds_epu8(a1, _mm_shuffle_epi8(b, _mm_set1_epi8(1))),
            _mm_adds_epu8(
                _mm_slli_si128(a1, 8),
                _mm_shuffle_epi8(b, _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 9, 9, 9, 9, 9, 7, 7, 7))
            )
        )
    );

    const __m128i a2 =
        _mm_shuffle_epi8(a, _mm_setr_epi8(7, 7, 0, 1, 2, 7, 7, 7, 7, 7, 8, 9, 10, 7, 7, 7));
    res = _mm_min_epu8(
        res,
        _mm_min_epu8(
            _mm_adds_epu8(a2, _mm_shuffle_epi8(b, _mm_set1_epi8(2))),
            _mm_adds_epu8(
                _mm_slli_si128(a2, 8),
                _mm_shuffle_epi8(
                    b,
                    _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 10, 10, 10, 10, 10, 7, 7, 7)
                )
            )
        )
    );

    const __m128i a3 =
        _mm_shuffle_epi8(a, _mm_setr_epi8(7, 7, 7, 0, 1, 7, 7, 7, 7, 7, 7, 8, 9, 7, 7, 7));
    res = _mm_min_epu8(
        res,
        _mm_min_epu8(
            _mm_adds_epu8(a3, _mm_shuffle_epi8(b, _mm_set1_epi8(3))),
            _mm_adds_epu8(
                _mm_slli_si128(a3, 8),
                _mm_shuffle_epi8(
                    b,
                    _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 11, 11, 11, 11, 11, 7, 7, 7)
                )
            )
        )
    );

    const __m128i a4 =
        _mm_shuffle_epi8(a, _mm_setr_epi8(7, 7, 7, 7, 0, 7, 7, 7, 7, 7, 7, 7, 8, 7, 7, 7));
    res = _mm_min_epu8(
        res,
        _mm_min_epu8(
            _mm_adds_epu8(a4, _mm_shuffle_epi8(b, _mm_set1_epi8(4))),
            _mm_adds_epu8(
                _mm_slli_si128(a4, 8),
                _mm_shuffle_epi8(
                    b,
                    _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 12, 12, 12, 12, 12, 7, 7, 7)
                )
            )
        )
    );
    return res;
}

#if defined(__AVX2__)
inline __m256i merge_sh_dp_avx2_pair(__m256i a, __m256i b) noexcept {
    const __m256i b1_0 = _mm256_shuffle_epi8(
        b,
        _mm256_setr_epi8(
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            8,
            8,
            8,
            8,
            8,
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            8,
            8,
            8,
            8,
            8,
            7,
            7,
            7
        )
    );
    __m256i res = _mm256_min_epu8(a, _mm256_adds_epu8(_mm256_slli_si256(a, 8), b1_0));

    const __m256i a1 = _mm256_shuffle_epi8(
        a,
        _mm256_setr_epi8(
            7,
            0,
            1,
            2,
            3,
            7,
            7,
            7,
            7,
            8,
            9,
            10,
            11,
            7,
            7,
            7,
            7,
            0,
            1,
            2,
            3,
            7,
            7,
            7,
            7,
            8,
            9,
            10,
            11,
            7,
            7,
            7
        )
    );
    res = _mm256_min_epu8(
        res,
        _mm256_min_epu8(
            _mm256_adds_epu8(a1, _mm256_shuffle_epi8(b, _mm256_set1_epi8(1))),
            _mm256_adds_epu8(
                _mm256_slli_si256(a1, 8),
                _mm256_shuffle_epi8(
                    b,
                    _mm256_setr_epi8(
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        9,
                        9,
                        9,
                        9,
                        9,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        9,
                        9,
                        9,
                        9,
                        9,
                        7,
                        7,
                        7
                    )
                )
            )
        )
    );

    const __m256i a2 = _mm256_shuffle_epi8(
        a,
        _mm256_setr_epi8(
            7,
            7,
            0,
            1,
            2,
            7,
            7,
            7,
            7,
            7,
            8,
            9,
            10,
            7,
            7,
            7,
            7,
            7,
            0,
            1,
            2,
            7,
            7,
            7,
            7,
            7,
            8,
            9,
            10,
            7,
            7,
            7
        )
    );
    res = _mm256_min_epu8(
        res,
        _mm256_min_epu8(
            _mm256_adds_epu8(a2, _mm256_shuffle_epi8(b, _mm256_set1_epi8(2))),
            _mm256_adds_epu8(
                _mm256_slli_si256(a2, 8),
                _mm256_shuffle_epi8(
                    b,
                    _mm256_setr_epi8(
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        10,
                        10,
                        10,
                        10,
                        10,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        10,
                        10,
                        10,
                        10,
                        10,
                        7,
                        7,
                        7
                    )
                )
            )
        )
    );

    const __m256i a3 = _mm256_shuffle_epi8(
        a,
        _mm256_setr_epi8(
            7,
            7,
            7,
            0,
            1,
            7,
            7,
            7,
            7,
            7,
            7,
            8,
            9,
            7,
            7,
            7,
            7,
            7,
            7,
            0,
            1,
            7,
            7,
            7,
            7,
            7,
            7,
            8,
            9,
            7,
            7,
            7
        )
    );
    res = _mm256_min_epu8(
        res,
        _mm256_min_epu8(
            _mm256_adds_epu8(a3, _mm256_shuffle_epi8(b, _mm256_set1_epi8(3))),
            _mm256_adds_epu8(
                _mm256_slli_si256(a3, 8),
                _mm256_shuffle_epi8(
                    b,
                    _mm256_setr_epi8(
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        11,
                        11,
                        11,
                        11,
                        11,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        11,
                        11,
                        11,
                        11,
                        11,
                        7,
                        7,
                        7
                    )
                )
            )
        )
    );

    const __m256i a4 = _mm256_shuffle_epi8(
        a,
        _mm256_setr_epi8(
            7,
            7,
            7,
            7,
            0,
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            8,
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            0,
            7,
            7,
            7,
            7,
            7,
            7,
            7,
            8,
            7,
            7,
            7
        )
    );
    res = _mm256_min_epu8(
        res,
        _mm256_min_epu8(
            _mm256_adds_epu8(a4, _mm256_shuffle_epi8(b, _mm256_set1_epi8(4))),
            _mm256_adds_epu8(
                _mm256_slli_si256(a4, 8),
                _mm256_shuffle_epi8(
                    b,
                    _mm256_setr_epi8(
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        12,
                        12,
                        12,
                        12,
                        12,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        7,
                        12,
                        12,
                        12,
                        12,
                        12,
                        7,
                        7,
                        7
                    )
                )
            )
        )
    );
    return res;
}
#endif

#endif
}  // namespace detail
}  // namespace hydra3::tpu_ext
