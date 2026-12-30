#pragma once

#include "../tpu_aligned_slab.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

template <std::size_t kBytes>
inline void copy_packed_row_256b(void* __restrict__ dst, const void* __restrict__ src) noexcept {
    static_assert((kBytes % 256U) == 0U, "copy_packed_row_256b requires 256-byte multiple");
#if defined(__AVX512F__)
    auto* d = static_cast<char*>(dst);
    const auto* s = static_cast<const char*>(src);
    for (std::size_t off = 0U; off < kBytes; off += 256U) {
        const __m512i v0 = _mm512_loadu_si512(s + off + 0U);
        const __m512i v1 = _mm512_loadu_si512(s + off + 64U);
        const __m512i v2 = _mm512_loadu_si512(s + off + 128U);
        const __m512i v3 = _mm512_loadu_si512(s + off + 192U);
        _mm512_storeu_si512(d + off + 0U, v0);
        _mm512_storeu_si512(d + off + 64U, v1);
        _mm512_storeu_si512(d + off + 128U, v2);
        _mm512_storeu_si512(d + off + 192U, v3);
    }
#else
    std::memcpy(dst, src, kBytes);
#endif
}

}  // namespace hydra3::tpu_host
