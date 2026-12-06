#pragma once

#include <cmath>
#include <cstdint>

#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_search_mbgfn.cuh"

#if defined(__CUDACC__)
#define HYDRA3_V8_SWAR_HD __host__ __device__ __forceinline__
#else
#define HYDRA3_V8_SWAR_HD inline
#endif

namespace hydra3::kernels::v8::detail {

inline constexpr int kFaces34 = 34;
inline constexpr int kIds37 = 37;
inline constexpr int kRed5ManId = 34;
inline constexpr int kRed5PinId = 35;
inline constexpr int kRed5SouId = 36;
inline constexpr int kShuntsuEnd = 30;
inline constexpr int kKoutsuEnd = 67;
inline constexpr int kPairEnd = 104;
inline constexpr int kTaatsuEnd = 161;
inline constexpr int kSingletonStart = 162;

struct BlockDesc {
    std::uint8_t n = 0U;
    std::uint8_t t0 = 0U;
    std::uint8_t t1 = 0U;
    std::uint8_t t2 = 0U;
};

HYDRA3_V8_SWAR_HD std::uint64_t splitmix64_next(std::uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

HYDRA3_V8_SWAR_HD float uniform_open01(std::uint64_t& state) noexcept {
    const auto bits = static_cast<std::uint32_t>(splitmix64_next(state) >> 40U);
    return (static_cast<float>(bits) + 0.5f) * (1.0f / 16777216.0f);
}

HYDRA3_V8_SWAR_HD int popcnt64(std::uint64_t x) noexcept {
#if defined(__CUDA_ARCH__)
    return __popcll(static_cast<unsigned long long>(x));
#else
    return __builtin_popcountll(x);
#endif
}

#if defined(__CUDACC__)
__device__ __forceinline__ void pdl_wait_dependents() noexcept {
#if defined(HYDRA3_V8_HAS_PDL) && HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() noexcept {
#if defined(HYDRA3_V8_HAS_PDL) && HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
#endif

// Map a 37-identity tile id to its 34-face index (0..33).
HYDRA3_V8_SWAR_HD int id37_to_face34(int id37) noexcept {
    if (id37 == kRed5ManId) {
        return 4;
    }
    if (id37 == kRed5PinId) {
        return 13;
    }
    if (id37 == kRed5SouId) {
        return 22;
    }
    return id37;
}

HYDRA3_V8_SWAR_HD bool is_red5_id37(int id37) noexcept {
    return id37 >= kRed5ManId && id37 <= kRed5SouId;
}

HYDRA3_V8_SWAR_HD bool is_five_face34(int face34) noexcept {
    return face34 == 4 || face34 == 13 || face34 == 22;
}

// Read folded 34-face tile count (0..4) from 4-u32 SWAR representation.
HYDRA3_V8_SWAR_HD int swar_get_face34(const SwarPool16B& p, int face34) noexcept {
    if (face34 < 0 || face34 >= kFaces34) {
        return 0;
    }
    if (face34 < 9) {
        return static_cast<int>((p.words[0] >> static_cast<std::uint32_t>(face34 * 3)) & 7U);
    }
    if (face34 < 18) {
        return static_cast<int>((p.words[1] >> static_cast<std::uint32_t>((face34 - 9) * 3)) & 7U);
    }
    if (face34 < 27) {
        return static_cast<int>((p.words[2] >> static_cast<std::uint32_t>((face34 - 18) * 3)) & 7U);
    }
    return static_cast<int>((p.words[3] >> static_cast<std::uint32_t>((face34 - 27) * 3)) & 7U);
}

// Read red-five ownership bit (0 or 1) packed in kHandZ bits 21..23.
HYDRA3_V8_SWAR_HD int swar_has_red5(const SwarPool16B& p, int suit) noexcept {
    if (suit < 0 || suit > 2) {
        return 0;
    }
    return static_cast<int>((p.words[3] >> static_cast<std::uint32_t>(21 + suit)) & 1U);
}

// Exact 37-identity tile count: black-5s in {4,13,22} (0..3), red-5s in {34,35,36} (0..1).
HYDRA3_V8_SWAR_HD int swar_get_id37(const SwarPool16B& p, int id37) noexcept {
    if (id37 < 0 || id37 >= kIds37) {
        return 0;
    }
    if (id37 >= kRed5ManId) {
        return swar_has_red5(p, id37 - kRed5ManId);
    }
    const int folded = swar_get_face34(p, id37);
    if (id37 == 4) {
        return folded - swar_has_red5(p, 0);
    }
    if (id37 == 13) {
        return folded - swar_has_red5(p, 1);
    }
    if (id37 == 22) {
        return folded - swar_has_red5(p, 2);
    }
    return folded;
}

HYDRA3_V8_SWAR_HD int ctz64(std::uint64_t x) noexcept {
#if defined(__CUDA_ARCH__)
    return __ffsll(static_cast<long long>(x)) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

HYDRA3_V8_SWAR_HD std::uint32_t swar_word(const SwarPool16B& p, int idx) noexcept {
    if (idx == 0) {
        return p.words[0];
    }
    if (idx == 1) {
        return p.words[1];
    }
    if (idx == 2) {
        return p.words[2];
    }
    return p.words[3];
}

HYDRA3_V8_SWAR_HD void swar_set_word(SwarPool16B& p, int idx, std::uint32_t v) noexcept {
    if (idx == 0) {
        p.words[0] = v;
    } else if (idx == 1) {
        p.words[1] = v;
    } else if (idx == 2) {
        p.words[2] = v;
    } else {
        p.words[3] = v;
    }
}

HYDRA3_V8_SWAR_HD void swar_add_id37(SwarPool16B& p, int id37, int delta) noexcept {
    if (id37 < 0 || id37 >= kIds37 || delta == 0) {
        return;
    }
    const int face34 = id37_to_face34(id37);
    const int cur = swar_get_face34(p, face34);
    const int next = cur + delta;
    const auto clamped = static_cast<std::uint32_t>(next < 0 ? 0 : (next > 4 ? 4 : next));
    if (face34 >= 0 && face34 < 27) {
        const int suit = face34 / 9;
        const int rank = face34 % 9;
        const std::uint32_t shift = static_cast<std::uint32_t>(rank * 3) & 31U;
        const std::uint32_t old_w = swar_word(p, suit);
        const std::uint32_t suit_sum = (old_w >> 27U) & 31U;
        const int next_sum = static_cast<int>(suit_sum) + (static_cast<int>(clamped) - cur);
        const auto clamped_sum =
            static_cast<std::uint32_t>(next_sum < 0 ? 0 : (next_sum > 31 ? 31 : next_sum));
        std::uint32_t w = old_w & ~(7U << shift) & ~(31U << 27U);
        w |= (clamped << shift) | (clamped_sum << 27U);
        swar_set_word(p, suit, w);
    } else if (face34 >= 27 && face34 < kFaces34) {
        const std::uint32_t shift = static_cast<std::uint32_t>((face34 - 27) * 3) & 31U;
        p.words[3] = (p.words[3] & ~(7U << shift)) | (clamped << shift);
    }
    if (id37 >= kRed5ManId) {
        const std::uint32_t bit = 1U << static_cast<std::uint32_t>(21 + (id37 - kRed5ManId));
        if (delta > 0) {
            p.words[3] |= bit;
        } else {
            p.words[3] &= ~bit;
        }
    }
}

// Exact tile sum across all 34 folded faces (exact up to 36 tiles/suit = 136 total,
// never saturating the 5-bit bits-27..31 hand-only suit_sum cache on full WallBag pools).
HYDRA3_V8_SWAR_HD int swar_total_tiles(const SwarPool16B& p) noexcept {
    int sum = 0;
    for (int r = 0; r < 9; ++r) {
        const auto sh = static_cast<std::uint32_t>(r * 3);
        sum += static_cast<int>((p.words[0] >> sh) & 7U);
        sum += static_cast<int>((p.words[1] >> sh) & 7U);
        sum += static_cast<int>((p.words[2] >> sh) & 7U);
    }
    for (int h = 0; h < 7; ++h) {
        sum += static_cast<int>((p.words[3] >> static_cast<std::uint32_t>(h * 3)) & 7U);
    }
    return sum;
}

HYDRA3_V8_SWAR_HD SwarPool16B swar_pack_from_counts37(const std::uint8_t counts37[37]) noexcept {
    SwarPool16B out{};
    for (int id = 0; id < kIds37; ++id) {
        const int c = static_cast<int>(counts37[id]);
        if (c > 0) {
            swar_add_id37(out, id, c);
        }
    }
    return out;
}

HYDRA3_V8_SWAR_HD SwarPool16B particle_get_opp(const Particle48B& part, int opp) noexcept {
    SwarPool16B h{};
    if (opp == 0) {
        h.words[0] = part.opp_swar[0];
        h.words[1] = part.opp_swar[1];
        h.words[2] = part.opp_swar[2];
        h.words[3] = part.opp_swar[3];
    } else if (opp == 1) {
        h.words[0] = part.opp_swar[4];
        h.words[1] = part.opp_swar[5];
        h.words[2] = part.opp_swar[6];
        h.words[3] = part.opp_swar[7];
    } else {
        h.words[0] = part.opp_swar[8];
        h.words[1] = part.opp_swar[9];
        h.words[2] = part.opp_swar[10];
        h.words[3] = part.opp_swar[11];
    }
    return h;
}

HYDRA3_V8_SWAR_HD void particle_set_opp(Particle48B& part, int opp, const SwarPool16B& h) noexcept {
    if (opp == 0) {
        part.opp_swar[0] = h.words[0];
        part.opp_swar[1] = h.words[1];
        part.opp_swar[2] = h.words[2];
        part.opp_swar[3] = h.words[3];
    } else if (opp == 1) {
        part.opp_swar[4] = h.words[0];
        part.opp_swar[5] = h.words[1];
        part.opp_swar[6] = h.words[2];
        part.opp_swar[7] = h.words[3];
    } else {
        part.opp_swar[8] = h.words[0];
        part.opp_swar[9] = h.words[1];
        part.opp_swar[10] = h.words[2];
        part.opp_swar[11] = h.words[3];
    }
}

// Compute residual WallBag = u_total - H_0 - H_1 - H_2 and verify exact 37-id conservation.
HYDRA3_V8_SWAR_HD bool swar_compute_wall_bag(
    const SwarPool16B& u_total,
    const Particle48B& part,
    SwarPool16B& wall_out
) noexcept {
    wall_out = u_total;
    for (int opp = 0; opp < 3; ++opp) {
        const SwarPool16B h = particle_get_opp(part, opp);
        for (int id = 0; id < kIds37; ++id) {
            const int hc = swar_get_id37(h, id);
            if (hc == 0) {
                continue;
            }
            if (swar_get_id37(wall_out, id) < hc) {
                return false;
            }
            swar_add_id37(wall_out, id, -hc);
        }
    }
    return true;
}

// Closed-form decoder for the exact 199-token MB-GFN vocabulary (0=EMPTY,
// 1..30 shuntsu, 31..67 koutsu, 68..104 pairs, 105..161 wait-taatsu, 162..198 singletons).
HYDRA3_V8_SWAR_HD BlockDesc mbgfn_decode_block(int token_id) noexcept {
    BlockDesc d{};
    if (token_id <= 0 || token_id >= kMbgfnVocabSize) {
        return d;
    }
    if (token_id <= 21) {
        const int idx = token_id - 1;
        const int base = (idx / 7) * 9 + (idx % 7);
        d.n = 3U;
        d.t0 = static_cast<std::uint8_t>(base);
        d.t1 = static_cast<std::uint8_t>(base + 1);
        d.t2 = static_cast<std::uint8_t>(base + 2);
        return d;
    }
    if (token_id <= kShuntsuEnd) {
        const int idx = token_id - 22;
        const int suit = idx / 3;
        const int which = idx % 3;
        const int r0 = suit * 9 + 2 + which;
        const auto red = static_cast<std::uint8_t>(kRed5ManId + suit);
        d.n = 3U;
        d.t0 = (which == 2) ? red : static_cast<std::uint8_t>(r0);
        d.t1 = (which == 1) ? red : static_cast<std::uint8_t>(r0 + 1);
        d.t2 = (which == 0) ? red : static_cast<std::uint8_t>(r0 + 2);
        return d;
    }
    if (token_id <= 64) {
        const auto f = static_cast<std::uint8_t>(token_id - 31);
        d.n = 3U;
        d.t0 = f;
        d.t1 = f;
        d.t2 = f;
        return d;
    }
    if (token_id <= kKoutsuEnd) {
        const int suit = token_id - 65;
        const auto blk = static_cast<std::uint8_t>(suit * 9 + 4);
        d.n = 3U;
        d.t0 = blk;
        d.t1 = blk;
        d.t2 = static_cast<std::uint8_t>(kRed5ManId + suit);
        return d;
    }
    if (token_id <= 101) {
        const auto f = static_cast<std::uint8_t>(token_id - 68);
        d.n = 2U;
        d.t0 = f;
        d.t1 = f;
        return d;
    }
    if (token_id <= kPairEnd) {
        const int suit = token_id - 102;
        d.n = 2U;
        d.t0 = static_cast<std::uint8_t>(suit * 9 + 4);
        d.t1 = static_cast<std::uint8_t>(kRed5ManId + suit);
        return d;
    }
    if (token_id <= 128) {
        const int idx = token_id - 105;
        const int base = (idx / 8) * 9 + (idx % 8);
        d.n = 2U;
        d.t0 = static_cast<std::uint8_t>(base);
        d.t1 = static_cast<std::uint8_t>(base + 1);
        return d;
    }
    if (token_id <= 149) {
        const int idx = token_id - 129;
        const int base = (idx / 7) * 9 + (idx % 7);
        d.n = 2U;
        d.t0 = static_cast<std::uint8_t>(base);
        d.t1 = static_cast<std::uint8_t>(base + 2);
        return d;
    }
    if (token_id <= 155) {
        const int idx = token_id - 150;
        const int suit = idx / 2;
        const int side = idx & 1;
        d.n = 2U;
        d.t0 = (side == 0) ? static_cast<std::uint8_t>(suit * 9 + 3)
                           : static_cast<std::uint8_t>(kRed5ManId + suit);
        d.t1 = (side == 0) ? static_cast<std::uint8_t>(kRed5ManId + suit)
                           : static_cast<std::uint8_t>(suit * 9 + 5);
        return d;
    }
    if (token_id <= kTaatsuEnd) {
        const int idx = token_id - 156;
        const int suit = idx / 2;
        const int side = idx & 1;
        d.n = 2U;
        d.t0 = (side == 0) ? static_cast<std::uint8_t>(suit * 9 + 2)
                           : static_cast<std::uint8_t>(kRed5ManId + suit);
        d.t1 = (side == 0) ? static_cast<std::uint8_t>(kRed5ManId + suit)
                           : static_cast<std::uint8_t>(suit * 9 + 6);
        return d;
    }
    d.n = 1U;
    d.t0 = static_cast<std::uint8_t>(token_id - kSingletonStart);
    return d;
}

HYDRA3_V8_SWAR_HD bool mbgfn_block_fits(const SwarPool16B& pool, int token_id) noexcept {
    if (token_id == 0) {
        return true;
    }
    const BlockDesc d = mbgfn_decode_block(token_id);
    if (d.n == 0U) {
        return false;
    }
    if (d.n == 1U) {
        return swar_get_id37(pool, static_cast<int>(d.t0)) >= 1;
    }
    if (d.n == 2U) {
        if (d.t0 == d.t1) {
            return swar_get_id37(pool, static_cast<int>(d.t0)) >= 2;
        }
        return swar_get_id37(pool, static_cast<int>(d.t0)) >= 1 &&
            swar_get_id37(pool, static_cast<int>(d.t1)) >= 1;
    }
    if (d.t0 == d.t1 && d.t1 == d.t2) {
        return swar_get_id37(pool, static_cast<int>(d.t0)) >= 3;
    }
    if (d.t0 == d.t1) {
        return swar_get_id37(pool, static_cast<int>(d.t0)) >= 2 &&
            swar_get_id37(pool, static_cast<int>(d.t2)) >= 1;
    }
    return swar_get_id37(pool, static_cast<int>(d.t0)) >= 1 &&
        swar_get_id37(pool, static_cast<int>(d.t1)) >= 1 &&
        swar_get_id37(pool, static_cast<int>(d.t2)) >= 1;
}

HYDRA3_V8_SWAR_HD void mbgfn_apply_block(SwarPool16B& pool, int token_id, int sign) noexcept {
    const BlockDesc d = mbgfn_decode_block(token_id);
    if (d.n >= 1U) {
        swar_add_id37(pool, static_cast<int>(d.t0), sign);
    }
    if (d.n >= 2U) {
        swar_add_id37(pool, static_cast<int>(d.t1), sign);
    }
    if (d.n >= 3U) {
        swar_add_id37(pool, static_cast<int>(d.t2), sign);
    }
}

// Compute 34-face winning wait bitmask for wait blocks (pairs, taatsu, singletons).
// Used strictly for public opp_furiten_by_discard wait exclusion (NEVER ownership!).
HYDRA3_V8_SWAR_HD std::uint64_t mbgfn_wait_faces_mask34(int token_id) noexcept {
    const BlockDesc d = mbgfn_decode_block(token_id);
    if (d.n == 1U) {
        return 1ULL << static_cast<std::uint32_t>(id37_to_face34(static_cast<int>(d.t0)));
    }
    if (d.n != 2U) {
        return 0ULL;
    }
    const int f0 = id37_to_face34(static_cast<int>(d.t0));
    const int f1 = id37_to_face34(static_cast<int>(d.t1));
    if (f0 == f1) {
        return 1ULL << static_cast<std::uint32_t>(f0);
    }
    const int lo = (f0 < f1) ? f0 : f1;
    const int hi = (f0 < f1) ? f1 : f0;
    if (hi - lo == 2) {
        return 1ULL << static_cast<std::uint32_t>(lo + 1);
    }
    const int rank_lo = lo % 9;
    std::uint64_t mask = 0ULL;
    if (rank_lo > 0) {
        mask |= 1ULL << static_cast<std::uint32_t>(lo - 1);
    }
    if (rank_lo + 1 < 8) {
        mask |= 1ULL << static_cast<std::uint32_t>(hi + 1);
    }
    return mask;
}

HYDRA3_V8_SWAR_HD StructMask161 mbgfn_compute_fit_mask161(const SwarPool16B& pool) noexcept {
    StructMask161 m{};
    for (int id = 1; id <= kMbgfnStructBlocks; ++id) {
        if (mbgfn_block_fits(pool, id)) {
            const int bit = id - 1;
            const std::uint64_t b = 1ULL << static_cast<std::uint32_t>(bit & 63);
            if (bit < 64) {
                m.w[0] |= b;
            } else if (bit < 128) {
                m.w[1] |= b;
            } else {
                m.w[2] |= b;
            }
        }
    }
    return m;
}

// Exact count of fitting structured blocks with id in [1, max_id] in 3 popcounts (<5 ns).
HYDRA3_V8_SWAR_HD int mbgfn_popcount_prefix161(const StructMask161& m, int max_id) noexcept {
    if (max_id <= 0) {
        return 0;
    }
    const int cap = (max_id > kMbgfnStructBlocks) ? kMbgfnStructBlocks : max_id;
    int cnt = 0;
    if (cap >= 64) {
        cnt += popcnt64(m.w[0]);
    } else {
        const std::uint64_t lo = (1ULL << static_cast<std::uint32_t>(cap)) - 1ULL;
        return popcnt64(m.w[0] & lo);
    }
    if (cap >= 128) {
        cnt += popcnt64(m.w[1]);
    } else {
        const std::uint64_t mid = (1ULL << static_cast<std::uint32_t>(cap - 64)) - 1ULL;
        return cnt + popcnt64(m.w[1] & mid);
    }
    const int rem = cap - 128;
    const std::uint64_t hi =
        (rem >= 64) ? ~0ULL : ((1ULL << static_cast<std::uint32_t>(rem)) - 1ULL);
    return cnt + popcnt64(m.w[2] & hi);
}

// Exact count of distinct 37-identity tile types present in a SWAR pool (fitting singletons 162..198).
HYDRA3_V8_SWAR_HD int swar_distinct_id37_count(const SwarPool16B& p) noexcept {
    int cnt = 0;
    for (int id = 0; id < kIds37; ++id) {
        if (swar_get_id37(p, id) > 0) {
            ++cnt;
        }
    }
    return cnt;
}

// Exact backward-kernel predecessor count |S_t(h_rem, prev_id)| including EMPTY=0.
HYDRA3_V8_SWAR_HD int mbgfn_canonical_pred_count(const SwarPool16B& h_rem, int prev_id) noexcept {
    if (prev_id <= 0) {
        return 1;
    }
    const StructMask161 fit = mbgfn_compute_fit_mask161(h_rem);
    return 1 + mbgfn_popcount_prefix161(fit, prev_id);
}

// Exact step-matched backward predecessor count over {EMPTY} U [min_s, max_s] U optional singletons.
HYDRA3_V8_SWAR_HD int mbgfn_step_pred_count(
    const SwarPool16B& hand,
    int min_s,
    int max_s,
    bool allow_sing
) noexcept {
    int cnt = 1;
    if (min_s <= max_s && max_s >= 1 && min_s <= kMbgfnStructBlocks) {
        const int lo = (min_s < 1) ? 1 : min_s;
        const int hi = (max_s > kMbgfnStructBlocks) ? kMbgfnStructBlocks : max_s;
        const StructMask161 fit = mbgfn_compute_fit_mask161(hand);
        cnt += mbgfn_popcount_prefix161(fit, hi) - mbgfn_popcount_prefix161(fit, lo - 1);
    }
    if (allow_sing) {
        cnt += swar_distinct_id37_count(hand);
    }
    return cnt;
}

// Closed-form [lo_id, hi_id] range of structured blocks with exact tile cardinality req_n in {2, 3}.
HYDRA3_V8_SWAR_HD void mbgfn_size_matched_bounds(
    int cap,
    std::uint8_t req_n,
    int& lo_out,
    int& hi_out
) noexcept {
    if (req_n == 3U) {
        lo_out = 1;
        hi_out = (cap < kKoutsuEnd) ? cap : kKoutsuEnd;
    } else if (req_n == 2U) {
        lo_out = kKoutsuEnd + 1;
        hi_out = cap;
    } else {
        lo_out = kMbgfnStructBlocks + 1;
        hi_out = 0;
    }
}

HYDRA3_V8_SWAR_HD float v8_logf(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return logf(x);
#else
    return std::log(x);
#endif
}

HYDRA3_V8_SWAR_HD float v8_expf(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return expf(x);
#else
    return std::exp(x);
#endif
}

HYDRA3_V8_SWAR_HD float v8_fmaxf(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return fmaxf(a, b);
#else
    return std::fmax(a, b);
#endif
}

HYDRA3_V8_SWAR_HD void sample_masked_199_gumbel(
    const float* s_logits,
    const SwarPool16B& u_rem,
    int max_struct_id,
    int min_struct_id,
    bool allow_singletons,
    float inv_temp,
    std::uint64_t& rng,
    int& best_id,
    float& log_pf
) noexcept {
    float max_l = -1.0e30f;
    float best_g = -1.0e30f;
    best_id = 0;

    for (int id = 0; id < kMbgfnVocabSize; ++id) {
        bool ok = (id == 0);
        if (id >= 1 && id <= kMbgfnStructBlocks) {
            ok = (id >= min_struct_id) && (id <= max_struct_id) && mbgfn_block_fits(u_rem, id);
        } else if (id >= kSingletonStart) {
            ok = allow_singletons && mbgfn_block_fits(u_rem, id);
        }
        if (!ok) {
            continue;
        }
        const float l = s_logits[id] * inv_temp;
        max_l = v8_fmaxf(max_l, l);
        const float u = uniform_open01(rng);
        const float g = l - v8_logf(-v8_logf(u));
        if (g > best_g) {
            best_g = g;
            best_id = id;
        }
    }

    float z = 0.0f;
    for (int id = 0; id < kMbgfnVocabSize; ++id) {
        bool ok = (id == 0);
        if (id >= 1 && id <= kMbgfnStructBlocks) {
            ok = (id >= min_struct_id) && (id <= max_struct_id) && mbgfn_block_fits(u_rem, id);
        } else if (id >= kSingletonStart) {
            ok = allow_singletons && mbgfn_block_fits(u_rem, id);
        }
        if (ok) {
            z += v8_expf(s_logits[id] * inv_temp - max_l);
        }
    }
    const float chosen_l = s_logits[best_id] * inv_temp;
    log_pf = (chosen_l - max_l) - v8_logf(v8_fmaxf(z, 1.0e-30f));
}

HYDRA3_V8_SWAR_HD int sample_struct_range_gumbel_only(
    const float* s_logits,
    const SwarPool16B& u_rem,
    int lo_id,
    int hi_id,
    std::uint64_t& rng
) noexcept {
    float best_g = -1.0e30f;
    int best_id = 0;
    for (int id = lo_id; id <= hi_id; ++id) {
        if (!mbgfn_block_fits(u_rem, id)) {
            continue;
        }
        const float u = uniform_open01(rng);
        const float g = s_logits[id] - v8_logf(-v8_logf(u));
        if (g > best_g) {
            best_g = g;
            best_id = id;
        }
    }
    return best_id;
}

HYDRA3_V8_SWAR_HD float compute_struct_range_logz(
    const float* s_logits,
    const SwarPool16B& u_rem,
    int lo_id,
    int hi_id
) noexcept {
    float max_l = -1.0e30f;
    for (int id = lo_id; id <= hi_id; ++id) {
        if (mbgfn_block_fits(u_rem, id)) {
            max_l = v8_fmaxf(max_l, s_logits[id]);
        }
    }
    float z = 0.0f;
    for (int id = lo_id; id <= hi_id; ++id) {
        if (mbgfn_block_fits(u_rem, id)) {
            z += v8_expf(s_logits[id] - max_l);
        }
    }
    return max_l + v8_logf(v8_fmaxf(z, 1.0e-30f));
}

HYDRA3_V8_SWAR_HD void sample_struct_range_gumbel_and_logz(
    const float* s_logits,
    const SwarPool16B& u_rem,
    int lo_id,
    int hi_id,
    std::uint64_t& rng,
    int& best_id,
    float& log_z
) noexcept {
    float max_l = -1.0e30f;
    float best_g = -1.0e30f;
    best_id = 0;
    for (int id = lo_id; id <= hi_id; ++id) {
        if (!mbgfn_block_fits(u_rem, id)) {
            continue;
        }
        const float l = s_logits[id];
        max_l = v8_fmaxf(max_l, l);
        const float u = uniform_open01(rng);
        const float g = l - v8_logf(-v8_logf(u));
        if (g > best_g) {
            best_g = g;
            best_id = id;
        }
    }
    float z = 0.0f;
    for (int id = lo_id; id <= hi_id; ++id) {
        if (mbgfn_block_fits(u_rem, id)) {
            z += v8_expf(s_logits[id] - max_l);
        }
    }
    log_z = max_l + v8_logf(v8_fmaxf(z, 1.0e-30f));
}

HYDRA3_V8_SWAR_HD int pick_random_fitting_struct(
    const SwarPool16B& hand,
    int max_id,
    std::uint64_t& rng,
    int& count_out
) noexcept {
    int chosen = 0;
    int cnt = 0;
    for (int id = 1; id <= max_id; ++id) {
        if (!mbgfn_block_fits(hand, id)) {
            continue;
        }
        ++cnt;
        if ((splitmix64_next(rng) % static_cast<std::uint64_t>(cnt)) == 0ULL) {
            chosen = id;
        }
    }
    count_out = cnt;
    return chosen;
}

HYDRA3_V8_SWAR_HD int pick_random_tile_id37(const SwarPool16B& hand, std::uint64_t& rng) noexcept {
    int chosen = -1;
    int seen = 0;
    for (int id = 0; id < kIds37; ++id) {
        const int c = swar_get_id37(hand, id);
        if (c <= 0) {
            continue;
        }
        seen += c;
        if ((splitmix64_next(rng) % static_cast<std::uint64_t>(seen)) <
            static_cast<std::uint64_t>(c)) {
            chosen = id;
        }
    }
    return chosen;
}

// Chiitoitsu red-5-safe pair feasibility: checks total 34-face availability u(5x)+u(0x)>=2.
HYDRA3_V8_SWAR_HD bool mbgfn_chiitoitsu_pair_feasible(
    const SwarPool16B& u_rem,
    int face34
) noexcept {
    return swar_get_face34(u_rem, face34) >= 2;
}

// Kokushi Musou 2-step feasibility check over the 13 Yaochuuhai faces (zero arrays -> STACK: 0).
HYDRA3_V8_SWAR_HD bool mbgfn_kokushi_feasible(const SwarPool16B& u_rem) noexcept {
    std::uint64_t yao = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) | (1ULL << 18U) |
        (1ULL << 26U) | (0x7FULL << 27U);
    int present = 0;
    bool has_pair = false;
    while (yao != 0ULL) {
        const int face = ctz64(yao);
        yao &= (yao - 1ULL);
        const int c = swar_get_face34(u_rem, face);
        if (c >= 1) {
            ++present;
        }
        if (c >= 2) {
            has_pair = true;
        }
    }
    return (present == 13) || (present == 12 && has_pair);
}

}  // namespace hydra3::kernels::v8::detail
