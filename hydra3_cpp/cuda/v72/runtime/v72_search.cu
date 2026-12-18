#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_search.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/swar_hand.hpp"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr int kMaxAct = 125;
constexpr int kTokPubW = kV72PublicWireWidth;  // 128
constexpr int kTokPrivW = kV72PrivWireWidth;  // 144

template <typename T>
bool model_cfg_has_fact_a(const T* p) noexcept {
    if constexpr (requires { p->cfg.privq_factorization_a; }) {
        return p != nullptr && p->cfg.privq_factorization_a;
    } else {
        (void)p;
        return false;
    }
}

void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ U64 search_sm64(U64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

__device__ __forceinline__ std::uint16_t f2bf_u16(float v) noexcept {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ U32 pack2_u16(std::uint16_t lo, std::uint16_t hi) noexcept {
    return static_cast<U32>(lo) | (static_cast<U32>(hi) << 16U);
}

__device__ __forceinline__ float clamp01(float x) noexcept {
    return fminf(1.0F, fmaxf(0.0F, x));
}

// Register-only zero-spill shanten DP matching mahcu/cuda/packet_v72.cu bit-for-bit.
struct SearchShDp32 {
    U32 w0;
    U32 w1;
};

__device__ __forceinline__ SearchShDp32 s_unpack_dp32(U32 packed) noexcept {
    U32 w0 = 0U;
    U32 s0 = 0U;
    U32 s1 = (packed >> 8U) & 3U;
    U32 w1 = s1;
#pragma unroll
    for (int s = 1; s <= 4; ++s) {
        s0 += (packed >> static_cast<U32>((s - 1) * 2)) & 3U;
        s1 += (packed >> static_cast<U32>((4 + s) * 2)) & 3U;
        w0 |= s0 << static_cast<U32>(s * 6);
        w1 |= s1 << static_cast<U32>(s * 6);
    }
    return SearchShDp32{w0, w1};
}

__device__ __forceinline__ SearchShDp32 s_merge_dp32(SearchShDp32 a, SearchShDp32 b) noexcept {
    U32 o0 = 0U;
    U32 o1 = 0U;
#pragma unroll
    for (int s = 0; s <= 4; ++s) {
        U32 best0 = 63U;
        U32 best1 = 63U;
#pragma unroll
        for (int k = 0; k <= s; ++k) {
            const U32 sa = static_cast<U32>((s - k) * 6);
            const U32 sb = static_cast<U32>(k * 6);
            const U32 a0 = (a.w0 >> sa) & 0x3FU;
            const U32 a1 = (a.w1 >> sa) & 0x3FU;
            const U32 b0 = (b.w0 >> sb) & 0x3FU;
            const U32 b1 = (b.w1 >> sb) & 0x3FU;
            const U32 c0 = a0 + b0;
            best0 = (c0 < best0) ? c0 : best0;
            const U32 c1 = (a1 + b0) < (a0 + b1) ? (a1 + b0) : (a0 + b1);
            best1 = (c1 < best1) ? c1 : best1;
        }
        o0 |= best0 << static_cast<U32>(s * 6);
        o1 |= best1 << static_cast<U32>(s * 6);
    }
    return SearchShDp32{o0, o1};
}

__device__ __forceinline__ int s_combine_dp32(SearchShDp32 a, SearchShDp32 b, int tsets) noexcept {
    U32 best = 63U;
    for (int k = 0; k <= tsets; ++k) {
        const U32 sa = static_cast<U32>((tsets - k) * 6);
        const U32 sb = static_cast<U32>(k * 6);
        const U32 a0 = (a.w0 >> sa) & 0x3FU;
        const U32 a1 = (a.w1 >> sa) & 0x3FU;
        const U32 b0 = (b.w0 >> sb) & 0x3FU;
        const U32 b1 = (b.w1 >> sb) & 0x3FU;
        const U32 c = (a1 + b0) < (a0 + b1) ? (a1 + b0) : (a0 + b1);
        best = (c < best) ? c : best;
    }
    return static_cast<int>(best);
}

__device__ __forceinline__ int s_pow5(int e) noexcept {
    int r = 1;
    for (int i = e; i < 8; ++i) {
        r *= 5;
    }
    return r;
}

__device__ __forceinline__ int s_opp_shanten_swapped(
    const mahcu::Tables& tables,
    const std::uint8_t hand[34],
    int meld_count,
    int out_f,
    int in_f
) noexcept {
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    int c3 = static_cast<int>(mahcu::kSuitCodeCount);
    int pairs = 0;
    int kinds = 0;
    int opairs = 0;
    int okinds = 0;
    for (int f = 0; f < 34; ++f) {
        const int c = static_cast<int>(hand[f]) + ((f == in_f) ? 1 : 0) - ((f == out_f) ? 1 : 0);
        if (f < 9) {
            c0 += c * s_pow5(f);
        } else if (f < 18) {
            c1 += c * s_pow5(f - 9);
        } else if (f < 27) {
            c2 += c * s_pow5(f - 18);
        } else {
            c3 += c * s_pow5(f - 27 + 2);
        }
        pairs += (c >= 2) ? 1 : 0;
        kinds += (c > 0) ? 1 : 0;
        if (f == 0 || f == 8 || f == 9 || f == 17 || f == 18 || f == 26 || f >= 27) {
            opairs += (c >= 2) ? 1 : 0;
            okinds += (c > 0) ? 1 : 0;
        }
    }
    const SearchShDp32 d0 = s_unpack_dp32(__ldg(&tables.shanten[c0]));
    const SearchShDp32 d1 = s_unpack_dp32(__ldg(&tables.shanten[c1]));
    const SearchShDp32 d2 = s_unpack_dp32(__ldg(&tables.shanten[c2]));
    const SearchShDp32 d3 = s_unpack_dp32(__ldg(&tables.shanten[c3]));
    const SearchShDp32 m01 = s_merge_dp32(d0, d1);
    const SearchShDp32 m23 = s_merge_dp32(d2, d3);
    const int tsets = (4 - meld_count < 0) ? 0 : ((4 - meld_count > 4) ? 4 : (4 - meld_count));
    const int dn = s_combine_dp32(m01, m23, tsets) - 1;
    const int mk = 7 - kinds;
    const int dp = (meld_count == 0) ? (7 - pairs + (mk > 0 ? mk : 0) - 1) : 14;
    const int dor = (meld_count == 0) ? (14 - okinds - (opairs > 0 ? 1 : 0) - 1) : 14;
    const int b1 = (dn < dp) ? dn : dp;
    return (dor < b1) ? dor : b1;
}

__device__ __forceinline__ int s_opp_shanten(
    const mahcu::Tables& tables,
    const std::uint8_t hand[34],
    int meld_count
) noexcept {
    return s_opp_shanten_swapped(tables, hand, meld_count, -1, -1);
}

__device__ __forceinline__ bool s_is_legal_tenpai_swapped(
    const mahcu::Tables& tables,
    const std::uint8_t hand[34],
    int meld_count,
    int out_f,
    int in_f
) noexcept {
    U32 hm = 0U;
    U32 hp = 0U;
    U32 hs = 0U;
    U32 hz = 0U;
    U32 sm = 0U;
    U32 sp = 0U;
    U32 ss = 0U;
    int tot = 0;
    int term_tot = 0;
    int term_present = 0;
    int term_pairs = 0;
    for (int f = 0; f < 34; ++f) {
        const int ci = static_cast<int>(hand[f]) + ((f == in_f) ? 1 : 0) - ((f == out_f) ? 1 : 0);
        const U32 cu = static_cast<U32>(ci);
        tot += ci;
        if (f < 9) {
            hm |= cu << static_cast<U32>(f * 3);
            sm += cu;
        } else if (f < 18) {
            hp |= cu << static_cast<U32>((f - 9) * 3);
            sp += cu;
        } else if (f < 27) {
            hs |= cu << static_cast<U32>((f - 18) * 3);
            ss += cu;
        } else {
            hz |= cu << static_cast<U32>((f - 27) * 3);
        }
        if (f == 0 || f == 8 || f == 9 || f == 17 || f == 18 || f == 26 || f >= 27) {
            term_tot += ci;
            if (ci > 0) {
                ++term_present;
                if (ci == 2) {
                    ++term_pairs;
                }
            }
        }
    }
    if (tables.hand_bits != nullptr && tables.suit_flags != nullptr) {
        const U64 cw = mahcu::swar::fast_can_win_mask(
            tables,
            hm | (sm << 27U),
            hp | (sp << 27U),
            hs | (ss << 27U),
            hz
        );
        if (cw != 0ULL) {
            return true;
        }
    }
    if (meld_count == 0 && tot == 13 && term_tot == 13 &&
        (term_present == 13 || (term_present == 12 && term_pairs == 1))) {
        return true;
    }
    return false;
}

// Kernel 1 (Rung-1): Conservation-exact world sampler from Actor's B1_CD1 [4, 37] marginals.
struct B1SampleArgs {
    const float* b1_probs_4x37 = nullptr;  // [4, 37]
    const float* row_sums_4 = nullptr;  // [4]
    const float* col_sums_37 = nullptr;  // [37]
    const std::uint8_t* forbid_4x37_opt = nullptr;  // optional [4, 37]
    std::uint8_t* worlds_out = nullptr;  // [K, 4, 37]
    int num_worlds = 0;
    float inv_temp = 1.0F;
    U64 rng_seed = 0ULL;
};

__device__ __forceinline__ int s_dora_next_face(int ind_face) noexcept {
    if (ind_face < 27) {
        const int suit = ind_face / 9;
        const int rank = ind_face - suit * 9;
        return suit * 9 + ((rank == 8) ? 0 : (rank + 1));
    }
    if (ind_face < 31) {
        return 27 + ((ind_face - 27 + 1) & 3);
    }
    return 31 + ((ind_face - 31 + 1) % 3);
}

__global__ void __launch_bounds__(32, 4) v72_search_b1_sample_worlds_kernel(B1SampleArgs a) {
    const int kw = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    if (kw >= a.num_worlds) {
        return;
    }
    __shared__ std::uint8_t s_ord[32][40];
    std::uint8_t* ord = s_ord[threadIdx.x];

    float r0 = a.row_sums_4[0];
    float r1 = a.row_sums_4[1];
    float r2 = a.row_sums_4[2];
    float r3 = a.row_sums_4[3];
    // Normalize B1_CD1 expected counts by original zone capacity so remaining capacity r_z
    // is NOT double-counted as r_z^2 during sequential without-replacement sampling.
    const float inv_r0 = 1.0F / fmaxf(r0, 1.0F);
    const float inv_r1 = 1.0F / fmaxf(r1, 1.0F);
    const float inv_r2 = 1.0F / fmaxf(r2, 1.0F);
    const float inv_r3 = 1.0F / fmaxf(r3, 1.0F);
    std::uint8_t* wout = a.worlds_out + static_cast<Sz>(kw) * 148U;
    U64 st = search_sm64(
        search_sm64(a.rng_seed) ^ search_sm64(static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL)
    );

    // World-keyed Fisher-Yates permutation over all 37 faces (eliminates order bias onto
    // Honors 27..33 and Red-5s 34..36; kept in shared memory for guaranteed STACK: 0).
    for (int i = 0; i < 37; ++i) {
        ord[i] = static_cast<std::uint8_t>(i);
    }
    for (int i = 36; i > 0; --i) {
        st = search_sm64(st);
        const int j = static_cast<int>(st % static_cast<U64>(i + 1));
        const std::uint8_t tmp = ord[i];
        ord[i] = ord[j];
        ord[j] = tmp;
    }

    for (int pos = 0; pos < 37; ++pos) {
        const int f = static_cast<int>(ord[pos]);
        const int copies = static_cast<int>(a.col_sums_37[f] + 0.5F);
        int c0 = 0;
        int c1 = 0;
        int c2 = 0;
        int c3 = 0;
        const float p0 = (a.b1_probs_4x37 != nullptr)
            ? powf(fmaxf(a.b1_probs_4x37[0 * 37 + f] * inv_r0, 1.0e-5F), a.inv_temp)
            : 1.0F;
        const float p1 = (a.b1_probs_4x37 != nullptr)
            ? powf(fmaxf(a.b1_probs_4x37[1 * 37 + f] * inv_r1, 1.0e-5F), a.inv_temp)
            : 1.0F;
        const float p2 = (a.b1_probs_4x37 != nullptr)
            ? powf(fmaxf(a.b1_probs_4x37[2 * 37 + f] * inv_r2, 1.0e-5F), a.inv_temp)
            : 1.0F;
        const float p3 = (a.b1_probs_4x37 != nullptr)
            ? powf(fmaxf(a.b1_probs_4x37[3 * 37 + f] * inv_r3, 1.0e-5F), a.inv_temp)
            : 1.0F;
        const bool ok0 = (a.forbid_4x37_opt == nullptr || a.forbid_4x37_opt[0 * 37 + f] == 0U);
        const bool ok1 = (a.forbid_4x37_opt == nullptr || a.forbid_4x37_opt[1 * 37 + f] == 0U);
        const bool ok2 = (a.forbid_4x37_opt == nullptr || a.forbid_4x37_opt[2 * 37 + f] == 0U);
        const bool ok3 = (a.forbid_4x37_opt == nullptr || a.forbid_4x37_opt[3 * 37 + f] == 0U);

        // Exact 14-subset Hall marriage supply over remaining shuffled faces ord[pos+1..36].
        int fut1 = 0, fut2 = 0, fut3 = 0, fut4 = 0, fut5 = 0, fut6 = 0, fut7 = 0;
        int fut8 = 0, fut9 = 0, fut10 = 0, fut11 = 0, fut12 = 0, fut13 = 0, fut14 = 0;
        if (a.forbid_4x37_opt != nullptr && copies > 0) {
            for (int p2i = pos + 1; p2i < 37; ++p2i) {
                const int ff = static_cast<int>(ord[p2i]);
                const int cf = static_cast<int>(a.col_sums_37[ff] + 0.5F);
                if (cf <= 0) {
                    continue;
                }
                const int am = ((a.forbid_4x37_opt[0 * 37 + ff] == 0U) ? 1 : 0) |
                    ((a.forbid_4x37_opt[1 * 37 + ff] == 0U) ? 2 : 0) |
                    ((a.forbid_4x37_opt[2 * 37 + ff] == 0U) ? 4 : 0) |
                    ((a.forbid_4x37_opt[3 * 37 + ff] == 0U) ? 8 : 0);
                if ((am & 1) != 0)
                    fut1 += cf;
                if ((am & 2) != 0)
                    fut2 += cf;
                if ((am & 3) != 0)
                    fut3 += cf;
                if ((am & 4) != 0)
                    fut4 += cf;
                if ((am & 5) != 0)
                    fut5 += cf;
                if ((am & 6) != 0)
                    fut6 += cf;
                if ((am & 7) != 0)
                    fut7 += cf;
                if ((am & 8) != 0)
                    fut8 += cf;
                if ((am & 9) != 0)
                    fut9 += cf;
                if ((am & 10) != 0)
                    fut10 += cf;
                if ((am & 11) != 0)
                    fut11 += cf;
                if ((am & 12) != 0)
                    fut12 += cf;
                if ((am & 13) != 0)
                    fut13 += cf;
                if ((am & 14) != 0)
                    fut14 += cf;
            }
        }

        const int cur_am = (ok0 ? 1 : 0) | (ok1 ? 2 : 0) | (ok2 ? 4 : 0) | (ok3 ? 8 : 0);
        for (int cp = 0; cp < copies; ++cp) {
            const int rem_cp = copies - 1 - cp;
            float w0 = (r0 > 0.5F && ok0) ? (r0 * p0) : 0.0F;
            float w1 = (r1 > 0.5F && ok1) ? (r1 * p1) : 0.0F;
            float w2 = (r2 > 0.5F && ok2) ? (r2 * p2) : 0.0F;
            float w3 = (r3 > 0.5F && ok3) ? (r3 * p3) : 0.0F;
            if (a.forbid_4x37_opt != nullptr) {
                const int rc0 = static_cast<int>(r0 + 0.5F);
                const int rc1 = static_cast<int>(r1 + 0.5F);
                const int rc2 = static_cast<int>(r2 + 0.5F);
                const int rc3 = static_cast<int>(r3 + 0.5F);
                int hall_m = cur_am &
                    ((rc0 > 0 ? 1 : 0) | (rc1 > 0 ? 2 : 0) | (rc2 > 0 ? 4 : 0) | (rc3 > 0 ? 8 : 0));
                auto tight = [&](int sm, int cap_s, int fut_s) {
                    const int sup_s = fut_s + (((cur_am & sm) != 0) ? rem_cp : 0);
                    if (cap_s > sup_s) {
                        hall_m &= sm;
                    }
                };
                tight(1, rc0, fut1);
                tight(2, rc1, fut2);
                tight(3, rc0 + rc1, fut3);
                tight(4, rc2, fut4);
                tight(5, rc0 + rc2, fut5);
                tight(6, rc1 + rc2, fut6);
                tight(7, rc0 + rc1 + rc2, fut7);
                tight(8, rc3, fut8);
                tight(9, rc0 + rc3, fut9);
                tight(10, rc1 + rc3, fut10);
                tight(11, rc0 + rc1 + rc3, fut11);
                tight(12, rc2 + rc3, fut12);
                tight(13, rc0 + rc2 + rc3, fut13);
                tight(14, rc1 + rc2 + rc3, fut14);
                if (hall_m != 0) {
                    if ((hall_m & 1) == 0) {
                        w0 = 0.0F;
                    }
                    if ((hall_m & 2) == 0) {
                        w1 = 0.0F;
                    }
                    if ((hall_m & 4) == 0) {
                        w2 = 0.0F;
                    }
                    if ((hall_m & 8) == 0) {
                        w3 = 0.0F;
                    }
                }
            }
            float tot = w0 + w1 + w2 + w3;
            if (tot <= 0.0F) {
                w0 = (r0 > 0.5F) ? (r0 * p0) : 0.0F;
                w1 = (r1 > 0.5F) ? (r1 * p1) : 0.0F;
                w2 = (r2 > 0.5F) ? (r2 * p2) : 0.0F;
                w3 = (r3 > 0.5F) ? (r3 * p3) : 0.0F;
                tot = w0 + w1 + w2 + w3;
            }
            st = search_sm64(st);
            const float u = static_cast<float>(st >> 40U) * (1.0F / 16777216.0F) * tot;
            int picked = 3;
            if (u < w0) {
                picked = 0;
            } else if (u < w0 + w1) {
                picked = 1;
            } else if (u < w0 + w1 + w2) {
                picked = 2;
            } else if (w3 > 0.0F) {
                picked = 3;
            } else if (w2 > 0.0F) {
                picked = 2;
            } else if (w1 > 0.0F) {
                picked = 1;
            } else if (w0 > 0.0F) {
                picked = 0;
            } else if (r3 > 0.5F) {
                picked = 3;
            } else if (r2 > 0.5F) {
                picked = 2;
            } else if (r1 > 0.5F) {
                picked = 1;
            } else {
                picked = 0;
            }
            if (picked == 0) {
                ++c0;
                r0 -= 1.0F;
            } else if (picked == 1) {
                ++c1;
                r1 -= 1.0F;
            } else if (picked == 2) {
                ++c2;
                r2 -= 1.0F;
            } else {
                ++c3;
                r3 -= 1.0F;
            }
        }
        wout[0 * 37 + f] = static_cast<std::uint8_t>(c0);
        wout[1 * 37 + f] = static_cast<std::uint8_t>(c1);
        wout[2 * 37 + f] = static_cast<std::uint8_t>(c2);
        wout[3 * 37 + f] = static_cast<std::uint8_t>(c3);
    }
}

// Kernel 1b: Exact tile-conservation-preserving declared-riichi tenpai legality repair
// (1 warp/world, 4 warps/CTA, STACK: 0). Exits in < 1 ns when no opponent has declared riichi
// and leaves already-tenpai sampled hands untouched.
struct RiichiRepairArgs {
    mahcu::Tables tables{};
    const Bf16* tok_pub_96 = nullptr;  // [39, 128]
    const std::uint8_t* forbid_4x37_opt = nullptr;  // optional [4, 37]
    std::uint8_t* worlds_4x37 = nullptr;  // [K, 4, 37] in-place
    std::uint8_t* world_valid_out = nullptr;  // optional [K] 1 iff all riichi opps verified tenpai
    int num_worlds = 0;
    U64 rng_seed = 0ULL;
};

struct alignas(16) RiichiRepairSmem {
    std::uint8_t w4[4][37];
    std::uint8_t hand34[34];
    std::uint8_t donor34[34];
    std::uint8_t forbid34[34];
};

__device__ __forceinline__ int s_red_slot_for_face(int f) noexcept {
    return (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
}

__global__ void __launch_bounds__(128, 4) v72_search_enforce_riichi_tenpai_kernel(
    RiichiRepairArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kw = static_cast<int>(blockIdx.x) * 4 + warp;
    if (kw >= a.num_worlds || a.tok_pub_96 == nullptr || a.worlds_4x37 == nullptr ||
        a.tables.shanten == nullptr || a.tables.hand_bits == nullptr ||
        a.tables.suit_flags == nullptr) {
        return;
    }

    int riichi_mask = 0;
    if (__bfloat162float(a.tok_pub_96[35 * kTokPubW + 94]) > 0.5F) {
        riichi_mask |= 1;
    }
    if (__bfloat162float(a.tok_pub_96[36 * kTokPubW + 94]) > 0.5F) {
        riichi_mask |= 2;
    }
    if (__bfloat162float(a.tok_pub_96[37 * kTokPubW + 94]) > 0.5F) {
        riichi_mask |= 4;
    }
    if (riichi_mask == 0) {
        if (lane == 0 && a.world_valid_out != nullptr) {
            a.world_valid_out[kw] = 1U;
        }
        return;
    }

    __shared__ RiichiRepairSmem s_all[4];
    RiichiRepairSmem& ws = s_all[warp];

    std::uint8_t* g_w4 = a.worlds_4x37 + static_cast<Sz>(kw) * 148U;
    for (int idx = lane; idx < 148; idx += 32) {
        ws.w4[idx / 37][idx % 37] = g_w4[idx];
    }
    __syncwarp();

    const U64 perm_h = search_sm64(a.rng_seed ^ (static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL));
    const int p_id = static_cast<int>(perm_h % 6ULL);
    int ord0 = 0;
    int ord1 = 1;
    int ord2 = 2;
    if (p_id == 1) {
        ord0 = 0;
        ord1 = 2;
        ord2 = 1;
    } else if (p_id == 2) {
        ord0 = 1;
        ord1 = 0;
        ord2 = 2;
    } else if (p_id == 3) {
        ord0 = 1;
        ord1 = 2;
        ord2 = 0;
    } else if (p_id == 4) {
        ord0 = 2;
        ord1 = 0;
        ord2 = 1;
    } else if (p_id == 5) {
        ord0 = 2;
        ord1 = 1;
        ord2 = 0;
    }

    bool any_modified = false;
    for (int zi = 0; zi < 3; ++zi) {
        const int z = (zi == 0) ? ord0 : ((zi == 1) ? ord1 : ord2);
        if (((riichi_mask >> z) & 1) == 0) {
            continue;
        }
        __syncwarp();
        for (int f = lane; f < 34; f += 32) {
            const int rf = s_red_slot_for_face(f);
            std::uint8_t c = ws.w4[z][f];
            if (rf >= 0) {
                c = static_cast<std::uint8_t>(c + ws.w4[z][rf]);
            }
            ws.hand34[f] = c;
        }
        __syncwarp();

        int mc = 0;
        int cur_sh = 99;
        int already_ok = 1;
        if (lane == 0) {
            int tot = 0;
            for (int f = 0; f < 34; ++f) {
                tot += static_cast<int>(ws.hand34[f]);
            }
            mc = (13 - tot + 1) / 3;
            mc = (mc < 0) ? 0 : ((mc > 4) ? 4 : mc);
            if (tot > 0 && (tot % 3) == 1) {
                already_ok = s_is_legal_tenpai_swapped(a.tables, ws.hand34, mc, -1, -1) ? 1 : 0;
                if (already_ok == 0) {
                    cur_sh = s_opp_shanten(a.tables, ws.hand34, mc);
                    if (cur_sh <= 0) {
                        cur_sh = 1;
                    }
                }
            }
        }
        mc = __shfl_sync(0xFFFFFFFFU, mc, 0);
        cur_sh = __shfl_sync(0xFFFFFFFFU, cur_sh, 0);
        already_ok = __shfl_sync(0xFFFFFFFFU, already_ok, 0);
        if (already_ok != 0) {
            continue;
        }

        // Repair opponent z strictly via tile-conserving swaps:
        //   d_pass 0: wall bag (zone 3) only (leaves non-riichi sampled hands untouched).
        //   d_pass 1: joint pool of wall bag + all non-riichi opponents (breaks wall depletion
        //             or split-donor plateaus without ever breaking another riichi opponent!).
        int prev_out = -1;
        int prev_in = -1;
        int done_now = 0;
        for (int d_pass = 0; d_pass < 2 && done_now == 0; ++d_pass) {
            int donor_mask = (1 << 3);
            if (d_pass == 1) {
                for (int d = 0; d < 3; ++d) {
                    if (d != z && ((riichi_mask >> d) & 1) == 0) {
                        donor_mask |= (1 << d);
                    }
                }
            }
            for (int f = lane; f < 34; f += 32) {
                const int rf = s_red_slot_for_face(f);
                int sum_c = 0;
                bool any_unfb = false;
                for (int d = 0; d < 4; ++d) {
                    if (((donor_mask >> d) & 1) == 0) {
                        continue;
                    }
                    const std::uint8_t c_reg = ws.w4[d][f];
                    const std::uint8_t c_red = (rf >= 0) ? ws.w4[d][rf] : 0U;
                    sum_c += static_cast<int>(c_reg) + static_cast<int>(c_red);
                    if (a.forbid_4x37_opt == nullptr) {
                        if ((c_reg + c_red) > 0U) {
                            any_unfb = true;
                        }
                    } else {
                        if (c_reg > 0U && a.forbid_4x37_opt[z * 37 + f] == 0U) {
                            any_unfb = true;
                        }
                        if (rf >= 0 && c_red > 0U && a.forbid_4x37_opt[z * 37 + rf] == 0U) {
                            any_unfb = true;
                        }
                    }
                }
                ws.donor34[f] = static_cast<std::uint8_t>(sum_c);
                ws.forbid34[f] = (sum_c > 0 && !any_unfb) ? 1U : 0U;
            }
            __syncwarp();

            const int max_steps = (d_pass == 0) ? 16 : 24;
            const int stall_lim = (d_pass == 0) ? 3 : 10;
            int stall = 0;
            for (int step = 0; step < max_steps; ++step) {
                int best_sh = 99;
                int best_rank = 9999;
                int best_out = -1;
                int best_in = -1;
                int used_fb = 0;

                for (int allow_fb = 0; allow_fb < 2; ++allow_fb) {
                    if (allow_fb == 1) {
                        if (a.forbid_4x37_opt == nullptr) {
                            break;
                        }
                        // Only relax forbid when no strictly-improving non-forbidden swap exists
                        // on the joint pass (or if no non-forbidden swap exists at all).
                        if (best_out >= 0 && (d_pass == 0 || best_sh < cur_sh)) {
                            break;
                        }
                    }
                    int l_rank = 9999;
                    int l_sh = 99;
                    U64 l_key = ~0ULL;
                    int l_out = -1;
                    int l_in = -1;

                    for (int out_f = 0; out_f < 34; ++out_f) {
                        if (ws.hand34[out_f] == 0U) {
                            continue;
                        }
                        for (int pass_l = 0; pass_l < 2; ++pass_l) {
                            const int in_f = lane + pass_l * 32;
                            if (in_f >= 34 || in_f == out_f) {
                                continue;
                            }
                            if (ws.donor34[in_f] == 0U || ws.hand34[in_f] >= 4U) {
                                continue;
                            }
                            if (allow_fb == 0 && ws.forbid34[in_f] != 0U) {
                                continue;
                            }
                            int sh_c = s_opp_shanten_swapped(a.tables, ws.hand34, mc, out_f, in_f);
                            if (sh_c == 0 &&
                                !s_is_legal_tenpai_swapped(a.tables, ws.hand34, mc, out_f, in_f)) {
                                sh_c = 1;
                            }
                            int pen = 0;
                            if (sh_c >= cur_sh) {
                                if (out_f == prev_in && in_f == prev_out) {
                                    pen += 4;
                                }
                                if (ws.donor34[in_f] < 2U) {
                                    pen += 2;
                                }
                            }
                            const int r_c = sh_c * 8 + pen;
                            const U64 k_mix = search_sm64(
                                a.rng_seed ^ (static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL) ^
                                (static_cast<U64>(z) << 56U) ^ (static_cast<U64>(d_pass) << 52U) ^
                                (static_cast<U64>(step) << 40U) ^ (static_cast<U64>(out_f) << 8U) ^
                                static_cast<U64>(in_f)
                            );
                            if (r_c < l_rank || (r_c == l_rank && k_mix < l_key)) {
                                l_rank = r_c;
                                l_sh = sh_c;
                                l_key = k_mix;
                                l_out = out_f;
                                l_in = in_f;
                            }
                        }
                    }

                    // Warp-parallel exact min reduction over (l_rank, l_key)
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const int o_rank = __shfl_xor_sync(0xFFFFFFFFU, l_rank, off);
                        const int o_sh = __shfl_xor_sync(0xFFFFFFFFU, l_sh, off);
                        const U64 o_key = __shfl_xor_sync(0xFFFFFFFFU, l_key, off);
                        const int o_out = __shfl_xor_sync(0xFFFFFFFFU, l_out, off);
                        const int o_in = __shfl_xor_sync(0xFFFFFFFFU, l_in, off);
                        if (o_rank < l_rank || (o_rank == l_rank && o_key < l_key)) {
                            l_rank = o_rank;
                            l_sh = o_sh;
                            l_key = o_key;
                            l_out = o_out;
                            l_in = o_in;
                        }
                    }
                    if (l_out >= 0 && (best_out < 0 || l_rank < best_rank)) {
                        best_rank = l_rank;
                        best_sh = l_sh;
                        best_out = l_out;
                        best_in = l_in;
                        used_fb = allow_fb;
                    }
                }

                if (best_out < 0 || best_in < 0) {
                    break;
                }
                __syncwarp();
                if (lane == 0) {
                    const int rf_out = s_red_slot_for_face(best_out);
                    int out_t37 = best_out;
                    if (ws.w4[z][best_out] == 0U && rf_out >= 0 && ws.w4[z][rf_out] > 0U) {
                        out_t37 = rf_out;
                    }
                    const int rf_in = s_red_slot_for_face(best_in);
                    int pick_d = -1;
                    int in_t37 = best_in;
                    // Prefer wall bag (3) first, then non-riichi opponents in permuted order.
                    for (int pi = 0; pi < 4; ++pi) {
                        const int d =
                            (pi == 0) ? 3 : ((pi == 1) ? ord0 : ((pi == 2) ? ord1 : ord2));
                        if (((donor_mask >> d) & 1) == 0) {
                            continue;
                        }
                        const bool reg_a = (ws.w4[d][best_in] > 0U);
                        const bool red_a = (rf_in >= 0 && ws.w4[d][rf_in] > 0U);
                        if (!reg_a && !red_a) {
                            continue;
                        }
                        const bool reg_ok = reg_a &&
                            (used_fb != 0 || a.forbid_4x37_opt == nullptr ||
                             a.forbid_4x37_opt[z * 37 + best_in] == 0U);
                        const bool red_ok = red_a &&
                            (used_fb != 0 || a.forbid_4x37_opt == nullptr ||
                             a.forbid_4x37_opt[z * 37 + rf_in] == 0U);
                        if (reg_ok) {
                            pick_d = d;
                            in_t37 = best_in;
                            break;
                        }
                        if (red_ok) {
                            pick_d = d;
                            in_t37 = rf_in;
                            break;
                        }
                    }
                    if (pick_d >= 0) {
                        ws.w4[z][out_t37] = static_cast<std::uint8_t>(ws.w4[z][out_t37] - 1U);
                        ws.w4[pick_d][out_t37] =
                            static_cast<std::uint8_t>(ws.w4[pick_d][out_t37] + 1U);
                        ws.w4[pick_d][in_t37] =
                            static_cast<std::uint8_t>(ws.w4[pick_d][in_t37] - 1U);
                        ws.w4[z][in_t37] = static_cast<std::uint8_t>(ws.w4[z][in_t37] + 1U);

                        ws.hand34[best_out] = static_cast<std::uint8_t>(ws.hand34[best_out] - 1U);
                        ws.hand34[best_in] = static_cast<std::uint8_t>(ws.hand34[best_in] + 1U);
                        ws.donor34[best_in] = static_cast<std::uint8_t>(ws.donor34[best_in] - 1U);
                        ws.donor34[best_out] = static_cast<std::uint8_t>(ws.donor34[best_out] + 1U);

                        auto refresh_fb = [&](int ff) {
                            const int rff = s_red_slot_for_face(ff);
                            int sc = 0;
                            bool any_u = false;
                            for (int dd = 0; dd < 4; ++dd) {
                                if (((donor_mask >> dd) & 1) == 0) {
                                    continue;
                                }
                                const std::uint8_t cr = ws.w4[dd][ff];
                                const std::uint8_t cd = (rff >= 0) ? ws.w4[dd][rff] : 0U;
                                sc += static_cast<int>(cr) + static_cast<int>(cd);
                                if (a.forbid_4x37_opt == nullptr) {
                                    if ((cr + cd) > 0U) {
                                        any_u = true;
                                    }
                                } else {
                                    if (cr > 0U && a.forbid_4x37_opt[z * 37 + ff] == 0U) {
                                        any_u = true;
                                    }
                                    if (rff >= 0 && cd > 0U &&
                                        a.forbid_4x37_opt[z * 37 + rff] == 0U) {
                                        any_u = true;
                                    }
                                }
                            }
                            ws.forbid34[ff] = (sc > 0 && !any_u) ? 1U : 0U;
                        };
                        refresh_fb(best_out);
                        refresh_fb(best_in);
                    }
                }
                any_modified = true;
                prev_out = best_out;
                prev_in = best_in;
                if (best_sh < cur_sh) {
                    cur_sh = best_sh;
                    stall = 0;
                } else {
                    ++stall;
                }
                done_now = (best_sh == 0) ? 1 : 0;
                __syncwarp();
                if (done_now != 0 || stall >= stall_lim) {
                    break;
                }
            }
        }
    }

    if (any_modified) {
        for (int idx = lane; idx < 148; idx += 32) {
            g_w4[idx] = ws.w4[idx / 37][idx % 37];
        }
    }
    if (a.world_valid_out != nullptr) {
        // Final legality validation gate: verify EVERY declared-riichi opponent achieved legal
        // tenpai (shanten == 0 && >=1 non-exhausted wait); mark unrepairable worlds invalid (0).
        __syncwarp();
        if (lane == 0) {
            std::uint8_t all_ok = 1U;
            for (int z = 0; z < 3; ++z) {
                if (((riichi_mask >> z) & 1) == 0) {
                    continue;
                }
                int tot = 0;
                for (int f = 0; f < 34; ++f) {
                    const int rf = s_red_slot_for_face(f);
                    const std::uint8_t c =
                        static_cast<std::uint8_t>(ws.w4[z][f] + ((rf >= 0) ? ws.w4[z][rf] : 0U));
                    ws.hand34[f] = c;
                    tot += static_cast<int>(c);
                }
                const int mc = max(0, min(4, (13 - tot + 1) / 3));
                const int sh_f = (tot > 0 && (tot % 3) == 1)
                    ? s_opp_shanten_swapped(a.tables, ws.hand34, mc, -1, -1)
                    : 1;
                if (tot <= 0 || (tot % 3) != 1 || sh_f != 0 ||
                    !s_is_legal_tenpai_swapped(a.tables, ws.hand34, mc, -1, -1)) {
                    all_ok = 0U;
                    break;
                }
            }
            a.world_valid_out[kw] = all_ok;
        }
    }
}

// Kernel 2: Exact [39, 144] world-injection kernel (1 warp/world, 4 warps/CTA, STACK: 0).
// Matches mahcu/cuda/packet_v72.cu cols 128..143 including live-wall vs dead-wall split,
// sampled ura-dora indicators, opponent river furiten, fast_can_win_mask, and opp_shanten!
struct InjectWorldsArgs {
    mahcu::Tables tables{};
    const Bf16* tok_pub_96 = nullptr;  // [39, 128]
    const std::uint8_t* worlds_4x37 = nullptr;  // [K, 4, 37]
    Bf16* tok_priv_104_out = nullptr;  // [K, 39, 144]
    int num_worlds = 0;
    U64 rng_seed = 0ULL;
    bool privq_factorization_a = false;
};

__device__ __forceinline__ U64 s_kokushi_wait_mask(U32 hm, U32 hp, U32 hs, U32 hz) noexcept {
    // Check that non-terminal simples (ranks 1..7 in each suit) are all zero.
    constexpr U32 kSimplesMask = 0x00FFFFF8U;
    if (((hm | hp | hs) & kSimplesMask) != 0U) {
        return 0ULL;
    }
    int tot = 0;
    int pres = 0;
    int pairs = 0;
    U64 missing_mask = 0ULL;
    auto acc_t = [&](U32 c, int face) {
        tot += static_cast<int>(c);
        if (c > 0U) {
            ++pres;
            if (c == 2U) {
                ++pairs;
            }
        } else {
            missing_mask |= (1ULL << static_cast<U32>(face));
        }
    };
    acc_t(hm & 7U, 0);
    acc_t((hm >> 24U) & 7U, 8);
    acc_t(hp & 7U, 9);
    acc_t((hp >> 24U) & 7U, 17);
    acc_t(hs & 7U, 18);
    acc_t((hs >> 24U) & 7U, 26);
    for (int h = 0; h < 7; ++h) {
        acc_t((hz >> static_cast<U32>(h * 3)) & 7U, 27 + h);
    }
    if (tot != 13) {
        return 0ULL;
    }
    constexpr U64 kYaochuMask = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) |
        (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
    if (pres == 13) {
        return kYaochuMask;
    }
    if (pres == 12 && pairs == 1) {
        return missing_mask;
    }
    return 0ULL;
}

struct alignas(16) WorldWarpSmem {
    std::uint8_t opp_hand[3][34];
    std::uint8_t wall_bag[34];
    std::uint8_t wall_rem37[37];
    std::uint8_t ura_mult[34];
    std::uint8_t hero_hand[34];
    std::uint8_t opp_red_mask[3];
    std::uint8_t opp_mc[3];
    std::uint8_t opp_riichi[3];
    std::uint8_t opp_concealed[3];
    std::uint8_t opp_furiten[3];
    std::int8_t opp_sh[3];
    std::uint8_t opp_dora[3];
    std::uint8_t opp_red[3];
    std::uint8_t opp_ura[3];
    std::uint8_t opp_deal_in_nf[3];
    std::uint16_t opp_wait_live[3];
    U64 cw[3];
    int wall_rem;
    int wall_red5;
    int hero_deal_in;
    int hero_nf_deal_in;
    int total_opp_tenpai;
};

__global__ void __launch_bounds__(128, 4) v72_search_inject_worlds_kernel(InjectWorldsArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kw = static_cast<int>(blockIdx.x) * 4 + warp;
    if (kw >= a.num_worlds) {
        return;
    }

    __shared__ WorldWarpSmem s_all[4];
    WorldWarpSmem& ws = s_all[warp];

    const auto* pub_u4 = reinterpret_cast<const uint4*>(a.tok_pub_96);
    Bf16* dst128_bf = a.tok_priv_104_out + static_cast<Sz>(kw) * 39U * kTokPrivW;
    auto* dst_u4 = reinterpret_cast<uint4*>(dst128_bf);
    auto* dst128 = reinterpret_cast<std::uint16_t*>(dst128_bf);
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);

    // 1. Broadcast public [39, 128] into [39, 144] cols 0..127 & zero cols 128..143 (all 32 lanes)
    constexpr int kPubU4 = kTokPubW / 8;  // 16
    constexpr int kPrivU4 = kTokPrivW / 8;  // 18
    for (int idx = lane; idx < 39 * kPrivU4; idx += 32) {
        const int row = idx / kPrivU4;
        const int c4 = idx % kPrivU4;
        dst_u4[idx] = (c4 < kPubU4) ? pub_u4[row * kPubU4 + c4] : z4;
    }

    // 2. Unpack sampled world [4, 37] -> folded 34-face opponent hands + unseen wall bag + red masks
    const std::uint8_t* w4 = a.worlds_4x37 + static_cast<Sz>(kw) * 148U;
    for (int f = lane; f < 37; f += 32) {
        ws.wall_rem37[f] = w4[3 * 37 + f];
    }
    for (int f = lane; f < 34; f += 32) {
        const int red_f = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
        for (int z = 0; z < 3; ++z) {
            std::uint8_t c = w4[z * 37 + f];
            if (red_f >= 0) {
                c = static_cast<std::uint8_t>(c + w4[z * 37 + red_f]);
            }
            ws.opp_hand[z][f] = c;
        }
        std::uint8_t wc = w4[3 * 37 + f];
        if (red_f >= 0) {
            wc = static_cast<std::uint8_t>(wc + w4[3 * 37 + red_f]);
        }
        ws.wall_bag[f] = wc;
        ws.ura_mult[f] = 0U;
        ws.hero_hand[f] = static_cast<std::uint8_t>(
            fmaxf(0.0F, __bfloat162float(a.tok_pub_96[f * kTokPubW + 0]) + 0.5F)
        );
    }
    if (lane < 3) {
        ws.opp_red_mask[lane] = static_cast<std::uint8_t>(
            ((w4[lane * 37 + 34] > 0U) ? 1U : 0U) | ((w4[lane * 37 + 35] > 0U) ? 2U : 0U) |
            ((w4[lane * 37 + 36] > 0U) ? 4U : 0U)
        );
        ws.opp_riichi[lane] =
            (__bfloat162float(a.tok_pub_96[(35 + lane) * kTokPubW + 94]) > 0.5F) ? 1U : 0U;
        ws.opp_concealed[lane] =
            (__bfloat162float(a.tok_pub_96[(35 + lane) * kTokPubW + 95]) > 0.5F) ? 1U : 0U;
    }
    __syncwarp();

    // 2b. Split unseen zone-3 bag into live wall vs unseen dead wall without replacement,
    //     subtracting sampled dead-wall tiles from wall_bag/wall_red5 and sampling n_dora ura-dora!
    if (lane == 3) {
        int wrem_tot = 0;
        for (int f = 0; f < 37; ++f) {
            wrem_tot += static_cast<int>(ws.wall_rem37[f]);
        }
        const int pub_live = static_cast<int>(
            fmaxf(0.0F, __bfloat162float(a.tok_pub_96[38 * kTokPubW + 89]) * 70.0F + 0.5F)
        );
        const int live_wall = (pub_live > wrem_tot) ? wrem_tot : ((pub_live > 70) ? 70 : pub_live);
        const int dead_rem = (wrem_tot > live_wall) ? (wrem_tot - live_wall) : 0;
        int n_dora = 0;
        for (int f = 0; f < 34; ++f) {
            n_dora += static_cast<int>(
                fmaxf(0.0F, __bfloat162float(a.tok_pub_96[f * kTokPubW + 8]) * 4.0F + 0.5F)
            );
        }
        if (n_dora < 1) {
            n_dora = 1;
        }
        if (n_dora > 5) {
            n_dora = 5;
        }
        int wred = static_cast<int>(ws.wall_rem37[34] > 0U) +
            static_cast<int>(ws.wall_rem37[35] > 0U) + static_cast<int>(ws.wall_rem37[36] > 0U);
        if (!a.privq_factorization_a) {
            int pool_rem = wrem_tot;
            U64 st = search_sm64(a.rng_seed ^ (static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL));
            for (int k = 0; k < dead_rem && pool_rem > 0; ++k) {
                st = search_sm64(st);
                int pick = static_cast<int>(st % static_cast<U64>(pool_rem));
                int chosen_t37 = 0;
                for (int t = 0; t < 37; ++t) {
                    const int cnt = static_cast<int>(ws.wall_rem37[t]);
                    if (pick < cnt) {
                        chosen_t37 = t;
                        break;
                    }
                    pick -= cnt;
                }
                if (ws.wall_rem37[chosen_t37] > 0U) {
                    ws.wall_rem37[chosen_t37] =
                        static_cast<std::uint8_t>(ws.wall_rem37[chosen_t37] - 1U);
                    --pool_rem;
                    const int face = (chosen_t37 == 34)
                        ? 4
                        : ((chosen_t37 == 35) ? 13 : ((chosen_t37 == 36) ? 22 : chosen_t37));
                    if (ws.wall_bag[face] > 0U) {
                        ws.wall_bag[face] = static_cast<std::uint8_t>(ws.wall_bag[face] - 1U);
                    }
                    if (chosen_t37 >= 34 && wred > 0) {
                        --wred;
                    }
                    if (k < n_dora) {
                        const int dora_f = s_dora_next_face(face);
                        ws.ura_mult[dora_f] = static_cast<std::uint8_t>(ws.ura_mult[dora_f] + 1U);
                    }
                }
            }
        }
        ws.wall_rem = live_wall;
        ws.wall_red5 = wred;
    }
    __syncwarp();

    // 3. Exact SWAR fast_can_win_mask + opp stats for all 3 opponents in parallel (lanes 0..2!)
    if (lane < 3) {
        const int z = lane;
        U32 hm = 0U;
        U32 hp = 0U;
        U32 hs = 0U;
        U32 hz = 0U;
        U32 sm = 0U;
        U32 sp = 0U;
        U32 ss = 0U;
        int tot = 0;
        for (int r = 0; r < 9; ++r) {
            const U32 cm = ws.opp_hand[z][r];
            const U32 cp = ws.opp_hand[z][9 + r];
            const U32 cs = ws.opp_hand[z][18 + r];
            hm |= cm << static_cast<U32>(r * 3);
            hp |= cp << static_cast<U32>(r * 3);
            hs |= cs << static_cast<U32>(r * 3);
            sm += cm;
            sp += cp;
            ss += cs;
        }
        for (int r = 0; r < 7; ++r) {
            const U32 cz = ws.opp_hand[z][27 + r];
            hz |= cz << static_cast<U32>(r * 3);
            tot += static_cast<int>(cz);
        }
        tot += static_cast<int>(sm + sp + ss);
        int mc = (13 - tot + 1) / 3;
        ws.opp_mc[z] = static_cast<std::uint8_t>((mc < 0) ? 0 : ((mc > 4) ? 4 : mc));
        U64 cw = (a.tables.hand_bits != nullptr && a.tables.suit_flags != nullptr)
            ? mahcu::swar::fast_can_win_mask(
                  a.tables,
                  hm | (sm << 27U),
                  hp | (sp << 27U),
                  hs | (ss << 27U),
                  hz
              )
            : 0ULL;
        if (ws.opp_mc[z] == 0U) {
            cw |= s_kokushi_wait_mask(hm, hp, hs, hz);
        }
        ws.cw[z] = cw;
        const int opp_sh = (a.tables.shanten != nullptr)
            ? s_opp_shanten(a.tables, ws.opp_hand[z], static_cast<int>(ws.opp_mc[z]))
            : 3;
        int wait_live = 0;
        int opp_dora = 0;
        int ura_cnt = 0;
        bool opp_furiten = false;
        for (int f = 0; f < 34; ++f) {
            const int dm = static_cast<int>(
                fmaxf(0.0F, __bfloat162float(a.tok_pub_96[f * kTokPubW + 7]) * 4.0F + 0.5F)
            );
            // Mirror packet_v72.cu:1799-1828: include opponent open-meld & closed-kan tiles
            // (public col 47 + z = meld_cnt_seat[op][f] * 0.25) in opp_dora and ura_cnt.
            const int meld_f = static_cast<int>(
                fmaxf(0.0F, __bfloat162float(a.tok_pub_96[f * kTokPubW + 47 + z]) * 4.0F + 0.5F)
            );
            const int tot_f = static_cast<int>(ws.opp_hand[z][f]) + meld_f;
            opp_dora += tot_f * dm;
            if (!a.privq_factorization_a) {
                ura_cnt += tot_f * static_cast<int>(ws.ura_mult[f]);
            }
            if (((cw >> static_cast<U32>(f)) & 1ULL) != 0ULL) {
                wait_live += static_cast<int>(ws.wall_bag[f]);
                // Mirror packet_v72.cu furiten = river (col 64+z) | permanent Riichi pass-furiten
                // via genbutsu (col 28+6*z) | same-cycle pass-furiten (col 96+z).
                const bool river_f = __bfloat162float(a.tok_pub_96[f * kTokPubW + 64 + z]) > 0.1F;
                const bool genb_f =
                    __bfloat162float(a.tok_pub_96[f * kTokPubW + 28 + z * 6]) > 0.5F;
                const bool pass_f = __bfloat162float(a.tok_pub_96[f * kTokPubW + 96 + z]) > 0.5F;
                if (river_f || genb_f || pass_f) {
                    opp_furiten = true;
                }
            }
        }
        int red_cnt = __popc(static_cast<U32>(ws.opp_red_mask[z]) & 7U);
        const Bf16* opp_row = a.tok_pub_96 + (35 + z) * kTokPubW;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (__bfloat162float(opp_row[68 + m * 6]) > 0.5F) {
                ++red_cnt;
            }
        }
        int deal_in_nf = 0;
        if (!opp_furiten && cw != 0ULL) {
            for (int f = 0; f < 34; ++f) {
                if (((cw >> static_cast<U32>(f)) & 1ULL) != 0ULL) {
                    deal_in_nf += static_cast<int>(ws.hero_hand[f]);
                }
            }
        }
        ws.opp_furiten[z] = opp_furiten ? 1U : 0U;
        ws.opp_sh[z] = static_cast<std::int8_t>(opp_sh);
        ws.opp_dora[z] = static_cast<std::uint8_t>(opp_dora);
        ws.opp_red[z] = static_cast<std::uint8_t>(red_cnt);
        ws.opp_ura[z] = static_cast<std::uint8_t>(ura_cnt);
        ws.opp_wait_live[z] = static_cast<std::uint16_t>(wait_live);
        ws.opp_deal_in_nf[z] = static_cast<std::uint8_t>(deal_in_nf);
    }
    __syncwarp();

    if (lane == 0) {
        int hdi = 0;
        int hdi_nf = 0;
        const U64 any_cw = ws.cw[0] | ws.cw[1] | ws.cw[2];
        const U64 any_nf = ((ws.opp_furiten[0] == 0U) ? ws.cw[0] : 0ULL) |
            ((ws.opp_furiten[1] == 0U) ? ws.cw[1] : 0ULL) |
            ((ws.opp_furiten[2] == 0U) ? ws.cw[2] : 0ULL);
        for (int f = 0; f < 34; ++f) {
            const U64 fb = 1ULL << static_cast<U32>(f);
            if ((any_cw & fb) != 0ULL) {
                hdi += static_cast<int>(ws.hero_hand[f]);
            }
            if ((any_nf & fb) != 0ULL) {
                hdi_nf += static_cast<int>(ws.hero_hand[f]);
            }
        }
        ws.hero_deal_in = hdi;
        ws.hero_nf_deal_in = hdi_nf;
        ws.total_opp_tenpai =
            (ws.cw[0] != 0ULL ? 1 : 0) + (ws.cw[1] != 0ULL ? 1 : 0) + (ws.cw[2] != 0ULL ? 1 : 0);
    }
    __syncwarp();

    // 4. Write tile rows 0..33 cols 128..143 via TWO 16-byte uint4 stores (matches packet_v72.cu)
    const int dr0 = static_cast<int>(ws.opp_dora[0]) + static_cast<int>(ws.opp_red[0]);
    const int dr1 = static_cast<int>(ws.opp_dora[1]) + static_cast<int>(ws.opp_red[1]);
    const int dr2 = static_cast<int>(ws.opp_dora[2]) + static_cast<int>(ws.opp_red[2]);
    for (int f = lane; f < 34; f += 32) {
        const U64 fb = 1ULL << static_cast<U32>(f);
        const std::uint16_t h0 = f2bf_u16(static_cast<float>(ws.opp_hand[0][f]) * 0.25F);
        const std::uint16_t h1 = f2bf_u16(static_cast<float>(ws.opp_hand[1][f]) * 0.25F);
        const std::uint16_t h2 = f2bf_u16(static_cast<float>(ws.opp_hand[2][f]) * 0.25F);
        const std::uint16_t wb = f2bf_u16(static_cast<float>(ws.wall_bag[f]) * 0.25F);
        const bool bw0 = (ws.cw[0] & fb) != 0ULL;
        const bool bw1 = (ws.cw[1] & fb) != 0ULL;
        const bool bw2 = (ws.cw[2] & fb) != 0ULL;
        const std::uint16_t w0 = f2bf_u16(bw0 ? 1.0F : 0.0F);
        const std::uint16_t w1 = f2bf_u16(bw1 ? 1.0F : 0.0F);
        const std::uint16_t w2 = f2bf_u16(bw2 ? 1.0F : 0.0F);
        const std::uint16_t ur = a.privq_factorization_a
            ? static_cast<std::uint16_t>(0U)
            : f2bf_u16(static_cast<float>(ws.ura_mult[f]) * 0.25F);

        const bool nf0 = bw0 && (ws.opp_furiten[0] == 0U);
        const bool nf1 = bw1 && (ws.opp_furiten[1] == 0U);
        const bool nf2 = bw2 && (ws.opp_furiten[2] == 0U);
        int max_dw = 0;
        if (nf0 && dr0 > max_dw) {
            max_dw = dr0;
        }
        if (nf1 && dr1 > max_dw) {
            max_dw = dr1;
        }
        if (nf2 && dr2 > max_dw) {
            max_dw = dr2;
        }
        const bool any_rii_w = (bw0 && ws.opp_riichi[0] != 0U) || (bw1 && ws.opp_riichi[1] != 0U) ||
            (bw2 && ws.opp_riichi[2] != 0U);
        const bool any_dama_w = (bw0 && ws.opp_riichi[0] == 0U && ws.opp_concealed[0] != 0U) ||
            (bw1 && ws.opp_riichi[1] == 0U && ws.opp_concealed[1] != 0U) ||
            (bw2 && ws.opp_riichi[2] == 0U && ws.opp_concealed[2] != 0U);

        auto* r4 = reinterpret_cast<uint4*>(dst128 + f * kTokPrivW + kTokPubW);
        r4[0] =
            make_uint4(pack2_u16(h0, h1), pack2_u16(h2, wb), pack2_u16(w0, w1), pack2_u16(w2, ur));
        r4[1] = make_uint4(
            pack2_u16(f2bf_u16(nf0 ? 1.0F : 0.0F), f2bf_u16(nf1 ? 1.0F : 0.0F)),
            pack2_u16(f2bf_u16(nf2 ? 1.0F : 0.0F), f2bf_u16((nf0 || nf1 || nf2) ? 1.0F : 0.0F)),
            pack2_u16(
                f2bf_u16(clamp01(static_cast<float>(max_dw) * 0.125F)),
                f2bf_u16(any_rii_w ? 1.0F : 0.0F)
            ),
            pack2_u16(f2bf_u16(any_dama_w ? 1.0F : 0.0F), 0U)
        );
    }

    // 5. Opponent seat rows 35..37 cols 128..143 (lanes 0..2)
    if (lane < 3) {
        const int z = lane;
        std::uint16_t* r = dst128 + (35 + z) * kTokPrivW;
        const int opp_sh = static_cast<int>(ws.opp_sh[z]);
        const int wait_live = static_cast<int>(ws.opp_wait_live[z]);
        const bool tenpai = ws.cw[z] != 0ULL;
        const bool fur = ws.opp_furiten[z] != 0U;
        const int red_cnt = static_cast<int>(ws.opp_red[z]);
        const int opp_dora = static_cast<int>(ws.opp_dora[z]);
        const int ura_cnt = static_cast<int>(ws.opp_ura[z]);
        r[kTokPubW + 0] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(opp_sh), 7.0F)));
        r[kTokPubW + 1] = f2bf_u16(clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F)));
        r[kTokPubW + 2] = f2bf_u16(tenpai ? 1.0F : 0.0F);
        r[kTokPubW + 3] = f2bf_u16(fur ? 1.0F : 0.0F);
        r[kTokPubW + 4] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(red_cnt), 3.0F)));
        r[kTokPubW + 5] = f2bf_u16(clamp01(static_cast<float>(opp_dora) * 0.125F));
        r[kTokPubW + 6] = a.privq_factorization_a
            ? static_cast<std::uint16_t>(0U)
            : f2bf_u16(clamp01(static_cast<float>(ura_cnt) * 0.125F));
        r[kTokPubW + 7] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
        r[kTokPubW + 8] =
            f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(ws.opp_deal_in_nf[z]), 14.0F)));
        r[kTokPubW + 9] = f2bf_u16(opp_sh == 1 ? 1.0F : 0.0F);
        r[kTokPubW + 10] =
            f2bf_u16((tenpai && ws.opp_riichi[z] == 0U && ws.opp_concealed[z] != 0U) ? 1.0F : 0.0F);
        r[kTokPubW + 11] = f2bf_u16(clamp01(static_cast<float>(opp_dora + red_cnt) * 0.125F));
        r[kTokPubW + 12] =
            !fur ? f2bf_u16(clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F))) : 0U;
    }

    // 6. Hero seat row 34 & Match row 38 cols 128..143 (lane 3)
    if (lane == 3) {
        std::uint16_t* r34 = dst128 + 34 * kTokPrivW;
        std::uint16_t* r38 = dst128 + 38 * kTokPrivW;
        int n_ii = 0;
        int n_dama = 0;
        bool any_ft = false;
        int sum_dr = 0;
        int max_dr = 0;
        int min_sh = 14;
        int sum_wl = 0;
        int sum_r5 = 0;
#pragma unroll
        for (int z = 0; z < 3; ++z) {
            const int sh = static_cast<int>(ws.opp_sh[z]);
            const bool tp = ws.cw[z] != 0ULL;
            const int dr = static_cast<int>(ws.opp_dora[z]) + static_cast<int>(ws.opp_red[z]);
            if (sh == 1) {
                ++n_ii;
            }
            if (tp && ws.opp_riichi[z] == 0U && ws.opp_concealed[z] != 0U) {
                ++n_dama;
            }
            if (tp && ws.opp_furiten[z] != 0U) {
                any_ft = true;
            }
            sum_dr += dr;
            if (dr > max_dr) {
                max_dr = dr;
            }
            if (sh < min_sh) {
                min_sh = sh;
            }
            sum_wl += static_cast<int>(ws.opp_wait_live[z]);
            sum_r5 += static_cast<int>(ws.opp_red[z]);
        }
        r34[kTokPubW + 0] =
            f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
        r34[kTokPubW + 4] = f2bf_u16(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
        r34[kTokPubW + 8] = f2bf_u16(ws.hero_nf_deal_in > 0 ? 1.0F : 0.0F);
        r34[kTokPubW + 9] = f2bf_u16(__fdiv_rn(static_cast<float>(n_ii), 3.0F));
        r34[kTokPubW + 10] = f2bf_u16(clamp01(static_cast<float>(sum_dr) * 0.125F));
        r34[kTokPubW + 11] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(max_dr), 6.0F)));
        r34[kTokPubW + 12] = f2bf_u16(__fdiv_rn(static_cast<float>(n_dama), 3.0F));
        r34[kTokPubW + 13] = f2bf_u16(any_ft ? 1.0F : 0.0F);

        r38[kTokPubW + 0] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(ws.wall_red5), 3.0F)));
        r38[kTokPubW + 1] = f2bf_u16(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
        r38[kTokPubW + 2] = f2bf_u16(__fdiv_rn(static_cast<float>(ws.wall_rem), 70.0F));
        r38[kTokPubW + 8] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(min_sh), 7.0F)));
        r38[kTokPubW + 9] = f2bf_u16(clamp01(static_cast<float>(sum_wl) * (1.0F / 32.0F)));
        r38[kTokPubW + 10] = f2bf_u16(clamp01(__fdiv_rn(static_cast<float>(sum_r5), 3.0F)));
        r38[kTokPubW + 11] = f2bf_u16(__fdiv_rn(static_cast<float>(n_dama), 3.0F));
        r38[kTokPubW + 12] = f2bf_u16(__fdiv_rn(static_cast<float>(n_ii), 3.0F));
        r38[kTokPubW + 13] = f2bf_u16(any_ft ? 1.0F : 0.0F);
    }
}

// Kernel 3: Tile single-state descriptors [A, 16] and event buffer [T_ev] across K worlds.
struct TileDescEventsArgs {
    const std::int8_t* desc_1 = nullptr;  // [A, 16]
    std::int8_t* desc_k = nullptr;  // [K*A, 16]
    U32* offs_k = nullptr;  // [K]
    std::uint8_t* lc_k = nullptr;  // [K]
    const U32* events_1 = nullptr;  // optional [T_ev]
    U32* events_k = nullptr;  // [K, 72]
    std::int32_t* evlens_k = nullptr;  // [K]
    int num_worlds = 0;
    int num_actions = 0;
    int event_len = 0;
};

__global__ void __launch_bounds__(256, 4) v72_search_tile_desc_events_kernel(TileDescEventsArgs a) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tot_d = a.num_worlds * a.num_actions;
    if (idx < tot_d) {
        const int act = idx % a.num_actions;
        const auto* src_u4 = reinterpret_cast<const uint4*>(a.desc_1);
        auto* dst_u4 = reinterpret_cast<uint4*>(a.desc_k);
        dst_u4[idx] = src_u4[act];
    }
    if (idx < a.num_worlds) {
        a.offs_k[idx] = static_cast<U32>(idx * a.num_actions);
        a.lc_k[idx] = static_cast<std::uint8_t>(a.num_actions);
        a.evlens_k[idx] = a.event_len;
    }
    if (a.events_1 != nullptr && a.event_len > 0) {
        const int tot_e = a.num_worlds * a.event_len;
        for (int eidx = idx; eidx < tot_e; eidx += static_cast<int>(gridDim.x) * 256) {
            const int kw = eidx / a.event_len;
            const int t = eidx - kw * a.event_len;
            a.events_k[kw * 72 + t] = a.events_1[t];
        }
    }
}

// Kernel 4: Exact Machine-Verified Variational God-Equation Reduction (GodEquation.lean G0-G5).
// Single CTA (128 threads): computes world-averaged Q_bar[a], V_god, V_clairvoyant, and sigma*[a].
// Packed output buffer layout (383 floats):
//   [0..124]:   sigma_star[a]
//   [125..249]: q_bar[a]
//   [250..374]: actor_logits[a]
//   [375]: best_idx (float)
//   [376]: best_mahcu_action (float)
//   [377]: v_god
//   [378]: v_clairvoyant
struct GodEqArgs {
    const float* q_kxa = nullptr;  // [K, A] (nullable for Rung-0!)
    const float* actor_logits = nullptr;  // [A]
    const float* eq_logits_opt = nullptr;  // optional [A]
    const std::int8_t* desc_1 = nullptr;  // [A, 16] (nullable in synthetic tests)
    const std::uint8_t* world_valid_opt = nullptr;  // optional [K] 1=valid world
    float* packed_out = nullptr;  // [383]
    int num_worlds = 0;
    int num_actions = 0;
    float tau = 0.25F;
    float beta = 0.0F;
};

__global__ void __launch_bounds__(128, 2) v72_search_god_equation_reduce_kernel(GodEqArgs a) {
    __shared__ float s_logpi[kMaxAct];
    __shared__ float s_logeq[kMaxAct];
    __shared__ float s_score[kMaxAct];
    __shared__ float s_v_clair_sum[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int A = (a.num_actions > kMaxAct) ? kMaxAct : a.num_actions;
    const float tb = fmaxf(a.tau + a.beta, 1.0e-6F);
    const float w_pi = a.tau / tb;
    const float w_eq = a.beta / tb;
    const float inv_tb = 1.0F / tb;

    // 1. Copy & normalize log pi(a) and optional log sigma_eq(a)
    if (tid < A) {
        const float lg = (a.actor_logits != nullptr) ? a.actor_logits[tid] : 0.0F;
        s_logpi[tid] = lg;
        a.packed_out[250 + tid] = lg;
        s_logeq[tid] = (a.eq_logits_opt != nullptr) ? a.eq_logits_opt[tid] : lg;
    }
    __syncthreads();

    if (tid == 0) {
        float mp = s_logpi[0];
        float me = s_logeq[0];
        for (int i = 1; i < A; ++i) {
            mp = fmaxf(mp, s_logpi[i]);
            me = fmaxf(me, s_logeq[i]);
        }
        float sp = 0.0F;
        float se = 0.0F;
        for (int i = 0; i < A; ++i) {
            sp += expf(s_logpi[i] - mp);
            se += expf(s_logeq[i] - me);
        }
        const float lzp = mp + logf(fmaxf(sp, 1.0e-30F));
        const float lze = me + logf(fmaxf(se, 1.0e-30F));
        for (int i = 0; i < A; ++i) {
            s_logpi[i] -= lzp;
            s_logeq[i] -= lze;
        }
    }
    __syncthreads();

    // 2. Average Q_priv(w_k, a) across all valid K worlds BEFORE taking softmax (Theorem G4!).
    //    If all K worlds failed hard Riichi legality validation (valid_cnt == 0), fall back
    //    gracefully to exact Rung-0 Actor prior instead of averaging 100% invalid worlds or NaN.
    int valid_cnt = a.num_worlds;
    if (a.world_valid_opt != nullptr && a.num_worlds > 0) {
        valid_cnt = 0;
        for (int k = 0; k < a.num_worlds; ++k) {
            if (a.world_valid_opt[k] != 0U) {
                ++valid_cnt;
            }
        }
    }
    const bool all_invalid = (a.world_valid_opt != nullptr && a.num_worlds > 0 && valid_cnt == 0);
    const bool filter_valid = (a.world_valid_opt != nullptr && valid_cnt > 0);
    const int eff_k = all_invalid ? 0 : (filter_valid ? valid_cnt : a.num_worlds);
    if (tid < A) {
        float acc = 0.0F;
        if (a.q_kxa != nullptr && eff_k > 0) {
            for (int k = 0; k < a.num_worlds; ++k) {
                if (!filter_valid || a.world_valid_opt[k] != 0U) {
                    acc += a.q_kxa[k * A + tid];
                }
            }
            acc /= static_cast<float>(eff_k);
        }
        a.packed_out[125 + tid] = acc;
        s_score[tid] =
            all_invalid ? s_logpi[tid] : (w_pi * s_logpi[tid] + w_eq * s_logeq[tid] + acc * inv_tb);
    }

    // 3. Parallel compute clairvoyant E_w[V_{tau,beta}^*(Q_w)] for exact Jensen gap telemetry
    float vc_local = 0.0F;
    if (a.q_kxa != nullptr && eff_k > 0) {
        for (int k = tid; k < a.num_worlds; k += 128) {
            if (filter_valid && a.world_valid_opt[k] == 0U) {
                continue;
            }
            const float* qk = a.q_kxa + k * A;
            float mx = w_pi * s_logpi[0] + w_eq * s_logeq[0] + qk[0] * inv_tb;
            for (int i = 1; i < A; ++i) {
                mx = fmaxf(mx, w_pi * s_logpi[i] + w_eq * s_logeq[i] + qk[i] * inv_tb);
            }
            float sm = 0.0F;
            for (int i = 0; i < A; ++i) {
                sm += expf((w_pi * s_logpi[i] + w_eq * s_logeq[i] + qk[i] * inv_tb) - mx);
            }
            vc_local += tb * (mx + logf(fmaxf(sm, 1.0e-30F)));
        }
    }
    s_v_clair_sum[tid] = vc_local;
    __syncthreads();

    // 4. Finalize exact sigma*, V_god, V_clairvoyant, argmax
    if (tid == 0) {
        float mx = s_score[0];
        int best_i = 0;
        for (int i = 1; i < A; ++i) {
            if (s_score[i] > mx) {
                mx = s_score[i];
                best_i = i;
            }
        }
        float sm = 0.0F;
        for (int i = 0; i < A; ++i) {
            sm += expf(s_score[i] - mx);
        }
        const float inv_sm = 1.0F / fmaxf(sm, 1.0e-30F);
        for (int i = 0; i < A; ++i) {
            a.packed_out[i] = expf(s_score[i] - mx) * inv_sm;
        }
        const float v_god = tb * (mx + logf(fmaxf(sm, 1.0e-30F)));
        float vc_tot = 0.0F;
        if (a.q_kxa != nullptr && eff_k > 0) {
            for (int i = 0; i < 128; ++i) {
                vc_tot += s_v_clair_sum[i];
            }
            vc_tot /= static_cast<float>(eff_k);
        } else {
            vc_tot = v_god;
        }
        const int best_mahcu =
            (a.desc_1 != nullptr) ? static_cast<int>(a.desc_1[best_i * 16]) : best_i;
        a.packed_out[375] = static_cast<float>(best_i);
        a.packed_out[376] = static_cast<float>(best_mahcu);
        a.packed_out[377] = v_god;
        a.packed_out[378] = vc_tot;
        a.packed_out[379] = static_cast<float>(
            (a.world_valid_opt != nullptr && a.num_worlds > valid_cnt) ? (a.num_worlds - valid_cnt)
                                                                       : 0
        );
    }
}

__global__ void __launch_bounds__(32, 1) v72_search_set_meta1_kernel(
    U32* off1,
    std::uint8_t* lc1,
    std::int32_t* evlen1,
    int lc,
    int evlen
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *off1 = 0U;
        *lc1 = static_cast<std::uint8_t>(lc);
        *evlen1 = evlen;
    }
}

}  // namespace

void V72SearchEngine::init(
    const V72ModelConfig& actor_cfg,
    const V72ModelConfig& privq_cfg,
    const BNetV72Config& bnet_cfg,
    const mahcu::TableSet& host_tables,
    int max_worlds
) {
    free_all();
    max_worlds_ = std::max(1, max_worlds);
    actor_cfg_ = actor_cfg;
    privq_cfg_ = privq_cfg;
    bnet_cfg_ = bnet_cfg;

    ws_actor_.allocate(actor_cfg_, 1, kMaxAct, true);
    ws_privq_.allocate(privq_cfg_, max_worlds_, max_worlds_ * kMaxAct, true);
    ws_bnet_.allocate(bnet_cfg_, max_worlds_);

    // Upload MahCu lookup tables for exact SWAR fast_can_win_mask & opp_shanten
    if (!host_tables.hand.empty()) {
        ck(cudaMalloc(&d_hand_bits_, host_tables.hand.size() * sizeof(U32)), "search hand tbl");
        ck(cudaMemcpy(
               d_hand_bits_,
               host_tables.hand.data(),
               host_tables.hand.size() * sizeof(U32),
               cudaMemcpyHostToDevice
           ),
           "search hand h2d");
    }
    if (!host_tables.shanten.empty()) {
        ck(cudaMalloc(&d_shanten_words_, host_tables.shanten.size() * sizeof(U32)),
           "search sh tbl");
        ck(cudaMemcpy(
               d_shanten_words_,
               host_tables.shanten.data(),
               host_tables.shanten.size() * sizeof(U32),
               cudaMemcpyHostToDevice
           ),
           "search sh h2d");
    }
    if (!host_tables.suit_flags.empty()) {
        ck(cudaMalloc(&d_suit_flags_, host_tables.suit_flags.size()), "search sf tbl");
        ck(cudaMemcpy(
               d_suit_flags_,
               host_tables.suit_flags.data(),
               host_tables.suit_flags.size(),
               cudaMemcpyHostToDevice
           ),
           "search sf h2d");
    }
    d_tables_ = {};
    d_tables_.hand_bits = d_hand_bits_;
    d_tables_.shanten = d_shanten_words_;
    d_tables_.suit_flags = d_suit_flags_;

    const Sz K = static_cast<Sz>(max_worlds_);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "search mal");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "search memset");
    };
    mal(d_off1_, 1U);
    mal(d_lc1_, 1U);
    mal(d_evlen1_, 1U);
    mal(d_worlds_4x37_, K * 148U);
    mal(d_world_valid_, K);
    mal(d_tok_priv_k_, K * 39U * kTokPrivW);
    mal(d_desc_k_, K * static_cast<Sz>(kMaxAct) * 16U);
    mal(d_offs_k_, K);
    mal(d_lc_k_, K);
    mal(d_events_k_, K * 72U);
    mal(d_evlens_k_, K);
    mal(d_out_buf_, 383U);
    ck(cudaMallocHost(&h_out_pin_, 383U * sizeof(float)), "search pin out");
    ck(cudaMallocHost(&h_world_valid_pin_, K * sizeof(std::uint8_t)), "search pin valid");
}

void V72SearchEngine::free_all() noexcept {
    ws_actor_.free_all();
    ws_privq_.free_all();
    ws_bnet_.free_all();
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(d_hand_bits_);
    fr(d_shanten_words_);
    fr(d_suit_flags_);
    fr(d_off1_);
    fr(d_lc1_);
    fr(d_evlen1_);
    fr(d_worlds_4x37_);
    fr(d_world_valid_);
    fr(d_tok_priv_k_);
    fr(d_desc_k_);
    fr(d_offs_k_);
    fr(d_lc_k_);
    fr(d_events_k_);
    fr(d_evlens_k_);
    fr(d_out_buf_);
    if (h_out_pin_ != nullptr) {
        (void)cudaFreeHost(h_out_pin_);
        h_out_pin_ = nullptr;
    }
    if (h_world_valid_pin_ != nullptr) {
        (void)cudaFreeHost(h_world_valid_pin_);
        h_world_valid_pin_ = nullptr;
    }
    d_tables_ = {};
    max_worlds_ = 0;
}

V72SearchResult V72SearchEngine::eval_god_equation_from_q(
    const float* d_q_kxa,
    const float* d_actor_logits,
    const float* d_eq_logits_opt,
    const std::int8_t* d_desc_i8,
    int num_worlds,
    int num_actions,
    float tau,
    float beta,
    cudaStream_t stream
) {
    const int A = std::clamp(num_actions, 1, kMaxAct);
    v72_search_god_equation_reduce_kernel<<<1U, 128U, 0U, stream>>>(
        {d_q_kxa,
         d_actor_logits,
         d_eq_logits_opt,
         d_desc_i8,
         nullptr,
         d_out_buf_,
         num_worlds,
         A,
         tau,
         beta}
    );
    ck(cudaMemcpyAsync(
           h_out_pin_,
           d_out_buf_,
           383U * sizeof(float),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "search d2h god");
    ck(cudaStreamSynchronize(stream), "search sync god");

    V72SearchResult res{};
    res.num_actions = A;
    for (int i = 0; i < A; ++i) {
        res.sigma_star[i] = h_out_pin_[i];
        res.q_bar[i] = h_out_pin_[125 + i];
        res.actor_logits[i] = h_out_pin_[250 + i];
    }
    res.best_idx = static_cast<int>(h_out_pin_[375] + 0.5F);
    res.best_mahcu_action = static_cast<int>(h_out_pin_[376] + 0.5F);
    res.v_god = h_out_pin_[377];
    res.v_clairvoyant = h_out_pin_[378];
    res.jensen_gap = res.v_clairvoyant - res.v_god;
    res.riichi_invalid_worlds = static_cast<int>(h_out_pin_[379] + 0.5F);
    return res;
}

V72ForwardOutput V72SearchEngine::run_actor_forward_single_(
    const V72ModelParams& actor,
    const BNetV72Params* bnet_opt,
    const V72SearchStateInput& state,
    const V72SearchConfig& cfg,
    int num_actions,
    int evlen,
    cudaStream_t stream
) {
    // 1. Run 0-ply Actor forward (B=1) -> action_logits, detached encoded_bf16, B1_CD1 probs
    v72_search_set_meta1_kernel<<<1U, 32U, 0U, stream>>>(
        d_off1_,
        d_lc1_,
        d_evlen1_,
        num_actions,
        evlen
    );
    V72ForwardInput fin_a{};
    fin_a.batch = 1;
    fin_a.total_cands = num_actions;
    fin_a.tokens_bf16 = state.tok_v72_pub_bf16;
    fin_a.desc_i8 = state.desc_i8;
    fin_a.offsets = d_off1_;
    fin_a.legal_count = d_lc1_;
    fin_a.events_u32 = (actor.cfg.enable_event_gru && evlen > 0) ? state.events_u32 : nullptr;
    fin_a.event_lens = (actor.cfg.enable_event_gru && evlen > 0) ? d_evlen1_ : nullptr;
    fin_a.event_seq_len = (actor.cfg.enable_event_gru && evlen > 0) ? evlen : 0;
    fin_a.cd1_row_sums_4 = state.row_sums_4;
    fin_a.cd1_col_sums_37 = state.col_sums_37;
    fin_a.skip_value_head = true;
    fin_a.skip_belief_heads =
        (cfg.mode == V72SearchMode::Rung0 ||
         (cfg.mode == V72SearchMode::Rung2BNet && bnet_opt != nullptr));
    V72ForwardOutput fout_a{};
    v72_model_forward(actor, ws_actor_, fin_a, fout_a, false, stream);
    return fout_a;
}

void V72SearchEngine::sample_and_validate_worlds_impl_(
    const V72ForwardOutput& fout_a,
    const BNetV72Params* bnet_opt,
    const V72SearchStateInput& state,
    const V72SearchConfig& cfg,
    int num_worlds,
    cudaStream_t stream
) {
    // 2. Sample K conserved hidden worlds (Rung-1 B1_CD1 OR Rung-2 CUDA-Graphed B-Net v7.2)
    if (cfg.mode == V72SearchMode::Rung2BNet && bnet_opt != nullptr) {
        BNetSampleInput bsin{};
        bsin.num_worlds = num_worlds;
        bsin.broadcast_single_state = true;
        bsin.enc_final_bf16 = fout_a.encoded_bf16;
        bsin.row_sums_4 = state.row_sums_4;
        bsin.col_sums_37 = state.col_sums_37;
        bsin.forbid_4x37_opt = state.forbid_4x37_opt;
        bsin.temperature = cfg.world_temp;
        bsin.rng_seed = cfg.rng_seed;
        bsin.worlds_out_4x37 = d_worlds_4x37_;
        v72_bnet_sample_worlds(*bnet_opt, ws_bnet_, bsin, stream);
    } else {
        const float inv_wt = (cfg.world_temp > 1.0e-4F) ? (1.0F / cfg.world_temp) : 1.0F;
        v72_search_b1_sample_worlds_kernel<<<
            static_cast<unsigned int>((num_worlds + 31) / 32),
            32U,
            0U,
            stream>>>(
            {fout_a.b1_probs,
             state.row_sums_4,
             state.col_sums_37,
             state.forbid_4x37_opt,
             d_worlds_4x37_,
             num_worlds,
             inv_wt,
             cfg.rng_seed}
        );
    }

    // 2b. Enforce exact tile-conserved declared-riichi tenpai legality across all K worlds
    //     (zero overhead when no opponent declared riichi; leaves already-tenpai hands untouched!).
    v72_search_enforce_riichi_tenpai_kernel<<<
        static_cast<unsigned int>((num_worlds + 3) / 4),
        128U,
        0U,
        stream>>>(
        {d_tables_,
         state.tok_v72_pub_bf16,
         state.forbid_4x37_opt,
         d_worlds_4x37_,
         d_world_valid_,
         num_worlds,
         cfg.rng_seed ^ 0xA24BAED4963EE407ULL}
    );
}

int V72SearchEngine::sample_worlds_only(
    const V72ModelParams& actor,
    const BNetV72Params* bnet_opt,
    const V72SearchStateInput& state,
    const V72SearchConfig& cfg,
    cudaStream_t stream
) {
    if (cfg.mode == V72SearchMode::Rung0 || cfg.num_worlds <= 0) {
        last_q_kxa_ = nullptr;
        return 0;
    }
    const int evlen = std::clamp(state.event_len, 0, kV72MaxEvents);
    // World sampling (B-Net on encoded_bf16 or B1_CD1 on b1_probs) depends only on public state
    // tokens and events, never on candidate descriptors; pass num_actions = 1 so Actor skips
    // extra candidate scoring while leaving encoded_bf16 / b1_probs bit-identical.
    const V72ForwardOutput fout_a =
        run_actor_forward_single_(actor, bnet_opt, state, cfg, 1, evlen, stream);
    const int K = std::clamp(cfg.num_worlds, 1, max_worlds_);
    sample_and_validate_worlds_impl_(fout_a, bnet_opt, state, cfg, K, stream);
    last_q_kxa_ = nullptr;
    ck(cudaMemcpyAsync(
           h_world_valid_pin_,
           d_world_valid_,
           static_cast<Sz>(K) * sizeof(std::uint8_t),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "search d2h world valid");
    ck(cudaStreamSynchronize(stream), "search sync world valid");
    int invalid = 0;
    for (int k = 0; k < K; ++k) {
        if (h_world_valid_pin_[k] == 0U) {
            ++invalid;
        }
    }
    return invalid;
}

V72SearchResult V72SearchEngine::search_decision(
    const V72ModelParams& actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72SearchStateInput& state,
    const V72SearchConfig& cfg,
    cudaStream_t stream
) {
    const int A = std::clamp(state.legal_count, 1, kMaxAct);
    const int evlen = std::clamp(state.event_len, 0, kV72MaxEvents);

    const V72ForwardOutput fout_a =
        run_actor_forward_single_(actor, bnet_opt, state, cfg, A, evlen, stream);

    const float* eff_eq_logits = (state.eq_logits_opt != nullptr)
        ? state.eq_logits_opt
        : ((cfg.beta > 0.0F) ? fout_a.action_logits : nullptr);

    if (cfg.mode == V72SearchMode::Rung0 || privq_opt == nullptr || cfg.num_worlds <= 0) {
        last_q_kxa_ = nullptr;
        return eval_god_equation_from_q(
            nullptr,
            fout_a.action_logits,
            eff_eq_logits,
            state.desc_i8,
            0,
            A,
            cfg.tau,
            cfg.beta,
            stream
        );
    }

    const int K = std::clamp(cfg.num_worlds, 1, max_worlds_);
    sample_and_validate_worlds_impl_(fout_a, bnet_opt, state, cfg, K, stream);

    const bool fact_a = mahcu::cuda_detail::get_packet_v72_priv_factorization_a_tls() ||
        model_cfg_has_fact_a(privq_opt);

    // 3. Inject all K worlds into [K, 39, 144] (exact SWAR can_win_mask, opp_shanten, ura, furiten!)
    v72_search_inject_worlds_kernel<<<static_cast<unsigned int>((K + 3) / 4), 128U, 0U, stream>>>(
        {d_tables_,
         state.tok_v72_pub_bf16,
         d_worlds_4x37_,
         d_tok_priv_k_,
         K,
         cfg.rng_seed ^ 0x517CC1B727220A95ULL,
         fact_a}
    );

    // 4. Tile descriptors [A, 16] and public events [evlen] across K worlds
    const int tot_tile = std::max(K * A, K * std::max(1, evlen));
    v72_search_tile_desc_events_kernel<<<
        static_cast<unsigned int>((tot_tile + 255) / 256),
        256U,
        0U,
        stream>>>(
        {state.desc_i8,
         d_desc_k_,
         d_offs_k_,
         d_lc_k_,
         state.events_u32,
         d_events_k_,
         d_evlens_k_,
         K,
         A,
         evlen}
    );

    // 5. Batched 1-ply PrivQCritic forward across all K worlds simultaneously -> Q_priv[K, A]
    V72ForwardInput fin_q{};
    fin_q.batch = K;
    fin_q.total_cands = K * A;
    fin_q.tokens_bf16 = d_tok_priv_k_;
    fin_q.desc_i8 = d_desc_k_;
    fin_q.offsets = d_offs_k_;
    fin_q.legal_count = d_lc_k_;
    fin_q.events_u32 = (privq_opt->cfg.enable_event_gru && evlen > 0) ? d_events_k_ : nullptr;
    fin_q.event_lens = (privq_opt->cfg.enable_event_gru && evlen > 0) ? d_evlens_k_ : nullptr;
    fin_q.event_seq_len = (privq_opt->cfg.enable_event_gru && evlen > 0) ? evlen : 0;
    fin_q.event_stride = (privq_opt->cfg.enable_event_gru && evlen > 0) ? kV72MaxEvents : 0;
    fin_q.skip_value_head = true;
    fin_q.q_payoff = cfg.q_payoff;
    V72ForwardOutput fout_q{};
    v72_model_forward(*privq_opt, ws_privq_, fin_q, fout_q, false, stream);
    last_q_kxa_ = fout_q.action_logits;

    // 6. Anti-fusion God-Equation reduction across valid K worlds -> exact sigma*
    v72_search_god_equation_reduce_kernel<<<1U, 128U, 0U, stream>>>(
        {fout_q.action_logits,
         fout_a.action_logits,
         eff_eq_logits,
         state.desc_i8,
         d_world_valid_,
         d_out_buf_,
         K,
         A,
         cfg.tau,
         cfg.beta}
    );
    ck(cudaMemcpyAsync(
           h_out_pin_,
           d_out_buf_,
           383U * sizeof(float),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "search d2h god");
    ck(cudaStreamSynchronize(stream), "search sync god");

    V72SearchResult res{};
    res.num_actions = A;
    for (int i = 0; i < A; ++i) {
        res.sigma_star[i] = h_out_pin_[i];
        res.q_bar[i] = h_out_pin_[125 + i];
        res.actor_logits[i] = h_out_pin_[250 + i];
    }
    res.best_idx = static_cast<int>(h_out_pin_[375] + 0.5F);
    res.best_mahcu_action = static_cast<int>(h_out_pin_[376] + 0.5F);
    res.v_god = h_out_pin_[377];
    res.v_clairvoyant = h_out_pin_[378];
    res.jensen_gap = res.v_clairvoyant - res.v_god;
    res.riichi_invalid_worlds = static_cast<int>(h_out_pin_[379] + 0.5F);
    return res;
}

}  // namespace hydra3::v72
