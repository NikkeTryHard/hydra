#pragma once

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

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

inline constexpr int kMaxAct = 125;
inline constexpr int kTokPubW = kV72PublicWireWidth;  // 128
inline constexpr int kTokPrivW = kV72PrivWireWidth;  // 144

template <typename T>
bool model_cfg_has_fact_a(const T* p) noexcept {
    if constexpr (requires { p->cfg.privq_factorization_a; }) {
        return p != nullptr && p->cfg.privq_factorization_a;
    } else {
        (void)p;
        return false;
    }
}

inline void ck(cudaError_t err, const char* msg) {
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

__global__ void __launch_bounds__(32, 4) v72_search_b1_sample_worlds_kernel(B1SampleArgs a);
__global__ void __launch_bounds__(128, 4) v72_search_enforce_riichi_tenpai_kernel(
    RiichiRepairArgs a
);
__global__ void __launch_bounds__(128, 4) v72_search_inject_worlds_kernel(InjectWorldsArgs a);
__global__ void __launch_bounds__(256, 4) v72_search_tile_desc_events_kernel(TileDescEventsArgs a);
__global__ void __launch_bounds__(128, 2) v72_search_god_equation_reduce_kernel(GodEqArgs a);
__global__ void __launch_bounds__(32, 1) v72_search_set_meta1_kernel(
    U32* off1,
    std::uint8_t* lc1,
    std::int32_t* evlen1,
    int lc,
    int evlen
);

}  // namespace hydra3::v72
