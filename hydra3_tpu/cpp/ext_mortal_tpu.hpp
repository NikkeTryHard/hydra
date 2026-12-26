#pragma once
// Pure-CPU C++20/23 Mortal v4 (`0308`) observation encoder (1,012x34 + 46-action legal mask),
// Pass-4A pruned SWAR Shanten-Path (SP) table calculator, quick-eval bypass, rule_based_agari_guard,
// and Pass-1 / Step-2 Riichi / Pass-2 kan_select decoder operating directly on mahcu::State.
// Bit-parity reference: hydra3_cpp/cuda/ext/mortal_v4_{common.cuh,obs.cu,sp.cu,engine.cu}.

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__SSSE3__) || defined(__SSE4_1__) || defined(__AVX2__)
#include <immintrin.h>
#define HYDRA3_MORTAL_SIMD_X86 1
#else
#define HYDRA3_MORTAL_SIMD_X86 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_MORTAL_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define HYDRA3_MORTAL_ALWAYS_INLINE inline
#endif

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::tpu_ext {

using GameState = mahcu::State;

inline constexpr int kMortalInCh = 1012;
inline constexpr int kMortalLen = 34;
inline constexpr int kMortalObsFloats = kMortalInCh * kMortalLen;
inline constexpr int kMortalActSpace = 46;
inline constexpr int kMortalMaxSpTurns = 17;

// Lossless disjoint partition of channels [0..1011] into exact binary {0,1} bitplanes
// and continuous FP32 channels (9.12x smaller host RAM & H2D traffic, 0.000000e+00 diff).
inline constexpr int kMortalPackedBinCh = 931;
inline constexpr int kMortalPackedBinWords = (kMortalPackedBinCh + 31) / 32;  // 30
inline constexpr int kMortalPackedContCh = kMortalInCh - kMortalPackedBinCh;  // 81
inline constexpr int kMortalPackedBinU32s = kMortalLen * kMortalPackedBinWords;  // 1020
inline constexpr int kMortalPackedContFloats = kMortalLen * kMortalPackedContCh;  // 2754

struct MortalDecodeResult {
    int mahcu_action = -1;
    bool needs_pass2_kan = false;
    bool needs_step2_riichi = false;
};

namespace detail {

using mahcu::clamp_int;
using mahcu::i32;
using mahcu::i8;
using mahcu::is_all_green_tile;
using mahcu::is_chi_action;
using mahcu::is_five_type;
using mahcu::is_self_kan_action;
using mahcu::kActionChiL;
using mahcu::kActionChiLRed;
using mahcu::kActionChiM;
using mahcu::kActionChiMRed;
using mahcu::kActionChiR;
using mahcu::kActionChiRRed;
using mahcu::kActionDummy;
using mahcu::kActionHistoryLength;
using mahcu::kActionKyuushu;
using mahcu::kActionOpenKan;
using mahcu::kActionPass;
using mahcu::kActionPon;
using mahcu::kActionPonRed;
using mahcu::kActionRiichi;
using mahcu::kActionRiichiDiscardFirst;
using mahcu::kActionRiichiTsumogiri;
using mahcu::kActionRon;
using mahcu::kActionTsumo;
using mahcu::kActionTsumogiri;
using mahcu::kMaxActions;
using mahcu::kMaxDoraIndicators;
using mahcu::kMaxMelds;
using mahcu::kPlayers;
using mahcu::kSuitCodeCount;
using mahcu::kTileTypes;
using mahcu::kTileTypesWithRed;
using mahcu::kWinCurrentTile;
using mahcu::meld_action;
using mahcu::meld_contains_red;
using mahcu::meld_fu;
using mahcu::meld_has_outside;
using mahcu::meld_is_chi;
using mahcu::meld_is_closed_kan;
using mahcu::meld_is_empty;
using mahcu::meld_is_kan;
using mahcu::meld_is_pon;
using mahcu::meld_target_type;
using mahcu::pow5;
using mahcu::State;
using mahcu::Tables;
using mahcu::to_tile_type;
using mahcu::u16;
using mahcu::u32;
using mahcu::u64;
using mahcu::u8;
using mahcu::yaku_evaluate;
using mahcu::YakuValue;

inline constexpr int kMaxCandsPerSlot = 14;

inline constexpr u8 kMfCanDiscard = 1U << 0U;
inline constexpr u8 kMfCanRiichi = 1U << 1U;
inline constexpr u8 kMfCanTsumo = 1U << 2U;
inline constexpr u8 kMfCanRon = 1U << 3U;
inline constexpr u8 kMfCanDaiminkan = 1U << 4U;
inline constexpr u8 kMfCanAnkan = 1U << 5U;
inline constexpr u8 kMfCanKakan = 1U << 6U;
inline constexpr u8 kMfCanRyukyoku = 1U << 7U;

inline constexpr u8 kMf2IsMenzen = 1U << 0U;
inline constexpr u8 kMf2RiichiAcc = 1U << 1U;
inline constexpr u8 kMf2RiichiDecl = 1U << 2U;
inline constexpr u8 kMf2AtFuriten = 1U << 3U;
inline constexpr u8 kMf2CanWRiichi = 1U << 4U;
inline constexpr u8 kMf2IsIppatsu = 1U << 5U;
inline constexpr u8 kMf2IsHaitei = 1U << 6U;
inline constexpr u8 kMf2CanAfterKan = 1U << 7U;

inline constexpr u8 kMf3RobbingKan = 1U << 0U;
inline constexpr u8 kMf3FirstTurnTenhou = 1U << 1U;
inline constexpr u8 kMf3QuickBypass = 1U << 2U;
inline constexpr u8 kMf3NonDecision = 1U << 3U;
inline constexpr u8 kMf3CanPass = 1U << 4U;

inline constexpr u32 kMeldConcealed = 1U << 0U;
inline constexpr u32 kMeldHasOutside = 1U << 1U;
inline constexpr u32 kMeldHasTanyao = 1U << 2U;
inline constexpr u32 kMeldHasHonor = 1U << 3U;
inline constexpr u32 kMeldHasTerminal = 1U << 4U;
inline constexpr u32 kMeldSuited0 = 1U << 5U;
inline constexpr u32 kMeldSuited1 = 1U << 6U;
inline constexpr u32 kMeldSuited2 = 1U << 7U;
inline constexpr u32 kMeldAllGreen = 1U << 8U;

// Exact mortal_point_calc(is_oya, fu, han).tsumo_total LUTs matching mortal_v4_sp.cu.
inline constexpr float kTsumoPtsLoLut[2][16][4] = {
    {
        {800.0F, 1500.0F, 2700.0F, 5200.0F},
        {1100.0F, 2000.0F, 4000.0F, 7900.0F},
        {1500.0F, 2700.0F, 5200.0F, 8000.0F},
        {1600.0F, 3200.0F, 6400.0F, 8000.0F},
        {2000.0F, 4000.0F, 7900.0F, 8000.0F},
        {2400.0F, 4700.0F, 8000.0F, 8000.0F},
        {2700.0F, 5200.0F, 8000.0F, 8000.0F},
        {3100.0F, 5900.0F, 8000.0F, 8000.0F},
        {3200.0F, 6400.0F, 8000.0F, 8000.0F},
        {3600.0F, 7200.0F, 8000.0F, 8000.0F},
        {4000.0F, 7900.0F, 8000.0F, 8000.0F},
        {4300.0F, 8000.0F, 8000.0F, 8000.0F},
        {4700.0F, 8000.0F, 8000.0F, 8000.0F},
        {4800.0F, 8000.0F, 8000.0F, 8000.0F},
        {5200.0F, 8000.0F, 8000.0F, 8000.0F},
        {800.0F, 1600.0F, 3200.0F, 6400.0F},
    },
    {
        {1200.0F, 2100.0F, 3900.0F, 7800.0F},
        {1500.0F, 3000.0F, 6000.0F, 11700.0F},
        {2100.0F, 3900.0F, 7800.0F, 12000.0F},
        {2400.0F, 4800.0F, 9600.0F, 12000.0F},
        {3000.0F, 6000.0F, 11700.0F, 12000.0F},
        {3600.0F, 6900.0F, 12000.0F, 12000.0F},
        {3900.0F, 7800.0F, 12000.0F, 12000.0F},
        {4500.0F, 8700.0F, 12000.0F, 12000.0F},
        {4800.0F, 9600.0F, 12000.0F, 12000.0F},
        {5400.0F, 10800.0F, 12000.0F, 12000.0F},
        {6000.0F, 11700.0F, 12000.0F, 12000.0F},
        {6300.0F, 12000.0F, 12000.0F, 12000.0F},
        {6900.0F, 12000.0F, 12000.0F, 12000.0F},
        {7200.0F, 12000.0F, 12000.0F, 12000.0F},
        {7800.0F, 12000.0F, 12000.0F, 12000.0F},
        {1200.0F, 2400.0F, 4800.0F, 9600.0F},
    },
};

inline constexpr float kTsumoPtsHiLut[2][9] = {
    {8000.0F, 12000.0F, 12000.0F, 16000.0F, 16000.0F, 16000.0F, 24000.0F, 24000.0F, 32000.0F},
    {12000.0F, 18000.0F, 18000.0F, 24000.0F, 24000.0F, 24000.0F, 36000.0F, 36000.0F, 48000.0F},
};

inline constexpr float kUradoraProb[5][13] = {
    {0.639485F, 0.327801F, 0.0327134F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
    {0.406736F,
     0.42281F,
     0.147966F,
     0.021674F,
     0.0008142F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F},
    {0.257516F,
     0.406819F,
     0.246851F,
     0.0757724F,
     0.0122266F,
     0.0008004F,
     1.43e-5F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F},
    {0.162199F,
     0.346513F,
     0.301539F,
     0.142396F,
     0.0401276F,
     0.0066491F,
     0.0005575F,
     1.85e-5F,
     0.0F,
     0.0F,
     0.0F,
     0.0F,
     0.0F},
    {0.101768F,
     0.275319F,
     0.313742F,
     0.20189F,
     0.081774F,
     0.0215394F,
     0.0035918F,
     0.0003607F,
     1.52e-5F,
     3.0e-7F,
     0.0F,
     0.0F,
     0.0F},
};

consteval bool is_mortal_cont_channel(int ch) noexcept {
    if (ch >= 7 && ch <= 14) {
        return true;  // scores_rel[0..3] / 1e5 and / 30000
    }
    if (ch == 23 || ch == 24 || ch == 27) {
        return true;  // honba, kyotaku, grand_k
    }
    if (ch == 131) {
        return true;  // self kawa exp decay
    }
    if ((ch >= 324 && ch <= 326) || (ch >= 519 && ch <= 521) || (ch >= 714 && ch <= 716)) {
        return true;  // opp rel=1..3 kawa exp decay (all, tedashi, riichi)
    }
    if (ch >= 717 && ch <= 722) {
        return true;  // tiles_left, doras_owned[0..3], d_uns
    }
    if (ch == 835) {
        return true;  // tiles_seen[f] * 0.25
    }
    if (ch == 889 || ch == 890) {
        return true;  // max_ev / fallback_ev
    }
    if (ch >= 961 && ch <= 1011) {
        return true;  // SP tp[0..16], wp[0..16], ev[0..16] * ev_scale
    }
    return false;
}

struct PackedChanMap {
    std::array<std::int16_t, kMortalInCh> bin_idx{};
    std::array<std::int16_t, kMortalInCh> cont_idx{};
    int n_bin = 0;
    int n_cont = 0;
};

consteval PackedChanMap make_packed_chan_map() noexcept {
    PackedChanMap m{};
    int bi = 0;
    int ci = 0;
    for (int ch = 0; ch < kMortalInCh; ++ch) {
        if (is_mortal_cont_channel(ch)) {
            m.bin_idx[static_cast<std::size_t>(ch)] = -1;
            m.cont_idx[static_cast<std::size_t>(ch)] = static_cast<std::int16_t>(ci++);
        } else {
            m.bin_idx[static_cast<std::size_t>(ch)] = static_cast<std::int16_t>(bi++);
            m.cont_idx[static_cast<std::size_t>(ch)] = -1;
        }
    }
    m.n_bin = bi;
    m.n_cont = ci;
    return m;
}

inline constexpr PackedChanMap kPackedChanMap = make_packed_chan_map();
static_assert(kPackedChanMap.n_bin == kMortalPackedBinCh, "Mortal binary channel count mismatch");
static_assert(
    kPackedChanMap.n_cont == kMortalPackedContCh,
    "Mortal continuous channel count mismatch"
);
static_assert(
    kMortalPackedBinCh + kMortalPackedContCh == kMortalInCh,
    "Mortal packed channel partition must cover all 1012 channels"
);

template <bool kNlc>
struct ObsWriter {
    float* base = nullptr;

    void zero_all() const noexcept {
        std::memset(base, 0, static_cast<std::size_t>(kMortalObsFloats) * sizeof(float));
    }

    void assign(int ch, int col, float v) const noexcept {
        if (col < 0 || col >= kMortalLen) {
            return;
        }
        if constexpr (kNlc) {
            base
                [static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalInCh) +
                 static_cast<std::size_t>(ch)] = v;
        } else {
            base
                [static_cast<std::size_t>(ch) * static_cast<std::size_t>(kMortalLen) +
                 static_cast<std::size_t>(col)] = v;
        }
    }

    void fill(int ch, float v) const noexcept {
        if constexpr (kNlc) {
            const std::size_t c = static_cast<std::size_t>(ch);
            for (int col = 0; col < kMortalLen; ++col) {
                base[static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalInCh) + c] = v;
            }
        } else {
            float* row = base + static_cast<std::size_t>(ch) * static_cast<std::size_t>(kMortalLen);
            for (int col = 0; col < kMortalLen; ++col) {
                row[col] = v;
            }
        }
    }

    void flush() const noexcept {}
};

// L1d-resident (~15.2 KiB) lossless packed writer: 931 binary channels into uint32[34][30]
// (with O(1) broadcast fill_ones[30]) + 81 continuous channels into float[34][81].
struct ObsWriterPacked {
    u32* out_bin = nullptr;
    float* out_cont = nullptr;
    alignas(64) u32 local_bin[kMortalLen][kMortalPackedBinWords] = {};
    alignas(64) u32 fill_ones[kMortalPackedBinWords] = {};
    alignas(64) float local_cont[kMortalLen][kMortalPackedContCh] = {};

    void zero_all() noexcept {
        std::memset(local_bin, 0, sizeof(local_bin));
        std::memset(fill_ones, 0, sizeof(fill_ones));
        std::memset(local_cont, 0, sizeof(local_cont));
    }

    void assign(int ch, int col, float v) noexcept {
        if (static_cast<unsigned>(ch) >= static_cast<unsigned>(kMortalInCh) ||
            static_cast<unsigned>(col) >= static_cast<unsigned>(kMortalLen)) {
            return;
        }
        const int bi = static_cast<int>(kPackedChanMap.bin_idx[static_cast<std::size_t>(ch)]);
        if (bi >= 0) {
            const int word = bi >> 5;
            const u32 bit = 1U << static_cast<u32>(bi & 31);
            if (v != 0.0F) {
                local_bin[col][word] |= bit;
            } else {
                if ((fill_ones[word] & bit) != 0U) {
                    fill_ones[word] &= ~bit;
                    for (int c = 0; c < kMortalLen; ++c) {
                        local_bin[c][word] |= bit;
                    }
                }
                local_bin[col][word] &= ~bit;
            }
        } else {
            const int ci = static_cast<int>(kPackedChanMap.cont_idx[static_cast<std::size_t>(ch)]);
            local_cont[col][ci] = v;
        }
    }

    void fill(int ch, float v) noexcept {
        if (static_cast<unsigned>(ch) >= static_cast<unsigned>(kMortalInCh)) {
            return;
        }
        const int bi = static_cast<int>(kPackedChanMap.bin_idx[static_cast<std::size_t>(ch)]);
        if (bi >= 0) {
            const int word = bi >> 5;
            const u32 bit = 1U << static_cast<u32>(bi & 31);
            if (v != 0.0F) {
                fill_ones[word] |= bit;
            } else {
                fill_ones[word] &= ~bit;
                for (int c = 0; c < kMortalLen; ++c) {
                    local_bin[c][word] &= ~bit;
                }
            }
        } else {
            const int ci = static_cast<int>(kPackedChanMap.cont_idx[static_cast<std::size_t>(ch)]);
            for (int c = 0; c < kMortalLen; ++c) {
                local_cont[c][ci] = v;
            }
        }
    }

    void flush() const noexcept {
        for (int col = 0; col < kMortalLen; ++col) {
            u32* dst = out_bin +
                static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalPackedBinWords);
            const u32* src = local_bin[col];
            for (int w = 0; w < kMortalPackedBinWords; ++w) {
                dst[w] = src[w] | fill_ones[w];
            }
        }
        std::memcpy(out_cont, local_cont, sizeof(local_cont));
    }
};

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

#else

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

struct KawaEntry {
    u8 t37 = 0U;
    u8 flags = 0U;  // bit0=present, bit1=aka, bit2=dora_at_disc, bit3=tedashi, bit4=riichi
    u8 cp0 = 0xFFU;
    u8 cp1 = 0xFFU;
    u8 kan[4] = {};
    u8 n_kan = 0U;
};

struct FuuroSlot {
    u8 tiles[4] = {};
    u8 n_tiles = 0U;
    u8 has_aka = 0U;
};

struct ExtractedState {
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    u16 melds[4] = {};
    u8 tiles_seen[34] = {};
    u8 dora_factor[34] = {};
    u8 dora_ind[5] = {};
    u8 ankan_tiles[4] = {};
    u8 n_dora_ind = 0U;
    u8 n_ankans = 0U;
    u8 akas_seen_mask = 0U;
    u8 len_div3 = 0U;
    u64 waits_mask = 0ULL;
    u64 discarded_mask = 0ULL;
    u64 discard_cand_aka_mask = 0ULL;
    u64 riichi_discard_aka_mask = 0ULL;
    u64 kan_cand_mask = 0ULL;
    i32 scores_rel[4] = {};
    u8 init_wind_rel[4] = {};
    u8 rank = 0U;
    u8 kyoku = 0U;
    u8 bakaze = 0U;
    u8 jikaze = 0U;
    u8 round_idx = 0U;
    u8 honba = 0U;
    u8 kyotaku = 0U;
    u8 tiles_left = 0U;
    u8 self_seat = 0U;
    u8 oya_rel = 0U;
    u8 target_rel = 0U;
    u8 num_doras_in_fuuro = 0U;
    i8 shanten = 0;
    i8 real_time_shanten = 0;
    i8 last_self_tsumo = -1;
    i8 last_kawa_tile = -1;
    u8 flags = 0U;
    u8 flags2 = 0U;
    u8 flags3 = 0U;
    i32 quick_mahcu_action = -1;
    u32 mahcu_pmask0 = 0U;
    u32 mahcu_pmask1 = 0U;
    u32 mahcu_pmask2 = 0U;
    u32 mahcu_emask0 = 0U;
    u32 mahcu_emask1 = 0U;
    u32 mahcu_emask2 = 0U;
};

struct ObsScratch {
    KawaEntry kawa[4][32] = {};
    u8 kawa_len[4] = {};
    u8 kawa_ov_cnt[4][34] = {};
    u8 kawa_ov_aka[4] = {};
    FuuroSlot fuuro[4][4] = {};
    u8 fuuro_cnt[4] = {};
    u8 pon_slot[4][34] = {};
    u64 ankan_mask[4] = {};
    u64 pon_mask[4] = {};
    u8 tiles_seen[34] = {};
    u8 seen_at_3n1[34] = {};
    u8 dora_f_cur[34] = {};
    u8 dora_f_final[34] = {};
    u8 last_ted[4][2] = {};
    u8 rii_sute[4][2] = {};
    u8 doras_owned[4] = {};
    u8 riichi_decl_flag[4] = {};
    u8 akas_seen = 0U;
    u8 self_same_cycle_fur = 0U;
    u8 keep_sh_mask[34] = {};
    u8 next_sh_mask[34] = {};
    u8 uncond_tp_mask[34] = {};
    u8 sh_after_disc[34] = {};
    u8 int_kan[4][4] = {};
    u8 int_kan_n[4] = {};
    u8 int_cp[4][2] = {};
    u8 rii_pending[4] = {};
    ExtractedState ext{};
};

inline int decode_mortal_to_mahcu_single(const ExtractedState& e, int m_act) noexcept {
    if (m_act >= 0 && m_act < 37) {
        if (m_act == static_cast<int>(e.last_self_tsumo) &&
            pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionTsumogiri)) {
            return kActionTsumogiri;
        }
        if (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, m_act)) {
            return m_act;
        }
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionTsumogiri)
            ? kActionTsumogiri
            : m_act;
    }
    if (m_act == 38) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiLRed)
            ? kActionChiLRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiL)
                   ? kActionChiL
                   : kActionPass);
    }
    if (m_act == 39) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiMRed)
            ? kActionChiMRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiM)
                   ? kActionChiM
                   : kActionPass);
    }
    if (m_act == 40) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiRRed)
            ? kActionChiRRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiR)
                   ? kActionChiR
                   : kActionPass);
    }
    if (m_act == 41) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionPonRed)
            ? kActionPonRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionPon) ? kActionPon
                                                                                     : kActionPass);
    }
    if (m_act == 42) {
        if ((e.flags & kMfCanDaiminkan) != 0U) {
            return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionOpenKan)
                ? kActionOpenKan
                : kActionPass;
        }
        if (e.kan_cand_mask != 0ULL) {
            return 37 + std::countr_zero(e.kan_cand_mask);
        }
        return kActionPass;
    }
    if (m_act == 43) {
        return ((e.flags & kMfCanTsumo) != 0U) ? kActionTsumo : kActionRon;
    }
    if (m_act == 44) {
        return kActionKyuushu;
    }
    return kActionPass;
}

inline void reset_obs_scratch(ObsScratch& sm) noexcept {
    std::memset(sm.tiles_seen, 0, sizeof(sm.tiles_seen));
    std::memset(sm.seen_at_3n1, 0, sizeof(sm.seen_at_3n1));
    std::memset(sm.dora_f_cur, 0, sizeof(sm.dora_f_cur));
    std::memset(sm.dora_f_final, 0, sizeof(sm.dora_f_final));
    std::memset(sm.keep_sh_mask, 0, sizeof(sm.keep_sh_mask));
    std::memset(sm.next_sh_mask, 0, sizeof(sm.next_sh_mask));
    std::memset(sm.uncond_tp_mask, 0, sizeof(sm.uncond_tp_mask));
    std::memset(sm.sh_after_disc, 15, sizeof(sm.sh_after_disc));
    std::memset(sm.kawa_ov_cnt, 0, sizeof(sm.kawa_ov_cnt));
    std::memset(sm.pon_slot, 0xFF, sizeof(sm.pon_slot));
    std::memset(sm.int_kan, 0, sizeof(sm.int_kan));
    for (int r = 0; r < 4; ++r) {
        sm.kawa_len[r] = 0U;
        sm.kawa_ov_aka[r] = 0U;
        sm.fuuro_cnt[r] = 0U;
        sm.ankan_mask[r] = 0ULL;
        sm.pon_mask[r] = 0ULL;
        sm.doras_owned[r] = 0U;
        sm.riichi_decl_flag[r] = 0U;
        sm.last_ted[r][0] = 0xFFU;
        sm.last_ted[r][1] = 0U;
        sm.rii_sute[r][0] = 0xFFU;
        sm.rii_sute[r][1] = 0U;
        sm.int_kan_n[r] = 0U;
        sm.int_cp[r][0] = 0xFFU;
        sm.int_cp[r][1] = 0xFFU;
        sm.rii_pending[r] = 0U;
    }
    sm.akas_seen = 0U;
    sm.self_same_cycle_fur = 0U;
    sm.ext = ExtractedState{};
}

inline void replay_history_into_scratch(
    const State& st,
    int self,
    int target,
    int n_dora,
    u64 self_cw,
    ObsScratch& sm,
    u8& self_real_disc_out
) noexcept {
    ExtractedState& e = sm.ext;
    for (int rel = 0; rel < static_cast<int>(e.oya_rel); ++rel) {
        sm.kawa[rel][sm.kawa_len[rel]++] = KawaEntry{};
    }

    int dora_rev = 0;
    auto reveal_next_dora = [&]() noexcept {
        if (dora_rev < n_dora && e.dora_ind[dora_rev] < 37U) {
            const int di = static_cast<int>(e.dora_ind[dora_rev++]);
            const int df = to_tile_type(di);
            ++sm.tiles_seen[df];
            if (di >= 34) {
                sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(di - 34));
            }
            ++sm.dora_f_cur[dora_next(df)];
        }
    };
    reveal_next_dora();

    const bool track_waits = (self_cw != 0ULL);
    bool pend_kan_dora = false;
    int last_disc_abs = -1;
    int last_disc_t37 = -1;
    int self_last_disc_step = -1;
    u8 self_real_disc = 0U;
    if (track_waits) {
        std::memcpy(sm.seen_at_3n1, sm.tiles_seen, 34U);
    }

    const int steps = std::min(static_cast<int>(st.round.round_step), kActionHistoryLength);
    for (int stp = 0; stp < steps; ++stp) {
        const int raw_p = static_cast<int>(st.round.action_history[0][stp]);
        if (raw_p < 0) {
            continue;
        }
        const int p = raw_p & 3;
        const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
        const int tg = static_cast<int>(st.round.action_history[2][stp]);
        const int rel = (p - self + 4) & 3;

        if (act == kActionRiichi) {
            sm.rii_pending[p] = 1U;
            sm.riichi_decl_flag[rel] = 1U;
        } else if (act >= 0 && act < kTileTypesWithRed) {
            const int f = to_tile_type(act);
            const bool is_aka = (act >= 34);
            const bool is_ted = (tg == 0);
            const bool is_rii = (sm.rii_pending[p] != 0U);
            const bool is_dora = (sm.dora_f_cur[f] > 0U);
            sm.rii_pending[p] = 0U;

            if (sm.kawa_len[rel] < 32U) {
                KawaEntry ke{};
                ke.t37 = static_cast<u8>(act);
                ke.flags = static_cast<u8>(
                    1U | (is_aka ? 2U : 0U) | (is_dora ? 4U : 0U) | (is_ted ? 8U : 0U) |
                    (is_rii ? 16U : 0U)
                );
                ke.cp0 = sm.int_cp[rel][0];
                ke.cp1 = sm.int_cp[rel][1];
                ke.n_kan = sm.int_kan_n[rel];
                for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
                    ke.kan[k] = sm.int_kan[rel][k];
                }
                sm.kawa[rel][sm.kawa_len[rel]++] = ke;
            }
            sm.int_cp[rel][0] = 0xFFU;
            sm.int_cp[rel][1] = 0xFFU;
            sm.int_kan_n[rel] = 0U;

            ++sm.kawa_ov_cnt[rel][f];
            if (is_aka) {
                sm.kawa_ov_aka[rel] |= static_cast<u8>(1U << static_cast<u32>(act - 34));
                sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(act - 34));
            }
            ++sm.tiles_seen[f];
            if (is_ted) {
                sm.last_ted[rel][0] = static_cast<u8>(act);
                sm.last_ted[rel][1] = is_dora ? 1U : 0U;
            }
            if (is_rii) {
                sm.rii_sute[rel][0] = static_cast<u8>(act);
                sm.rii_sute[rel][1] = is_dora ? 1U : 0U;
            }
            if (pend_kan_dora) {
                reveal_next_dora();
                pend_kan_dora = false;
            }
            last_disc_abs = p;
            last_disc_t37 = act;
            if (p == self) {
                ++self_real_disc;
                e.discarded_mask |= (1ULL << static_cast<u32>(f));
                self_last_disc_step = stp;
                if (track_waits) {
                    std::memcpy(sm.seen_at_3n1, sm.tiles_seen, 34U);
                }
            }
        } else if (
            act == kActionPon || act == kActionPonRed || act == kActionOpenKan || is_chi_action(act)
        ) {
            const int tgt_f = (last_disc_t37 >= 0) ? to_tile_type(last_disc_t37) : 0;
            const bool tgt_aka = (last_disc_t37 >= 34);
            if ((act == kActionPon || act == kActionPonRed || act == kActionOpenKan) &&
                last_disc_abs >= 0) {
                int idx = (last_disc_abs + 1) & 3;
                while (idx != p) {
                    const int r_pad = (idx - self + 4) & 3;
                    if (sm.kawa_len[r_pad] < 32U) {
                        sm.kawa[r_pad][sm.kawa_len[r_pad]++] = KawaEntry{};
                    }
                    idx = (idx + 1) & 3;
                }
            }
            FuuroSlot fs{};
            if (is_chi_action(act)) {
                const int ci = mahcu::chi_index(act);
                const int lo = tgt_f - ci;
                const bool red =
                    (act == kActionChiLRed || act == kActionChiMRed || act == kActionChiRRed);
                fs.n_tiles = 3U;
                fs.tiles[0] = static_cast<u8>(lo);
                fs.tiles[1] = static_cast<u8>(lo + 1);
                fs.tiles[2] = static_cast<u8>(lo + 2);
                fs.has_aka = (tgt_aka || red) ? 1U : 0U;
                u8 c0 = 0xFFU;
                u8 c1 = 0xFFU;
                for (int k = 0; k < 3; ++k) {
                    const int tf = lo + k;
                    if (tf == tgt_f) {
                        continue;
                    }
                    ++sm.tiles_seen[tf];
                    if (c0 == 0xFFU) {
                        c0 = static_cast<u8>(tf);
                    } else {
                        c1 = static_cast<u8>(tf);
                    }
                }
                if (red && lo <= 26) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                }
                sm.int_cp[rel][0] = (c0 < c1) ? c0 : c1;
                sm.int_cp[rel][1] = (c0 < c1) ? c1 : c0;
            } else if (act == kActionPon || act == kActionPonRed) {
                const bool red = (act == kActionPonRed);
                fs.n_tiles = 3U;
                fs.tiles[0] = static_cast<u8>(tgt_f);
                fs.tiles[1] = static_cast<u8>(tgt_f);
                fs.tiles[2] = static_cast<u8>(tgt_f);
                fs.has_aka = (tgt_aka || red) ? 1U : 0U;
                sm.tiles_seen[tgt_f] = static_cast<u8>(sm.tiles_seen[tgt_f] + 2U);
                if (red && is_five_type(tgt_f)) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                sm.int_cp[rel][0] = static_cast<u8>(tgt_f);
                sm.int_cp[rel][1] = static_cast<u8>(tgt_f);
                sm.pon_mask[p] |= (1ULL << static_cast<u32>(tgt_f));
                sm.pon_slot[rel][tgt_f] = sm.fuuro_cnt[rel];
            } else {
                fs.n_tiles = 4U;
                for (int k = 0; k < 4; ++k) {
                    fs.tiles[k] = static_cast<u8>(tgt_f);
                }
                fs.has_aka = is_five_type(tgt_f) ? 1U : 0U;
                sm.tiles_seen[tgt_f] = static_cast<u8>(sm.tiles_seen[tgt_f] + 3U);
                if (is_five_type(tgt_f)) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (sm.int_kan_n[rel] < 4U) {
                    sm.int_kan[rel][sm.int_kan_n[rel]++] = static_cast<u8>(tgt_f);
                }
                if (pend_kan_dora) {
                    reveal_next_dora();
                }
                pend_kan_dora = true;
            }
            if (sm.fuuro_cnt[rel] < 4U) {
                sm.fuuro[rel][sm.fuuro_cnt[rel]++] = fs;
            }
            if (p == self && act == kActionOpenKan) {
                self_last_disc_step = stp;
                if (track_waits) {
                    std::memcpy(sm.seen_at_3n1, sm.tiles_seen, 34U);
                }
            }
        } else if (is_self_kan_action(act)) {
            const int kf = act - kTileTypesWithRed;
            const bool is_kakan = ((sm.pon_mask[p] >> static_cast<u32>(kf)) & 1ULL) != 0ULL;
            if (sm.int_kan_n[rel] < 4U) {
                sm.int_kan[rel][sm.int_kan_n[rel]++] = static_cast<u8>(kf);
            }
            if (pend_kan_dora) {
                reveal_next_dora();
                pend_kan_dora = false;
            }
            if (is_kakan) {
                const u8 ps = sm.pon_slot[rel][kf];
                if (ps < 4U) {
                    sm.fuuro[rel][ps].tiles[3] = static_cast<u8>(kf);
                    sm.fuuro[rel][ps].n_tiles = 4U;
                    if (is_five_type(kf)) {
                        sm.fuuro[rel][ps].has_aka = 1U;
                        sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                    }
                }
                ++sm.tiles_seen[kf];
                pend_kan_dora = true;
            } else {
                sm.ankan_mask[rel] |= (1ULL << static_cast<u32>(kf));
                sm.tiles_seen[kf] = static_cast<u8>(sm.tiles_seen[kf] + 4U);
                if (is_five_type(kf)) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                }
                reveal_next_dora();
            }
            if (p == self) {
                self_last_disc_step = stp;
                if (track_waits) {
                    std::memcpy(sm.seen_at_3n1, sm.tiles_seen, 34U);
                }
            }
        }
    }

    while (dora_rev < n_dora) {
        reveal_next_dora();
    }

    if (track_waits) {
        const int fur_end = (target >= 0 && steps > 0) ? (steps - 1) : steps;
        for (int stp = self_last_disc_step + 1; stp < fur_end; ++stp) {
            const int raw_p = static_cast<int>(st.round.action_history[0][stp]);
            if (raw_p < 0) {
                continue;
            }
            const int p = raw_p & 3;
            const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
            if (p != self && act >= 0 && act < kTileTypesWithRed) {
                const int f = to_tile_type(act);
                if (((self_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    sm.self_same_cycle_fur = 1U;
                    break;
                }
            }
        }
    }
    self_real_disc_out = self_real_disc;
}

inline void extract_mortal_state(
    const State& st,
    const Tables* tables,
    bool at_kan_select,
    bool enable_quick_eval,
    ObsScratch& sm,
    u8* out_mask46
) noexcept {
    reset_obs_scratch(sm);
    const int self = static_cast<int>(st.current_player) & 3;
    const int dealer = static_cast<int>(st.round.dealer) & 3;
    const int last_p = static_cast<int>(st.round.last_player);
    const int last_draw = static_cast<int>(st.round.last_draw);
    const int target = static_cast<int>(st.round.target);
    const int next_ix = static_cast<int>(st.round.next_deck_ix);
    const int last_ix = static_cast<int>(st.round.last_deck_ix);
    const int n_kan_doras = static_cast<int>(static_cast<u32>(st.round.n_kan_doras) & 7U);
    const int n_dora =
        (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;

    ExtractedState& e = sm.ext;
    e.self_seat = static_cast<u8>(self);
    e.oya_rel = static_cast<u8>((dealer - self + 4) & 3);
    e.target_rel = (last_p >= 0) ? static_cast<u8>((last_p - self + 4) & 3) : 0U;
    e.round_idx = static_cast<u8>(st.round.round);
    e.kyoku = static_cast<u8>(st.round.round & 3);
    e.bakaze = static_cast<u8>(27 + (static_cast<int>(st.round.round) / 4));
    e.jikaze = static_cast<u8>(27 + static_cast<int>(st.round.seat_wind[self]));
    e.honba = static_cast<u8>(clamp_int(static_cast<int>(st.round.honba), 0, 255));
    e.kyotaku = static_cast<u8>(clamp_int(static_cast<int>(st.round.kyotaku), 0, 255));
    e.tiles_left = static_cast<u8>(clamp_int(next_ix - last_ix + 1, 0, 70));
    e.n_dora_ind = static_cast<u8>(n_dora);
    e.last_self_tsumo = static_cast<i8>((target < 0) ? last_draw : -1);
    e.last_kawa_tile = static_cast<i8>(target);

    pack_player_swar_hand(st, self, e.hm, e.hp, e.hs, e.hz);
    const int mc_self = static_cast<int>((e.hz >> 24U) & 7U);
    e.len_div3 = static_cast<u8>((mc_self <= 4) ? (4 - mc_self) : 0);
    for (int m = 0; m < kMaxMelds; ++m) {
        e.melds[m] = st.players.melds[self][m];
    }

    pack_action_mask87(st.legal_action_mask, e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2);
    pack_action_mask87(
        st.players.legal_action_mask[self],
        e.mahcu_pmask0,
        e.mahcu_pmask1,
        e.mahcu_pmask2
    );

    for (int rel = 0; rel < 4; ++rel) {
        const int abs_p = (self + rel) & 3;
        e.scores_rel[rel] = st.round.score[abs_p] * 100;
        e.init_wind_rel[rel] = static_cast<u8>(st.round.init_wind[abs_p] & 3);
    }
    int rk = 0;
    for (int rel = 1; rel < 4; ++rel) {
        if (e.scores_rel[rel] > e.scores_rel[0] ||
            (e.scores_rel[rel] == e.scores_rel[0] && e.init_wind_rel[rel] < e.init_wind_rel[0])) {
            ++rk;
        }
    }
    e.rank = static_cast<u8>(rk);

    for (int d = 0; d < 5; ++d) {
        e.dora_ind[d] = 0xFFU;
    }
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(st.round.dora_indicators[d]);
        if (di >= 0 && di < 37) {
            e.dora_ind[d] = static_cast<u8>(di);
            ++sm.dora_f_final[dora_next(to_tile_type(di))];
        }
    }
    std::memcpy(e.dora_factor, sm.dora_f_final, 34U);

    u64 self_cw = 0ULL;
    for (int f = 0; f < 34; ++f) {
        if (st.players.can_win[self][f]) {
            self_cw |= (1ULL << static_cast<u32>(f));
        }
    }

    u8 self_real_disc = 0U;
    replay_history_into_scratch(st, self, target, n_dora, self_cw, sm, self_real_disc);

    u32 h3n1_m = e.hm;
    u32 h3n1_p = e.hp;
    u32 h3n1_s = e.hs;
    u32 h3n1_z = e.hz;
    if (e.last_self_tsumo >= 0) {
        swar_sub_t37(h3n1_m, h3n1_p, h3n1_s, h3n1_z, static_cast<int>(e.last_self_tsumo));
    }
    int self_hand_dora = std::popcount((e.hz >> 21U) & 7U);
    sm.akas_seen |= static_cast<u8>((e.hz >> 21U) & 7U);
    u64 w_mask = 0ULL;
    for (int f = 0; f < 34; ++f) {
        const int hc = swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
        sm.tiles_seen[f] =
            static_cast<u8>(clamp_int(static_cast<int>(sm.tiles_seen[f]) + hc, 0, 4));
        if (self_cw != 0ULL && ((self_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            const int h3c = swar_cnt(h3n1_m, h3n1_p, h3n1_s, h3n1_z, f);
            const int s3n1 = clamp_int(static_cast<int>(sm.seen_at_3n1[f]) + h3c, 0, 4);
            sm.seen_at_3n1[f] = static_cast<u8>(s3n1);
            if (s3n1 < 4) {
                w_mask |= (1ULL << static_cast<u32>(f));
            }
        }
        self_hand_dora += hc * static_cast<int>(sm.dora_f_final[f]);
        e.tiles_seen[f] = sm.tiles_seen[f];
    }
    e.akas_seen_mask = sm.akas_seen;

    e.n_ankans = 0U;
    for (int rel = 0; rel < 4; ++rel) {
        int d_own = (rel == 0) ? self_hand_dora : 0;
        for (int m = 0; m < static_cast<int>(sm.fuuro_cnt[rel]); ++m) {
            const FuuroSlot& fs = sm.fuuro[rel][m];
            for (int k = 0; k < static_cast<int>(fs.n_tiles); ++k) {
                d_own += static_cast<int>(sm.dora_f_final[fs.tiles[k]]);
            }
            if (fs.has_aka != 0U) {
                ++d_own;
            }
        }
        u64 am = sm.ankan_mask[rel];
        while (am != 0ULL) {
            const int af = std::countr_zero(am);
            am &= (am - 1ULL);
            d_own += 4 * static_cast<int>(sm.dora_f_final[af]) + (is_five_type(af) ? 1 : 0);
            if (rel == 0 && e.n_ankans < 4U) {
                e.ankan_tiles[e.n_ankans++] = static_cast<u8>(af);
            }
        }
        sm.doras_owned[rel] = static_cast<u8>(d_own);
    }
    const bool is_menzen = st.players.is_hand_concealed[self];
    e.num_doras_in_fuuro = (is_menzen && e.n_ankans == 0U)
        ? 0U
        : static_cast<u8>(
              (static_cast<int>(sm.doras_owned[0]) > self_hand_dora)
                  ? (static_cast<int>(sm.doras_owned[0]) - self_hand_dora)
                  : 0
          );

    e.waits_mask = w_mask;

    const bool rii_acc = st.players.riichi[self];
    const bool rii_decl = rii_acc || st.players.riichi_declared[self];
    const bool mahcu_fur = st.players.furiten_by_discard[self] || st.players.furiten_by_pass[self];
    const bool at_fur =
        mahcu_fur || (sm.self_same_cycle_fur != 0U) || ((self_cw & e.discarded_mask) != 0ULL);

    const u32 pm0 = e.mahcu_pmask0;
    const u32 pm1 = e.mahcu_pmask1;
    const u32 pm2 = e.mahcu_pmask2;
    const u32 em0 = e.mahcu_emask0;
    const u32 em1 = e.mahcu_emask1;
    const u32 em2 = e.mahcu_emask2;
    u64 disc_aka = 0ULL;
    for (int t = 0; t < 37; ++t) {
        if (pmask_bit(em0, em1, em2, t)) {
            disc_aka |= (1ULL << static_cast<u32>(t));
        }
    }
    if (pmask_bit(em0, em1, em2, kActionTsumogiri) && e.last_self_tsumo >= 0) {
        disc_aka |= (1ULL << static_cast<u32>(e.last_self_tsumo));
    }
    for (int s = 0; s < 3; ++s) {
        const int f5 = s * 9 + 4;
        if (((e.hz >> static_cast<u32>(21 + s)) & 1U) != 0U &&
            swar_cnt(e.hm, e.hp, e.hs, e.hz, f5) == 1) {
            disc_aka &= ~(1ULL << static_cast<u32>(f5));
        }
    }
    const bool can_disc = (disc_aka != 0ULL);
    const bool can_rii = pmask_bit(em0, em1, em2, kActionRiichi);
    const bool can_tsumo = pmask_bit(em0, em1, em2, kActionTsumo);
    const bool can_ron = pmask_bit(em0, em1, em2, kActionRon);
    const bool can_chi_l =
        pmask_bit(pm0, pm1, pm2, kActionChiL) || pmask_bit(pm0, pm1, pm2, kActionChiLRed);
    const bool can_chi_m =
        pmask_bit(pm0, pm1, pm2, kActionChiM) || pmask_bit(pm0, pm1, pm2, kActionChiMRed);
    const bool can_chi_r =
        pmask_bit(pm0, pm1, pm2, kActionChiR) || pmask_bit(pm0, pm1, pm2, kActionChiRRed);
    const bool can_pon =
        pmask_bit(pm0, pm1, pm2, kActionPon) || pmask_bit(pm0, pm1, pm2, kActionPonRed);
    const bool can_dmk = pmask_bit(pm0, pm1, pm2, kActionOpenKan);
    const bool can_pass = can_chi_l || can_chi_m || can_chi_r || can_pon || can_dmk || can_ron;
    u64 kan_m = 0ULL;
    bool has_ankan = false;
    bool has_kakan = false;
    for (int f = 0; f < 34; ++f) {
        if (pmask_bit(em0, em1, em2, 37 + f)) {
            kan_m |= (1ULL << static_cast<u32>(f));
            if (((sm.pon_mask[self] >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                has_kakan = true;
            } else {
                has_ankan = true;
            }
        }
    }
    const bool can_ryu = can_disc && pmask_bit(em0, em1, em2, kActionKyuushu);
    const bool is_non_dec = pmask_bit(em0, em1, em2, kActionDummy) ||
        (!can_disc && pmask_bit(em0, em1, em2, kActionKyuushu));

    e.discard_cand_aka_mask = disc_aka;
    e.kan_cand_mask = kan_m;
    e.flags = static_cast<u8>(
        (can_disc ? kMfCanDiscard : 0U) | (can_rii ? kMfCanRiichi : 0U) |
        (can_tsumo ? kMfCanTsumo : 0U) | (can_ron ? kMfCanRon : 0U) |
        (can_dmk ? kMfCanDaiminkan : 0U) | (has_ankan ? kMfCanAnkan : 0U) |
        (has_kakan ? kMfCanKakan : 0U) | (can_ryu ? kMfCanRyukyoku : 0U)
    );
    const bool no_calls_or_kans =
        (sm.fuuro_cnt[0] == 0U && sm.fuuro_cnt[1] == 0U && sm.fuuro_cnt[2] == 0U &&
         sm.fuuro_cnt[3] == 0U && sm.ankan_mask[0] == 0ULL && sm.ankan_mask[1] == 0ULL &&
         sm.ankan_mask[2] == 0ULL && sm.ankan_mask[3] == 0ULL);
    const bool is_first_unint = (self_real_disc == 0U && no_calls_or_kans);
    e.flags2 = static_cast<u8>(
        (is_menzen ? kMf2IsMenzen : 0U) | (rii_acc ? kMf2RiichiAcc : 0U) |
        (rii_decl ? kMf2RiichiDecl : 0U) | (at_fur ? kMf2AtFuriten : 0U) |
        ((st.players.double_riichi[self] || is_first_unint) ? kMf2CanWRiichi : 0U) |
        (st.players.ippatsu[self] ? kMf2IsIppatsu : 0U) | (st.round.is_haitei ? kMf2IsHaitei : 0U) |
        (st.round.can_after_kan ? kMf2CanAfterKan : 0U)
    );
    const bool quick_bypass = enable_quick_eval && !at_kan_select && can_disc && !can_rii &&
        !can_tsumo && !has_ankan && !has_kakan && !can_ryu && (std::popcount(disc_aka) == 1);
    const bool robbing_kan =
        (st.round.kan_declared || st.round.can_robbing_kan) && (st.round.target >= 0);
    e.flags3 = static_cast<u8>(
        (robbing_kan ? kMf3RobbingKan : 0U) | (is_first_unint ? kMf3FirstTurnTenhou : 0U) |
        (quick_bypass ? kMf3QuickBypass : 0U) | (is_non_dec ? kMf3NonDecision : 0U) |
        (can_pass ? kMf3CanPass : 0U)
    );
    if (is_non_dec) {
        e.quick_mahcu_action =
            pmask_bit(em0, em1, em2, kActionDummy) ? kActionDummy : kActionKyuushu;
    } else if (quick_bypass) {
        const int only_t = std::countr_zero(disc_aka);
        e.quick_mahcu_action = decode_mortal_to_mahcu_single(e, only_t);
    }

    if (tables != nullptr) {
        int st_sh = 0;
        if (can_disc && e.last_self_tsumo < 0) {
            st_sh = shanten_swar(*tables, e.hm, e.hp, e.hs, e.hz, static_cast<int>(e.len_div3));
        } else {
            st_sh =
                shanten_swar(*tables, h3n1_m, h3n1_p, h3n1_s, h3n1_z, static_cast<int>(e.len_div3));
        }
        e.shanten = static_cast<i8>((st_sh < 0) ? 0 : st_sh);
    }

    if (out_mask46 != nullptr) {
        std::memset(out_mask46, 0, kMortalActSpace);
        if (at_kan_select) {
            for (int f = 0; f < 34; ++f) {
                if (((kan_m >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    out_mask46[f] = 1U;
                }
            }
        } else {
            for (int t = 0; t < 37; ++t) {
                if (((disc_aka >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                    out_mask46[t] = 1U;
                }
            }
            if (can_rii) {
                out_mask46[37] = 1U;
            }
            if (can_chi_l) {
                out_mask46[38] = 1U;
            }
            if (can_chi_m) {
                out_mask46[39] = 1U;
            }
            if (can_chi_r) {
                out_mask46[40] = 1U;
            }
            if (can_pon) {
                out_mask46[41] = 1U;
            }
            if (can_dmk || has_ankan || has_kakan) {
                out_mask46[42] = 1U;
            }
            if (can_tsumo || can_ron) {
                out_mask46[43] = 1U;
            }
            if (can_ryu) {
                out_mask46[44] = 1U;
            }
            if (can_pass) {
                out_mask46[45] = 1U;
            }
        }
    }
}

inline void compute_discard_features(const Tables& tables, ObsScratch& sm) noexcept {
    ExtractedState& e = sm.ext;
    const bool can_disc = (e.flags & kMfCanDiscard) != 0U;
    const int len_div3 = static_cast<int>(e.len_div3);

    bool any_next = false;
    if (can_disc) {
        ShantenBase6 sb{};
        shanten_base_init(tables, e.hm, e.hp, e.hs, e.hz, len_div3, sb);
        for (int f = 0; f < 34; ++f) {
            const int c = swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
            if (c <= 0) {
                continue;
            }
            const int sh_d = shanten_inc_1tile(tables, sb, f, c, -1, len_div3);
            sm.sh_after_disc[f] = static_cast<u8>((sh_d < 0) ? 0 : sh_d);
            const bool has_cand =
                (((e.discard_cand_aka_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) ||
                (f == 4 && ((e.discard_cand_aka_mask >> 34U) & 1ULL) != 0ULL) ||
                (f == 13 && ((e.discard_cand_aka_mask >> 35U) & 1ULL) != 0ULL) ||
                (f == 22 && ((e.discard_cand_aka_mask >> 36U) & 1ULL) != 0ULL);
            if (has_cand) {
                if (sh_d == static_cast<int>(e.shanten)) {
                    sm.keep_sh_mask[f] = 1U;
                } else if (sh_d < static_cast<int>(e.shanten)) {
                    sm.next_sh_mask[f] = 1U;
                    any_next = true;
                }
            }
        }
    }

    int rt_sh = static_cast<int>(e.shanten);
    if (can_disc) {
        if (e.shanten > 0) {
            if (any_next) {
                rt_sh = static_cast<int>(e.shanten) - 1;
            }
        } else if (e.last_self_tsumo >= 0) {
            const int lf = to_tile_type(static_cast<int>(e.last_self_tsumo));
            if (((e.waits_mask >> static_cast<u32>(lf)) & 1ULL) != 0ULL) {
                rt_sh = -1;
            }
        } else {
            rt_sh = shanten_swar(tables, e.hm, e.hp, e.hs, e.hz, len_div3);
        }
    }
    e.real_time_shanten = static_cast<i8>(rt_sh);

    u64 rii_d = 0ULL;
    if ((e.flags & kMfCanRiichi) != 0U) {
        for (int t = 0; t < 37; ++t) {
            if (((e.discard_cand_aka_mask >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                if (sm.sh_after_disc[to_tile_type(t)] == 0U) {
                    rii_d |= (1ULL << static_cast<u32>(t));
                }
            }
        }
    }
    e.riichi_discard_aka_mask = rii_d;

    if (!can_disc || e.shanten > 1 || e.tiles_left == 0U || rt_sh < 0) {
        return;
    }
    if ((e.flags2 & kMf2RiichiAcc) != 0U) {
        if ((e.flags2 & kMf2AtFuriten) == 0U && e.last_self_tsumo >= 0) {
            sm.uncond_tp_mask[to_tile_type(static_cast<int>(e.last_self_tsumo))] = 1U;
        }
        return;
    }

    u64 live_mask = 0ULL;
    u64 cd_mask = 0ULL;
    for (int f = 0; f < 34; ++f) {
        if (sm.tiles_seen[f] < 4U) {
            live_mask |= (1ULL << static_cast<u32>(f));
        }
        if (sm.sh_after_disc[f] == 0U && (sm.keep_sh_mask[f] != 0U || sm.next_sh_mask[f] != 0U)) {
            cd_mask |= (1ULL << static_cast<u32>(f));
        }
    }
    const int mc = static_cast<int>((e.hz >> 24U) & 7U);
    i8 h37_tmp[37];
    const i8 zero_dora[34] = {};
    while (cd_mask != 0ULL) {
        const int d = std::countr_zero(cd_mask);
        cd_mask &= (cd_mask - 1ULL);
        u32 tm = e.hm;
        u32 tp = e.hp;
        u32 ts = e.hs;
        u32 tz = e.hz;
        swar_add(tm, tp, ts, tz, d, -1);
        ShantenBase6 sb_d{};
        shanten_base_init(tables, tm, tp, ts, tz, len_div3, sb_d);
        u64 win_mask = 0ULL;
        for (int w = 0; w < 34; ++w) {
            const int cw = swar_cnt(tm, tp, ts, tz, w);
            if (cw < 4 && shanten_inc_1tile(tables, sb_d, w, cw, 1, len_div3) == -1) {
                win_mask |= (1ULL << static_cast<u32>(w));
            }
        }
        const bool fur = ((win_mask & (e.discarded_mask | (1ULL << static_cast<u32>(d)))) != 0ULL);
        u64 live_waits = fur ? 0ULL : (win_mask & live_mask);
        if (live_waits != 0ULL) {
            swar_to_h37(tm, tp, ts, tz, h37_tmp);
            while (live_waits != 0ULL) {
                const int w = std::countr_zero(live_waits);
                live_waits &= (live_waits - 1ULL);
                const YakuValue yv = yaku_evaluate(
                    tables,
                    h37_tmp,
                    e.melds,
                    mc,
                    w,
                    false,
                    true,
                    static_cast<int>(e.bakaze) - 27,
                    static_cast<int>(e.jikaze) - 27,
                    zero_dora,
                    false,
                    nullptr,
                    false
                );
                if (yv.has_yaku) {
                    sm.uncond_tp_mask[d] = 1U;
                    break;
                }
            }
        }
    }
}

template <typename Writer>
inline void emit_kawa_channels(const ObsScratch& sm, Writer& w) noexcept {
    const float* exp_lut = kawa_exp_decay_lut();
    int max_kl = 0;
    for (int r = 0; r < 4; ++r) {
        if (static_cast<int>(sm.kawa_len[r]) > max_kl) {
            max_kl = static_cast<int>(sm.kawa_len[r]);
        }
    }
    auto emit_self_slot = [&](int ch_base, const KawaEntry& ke) noexcept {
        if ((ke.flags & 1U) == 0U) {
            return;
        }
        for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
            w.assign(ch_base + 0, static_cast<int>(ke.kan[k]), 1.0F);
        }
        w.assign(ch_base + 1, to_tile_type(static_cast<int>(ke.t37)), 1.0F);
        if ((ke.flags & 2U) != 0U) {
            w.fill(ch_base + 2, 1.0F);
        }
        if ((ke.flags & 4U) != 0U) {
            w.fill(ch_base + 3, 1.0F);
        }
    };
    const int kl0 = static_cast<int>(sm.kawa_len[0]);
    for (int i = 0; i < 6 && i < kl0; ++i) {
        emit_self_slot(35 + i * 4, sm.kawa[0][i]);
    }
    for (int i = 0; i < 18 && i < kl0; ++i) {
        emit_self_slot(59 + i * 4, sm.kawa[0][kl0 - 1 - i]);
    }
    for (int turn = 0; turn < kl0; ++turn) {
        const KawaEntry& ke = sm.kawa[0][turn];
        if ((ke.flags & 1U) != 0U) {
            const int d = max_kl - 1 - turn;
            const float v = (static_cast<unsigned>(d) < 32U)
                ? exp_lut[d]
                : std::exp(-0.2F * static_cast<float>(d));
            w.assign(131, to_tile_type(static_cast<int>(ke.t37)), v);
        }
    }

    auto emit_opp_slot = [&](int ch_base, const KawaEntry& ke) noexcept {
        if ((ke.flags & 1U) == 0U) {
            return;
        }
        if (ke.cp0 != 0xFFU) {
            w.assign(ch_base + 0, static_cast<int>(ke.cp0), 1.0F);
        }
        if (ke.cp1 != 0xFFU) {
            w.assign(ch_base + 1, static_cast<int>(ke.cp1), 1.0F);
        }
        for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
            w.assign(ch_base + 2, static_cast<int>(ke.kan[k]), 1.0F);
        }
        w.assign(ch_base + 3, to_tile_type(static_cast<int>(ke.t37)), 1.0F);
        if ((ke.flags & 2U) != 0U) {
            w.fill(ch_base + 4, 1.0F);
        }
        if ((ke.flags & 4U) != 0U) {
            w.fill(ch_base + 5, 1.0F);
        }
        if ((ke.flags & 8U) != 0U) {
            w.fill(ch_base + 6, 1.0F);
        }
        if ((ke.flags & 16U) != 0U) {
            w.fill(ch_base + 7, 1.0F);
        }
    };
    for (int rel = 1; rel <= 3; ++rel) {
        const int base_r = 132 + (rel - 1) * 195;
        const int kl = static_cast<int>(sm.kawa_len[rel]);
        for (int i = 0; i < 6 && i < kl; ++i) {
            emit_opp_slot(base_r + i * 8, sm.kawa[rel][i]);
        }
        for (int i = 0; i < 18 && i < kl; ++i) {
            emit_opp_slot(base_r + 48 + i * 8, sm.kawa[rel][kl - 1 - i]);
        }
        for (int turn = 0; turn < kl; ++turn) {
            const KawaEntry& ke = sm.kawa[rel][turn];
            if ((ke.flags & 1U) != 0U) {
                const int d = max_kl - 1 - turn;
                const float v = (static_cast<unsigned>(d) < 32U)
                    ? exp_lut[d]
                    : std::exp(-0.2F * static_cast<float>(d));
                const int f = to_tile_type(static_cast<int>(ke.t37));
                w.assign(base_r + 192, f, v);
                if ((ke.flags & 8U) != 0U) {
                    w.assign(base_r + 193, f, v);
                }
                if ((ke.flags & 16U) != 0U) {
                    w.assign(base_r + 194, f, v);
                }
            }
        }
    }
}

template <typename Writer>
inline void emit_base_obs(
    const State& st,
    const ObsScratch& sm,
    bool at_kan_select,
    Writer& w
) noexcept {
    const ExtractedState& e = sm.ext;
    const bool can_disc = (e.flags & kMfCanDiscard) != 0U;

    for (int f = 0; f < 34; ++f) {
        const int c = swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
        for (int k = 0; k < c && k < 4; ++k) {
            w.assign(k, f, 1.0F);
        }
        w.assign(835, f, static_cast<float>(sm.tiles_seen[f]) * 0.25F);
        if (((e.waits_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            w.assign(860, f, 1.0F);
        }
        if (((e.kan_cand_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            const bool is_kk = ((sm.pon_mask[e.self_seat] >> static_cast<u32>(f)) & 1ULL) != 0ULL;
            w.assign(is_kk ? 886 : 885, f, 1.0F);
        }
        if (can_disc) {
            const bool has_d =
                (((e.discard_cand_aka_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) ||
                (f == 4 && ((e.discard_cand_aka_mask >> 34U) & 1ULL) != 0ULL) ||
                (f == 13 && ((e.discard_cand_aka_mask >> 35U) & 1ULL) != 0ULL) ||
                (f == 22 && ((e.discard_cand_aka_mask >> 36U) & 1ULL) != 0ULL);
            if (has_d) {
                w.assign(874, f, 1.0F);
            }
            if (sm.keep_sh_mask[f] != 0U) {
                w.assign(875, f, 1.0F);
            }
            if (sm.next_sh_mask[f] != 0U) {
                w.assign(876, f, 1.0F);
            }
            if (sm.uncond_tp_mask[f] != 0U) {
                w.assign(877, f, 1.0F);
            }
        }
        for (int rel = 0; rel < 4; ++rel) {
            const int cnt = static_cast<int>(sm.kawa_ov_cnt[rel][f]);
            for (int k = 0; k < cnt && k < 4; ++k) {
                w.assign(723 + rel * 7 + k, f, 1.0F);
            }
            if (((sm.ankan_mask[rel] >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                w.assign(831 + rel, f, 1.0F);
            }
        }
    }

    for (int s = 0; s < 3; ++s) {
        if (((e.hz >> static_cast<u32>(21 + s)) & 1U) != 0U) {
            w.fill(4 + s, 1.0F);
        }
    }
    for (int rel = 0; rel < 4; ++rel) {
        const float sc = static_cast<float>(e.scores_rel[rel]);
        w.fill(7 + 2 * rel, std::fmin(std::fmax(sc, 0.0F), 100000.0F) * 1.0e-5F);
        w.fill(8 + 2 * rel, std::fmin(std::fmax(sc, 0.0F), 30000.0F) / 30000.0F);
        w.fill(718 + rel, std::fmin(static_cast<float>(sm.doras_owned[rel]), 12.0F) / 12.0F);
        for (int s = 0; s < 3; ++s) {
            if (((sm.kawa_ov_aka[rel] >> static_cast<u32>(s)) & 1U) != 0U) {
                w.fill(723 + rel * 7 + 4 + s, 1.0F);
            }
        }
    }
    w.fill(15 + static_cast<int>(e.rank), 1.0F);
    w.fill(19 + static_cast<int>(e.kyoku), 1.0F);
    w.fill(23, std::fmin(static_cast<float>(e.honba), 10.0F) * 0.1F);
    w.fill(24, std::fmin(static_cast<float>(e.kyotaku), 10.0F) * 0.1F);
    const int grand_k =
        (((static_cast<int>(e.bakaze) - 27) > 1) ? 1 : (static_cast<int>(e.bakaze) - 27)) * 4 +
        static_cast<int>(e.kyoku);
    w.fill(27, static_cast<float>(grand_k) / 7.0F);
    w.fill(717, static_cast<float>(e.tiles_left) / 69.0F);
    {
        int d_seen = std::popcount(static_cast<u32>(sm.akas_seen & 7U));
        for (int f = 0; f < 34; ++f) {
            d_seen += static_cast<int>(sm.tiles_seen[f]) * static_cast<int>(sm.dora_f_final[f]);
        }
        const int d_uns = static_cast<int>(e.n_dora_ind) * 4 + 3 - d_seen;
        w.fill(722, std::fmin(std::fmax(static_cast<float>(d_uns), 0.0F), 23.0F) / 23.0F);
    }

    w.assign(25, static_cast<int>(e.bakaze), 1.0F);
    w.assign(26, static_cast<int>(e.jikaze), 1.0F);
    u8 di_cnt[34] = {};
    for (int d = 0; d < static_cast<int>(e.n_dora_ind); ++d) {
        const int t = static_cast<int>(e.dora_ind[d]);
        if (t < 37) {
            const int f = to_tile_type(t);
            const int k = di_cnt[f]++;
            if (k < 4) {
                w.assign(28 + k, f, 1.0F);
            }
            if (t >= 34) {
                w.fill(32 + (t - 34), 1.0F);
            }
        }
    }

    emit_kawa_channels(sm, w);

    for (int rel = 0; rel < 4; ++rel) {
        for (int m = 0; m < static_cast<int>(sm.fuuro_cnt[rel]) && m < 4; ++m) {
            const FuuroSlot& fs = sm.fuuro[rel][m];
            const int cb = 751 + (rel * 4 + m) * 5;
            for (int k = 0; k < static_cast<int>(fs.n_tiles); ++k) {
                int dup = 0;
                for (int prev = 0; prev < k; ++prev) {
                    if (fs.tiles[prev] == fs.tiles[k]) {
                        ++dup;
                    }
                }
                w.assign(cb + dup, static_cast<int>(fs.tiles[k]), 1.0F);
            }
            if (fs.has_aka != 0U) {
                w.fill(cb + 4, 1.0F);
            }
        }
    }

    for (int rel = 1; rel <= 3; ++rel) {
        const int abs_p = (static_cast<int>(e.self_seat) + rel) & 3;
        if (sm.last_ted[rel][0] < 37U) {
            const int t = static_cast<int>(sm.last_ted[rel][0]);
            w.assign(836 + (rel - 1) * 3 + 0, to_tile_type(t), 1.0F);
            if (t >= 34) {
                w.fill(836 + (rel - 1) * 3 + 1, 1.0F);
            }
            if (sm.last_ted[rel][1] != 0U) {
                w.fill(836 + (rel - 1) * 3 + 2, 1.0F);
            }
        }
        if (sm.rii_sute[rel][0] < 37U) {
            const int t = static_cast<int>(sm.rii_sute[rel][0]);
            w.assign(845 + (rel - 1) * 3 + 0, to_tile_type(t), 1.0F);
            if (t >= 34) {
                w.fill(845 + (rel - 1) * 3 + 1, 1.0F);
            }
            if (sm.rii_sute[rel][1] != 0U) {
                w.fill(845 + (rel - 1) * 3 + 2, 1.0F);
            }
        }
        const bool o_acc = st.players.riichi[abs_p];
        const bool o_dec =
            o_acc || st.players.riichi_declared[abs_p] || (sm.riichi_decl_flag[rel] != 0U);
        if (o_dec) {
            w.fill(854 + (rel - 1), 1.0F);
        }
        if (o_acc) {
            w.fill(857 + (rel - 1), 1.0F);
        }
    }

    if ((e.flags2 & kMf2AtFuriten) != 0U) {
        w.fill(861, 1.0F);
    }
    w.fill(862 + ((e.shanten > 6) ? 6 : static_cast<int>(e.shanten)), 1.0F);
    if ((e.flags2 & kMf2RiichiAcc) != 0U) {
        w.fill(869, 1.0F);
    }
    if (at_kan_select) {
        w.fill(870, 1.0F);
    }
    if ((e.flags3 & kMf3CanPass) != 0U && e.last_kawa_tile >= 0) {
        const int lt = static_cast<int>(e.last_kawa_tile);
        const int lf = to_tile_type(lt);
        w.assign(871, lf, 1.0F);
        if (lt >= 34) {
            w.fill(872, 1.0F);
        }
        if (sm.dora_f_final[lf] > 0U) {
            w.fill(873, 1.0F);
        }
    }
    if (can_disc && ((e.flags2 & kMf2RiichiDecl) != 0U)) {
        w.fill(878, 1.0F);
    }
    if ((e.flags & kMfCanRiichi) != 0U) {
        w.fill(879, 1.0F);
    }
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiL) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiLRed)) {
        w.fill(880, 1.0F);
    }
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiM) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiMRed)) {
        w.fill(881, 1.0F);
    }
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiR) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiRRed)) {
        w.fill(882, 1.0F);
    }
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionPon) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionPonRed)) {
        w.fill(883, 1.0F);
    }
    if ((e.flags & kMfCanDaiminkan) != 0U) {
        w.fill(884, 1.0F);
    }
    if ((e.flags & (kMfCanTsumo | kMfCanRon)) != 0U) {
        w.fill(887, 1.0F);
    }
    if ((e.flags & kMfCanRyukyoku) != 0U) {
        w.fill(888, 1.0F);
    }
}

// Pass-4A SP Engine (SWAR 52-yaku, O(1) uradora delta, T <= cur_sh exact pruning, L2/L3 cache).
struct SpMeldInfo {
    u32 meld_chow = 0U;
    u32 meld_pung = 0U;
    u32 meld_flags = 0U;
    u8 meld_hz_triplets = 0U;
    u8 n_kan = 0U;
    u8 n_closed_kan = 0U;
    u8 meld_fu_total = 0U;
    u8 meld_red_fan = 0U;
    u8 meld_dora_fan = 0U;
    u8 mc = 0U;
};

struct alignas(64) SpCandSummary {
    u8 t37 = 0U;
    u8 shanten_down = 0U;
    u8 n_req_tiles = 0U;
    u64 req_face_mask = 0ULL;
    float tp[kMortalMaxSpTurns] = {};
    float wp[kMortalMaxSpTurns] = {};
    float ev[kMortalMaxSpTurns] = {};
};

inline void compute_meld_info(
    const ExtractedState& e,
    const i8* dora34,
    int mc,
    SpMeldInfo& out
) noexcept {
    u32 meld_chow = 0U;
    u32 meld_pung = 0U;
    u32 meld_flags = kMeldConcealed | kMeldHasOutside | kMeldAllGreen;
    u8 hz_trips = 0U;
    int n_kan = 0;
    int n_closed_kan = 0;
    int meld_fu_total = 0;
    int meld_red_fan = 0;
    int meld_dora_fan = 0;

    for (int slot = 0; slot < mc && slot < kMaxMelds; ++slot) {
        if (meld_contains_red(e.melds[slot])) {
            ++meld_red_fan;
        }
    }

    auto add_face = [&](int f, int amt) noexcept {
        meld_dora_fan += amt * static_cast<int>(dora34[f]);
        if (f >= 27) {
            meld_flags |= kMeldHasHonor;
            if (amt >= 3) {
                hz_trips |= static_cast<u8>(1U << static_cast<u32>(f - 27));
            }
            if (f != 32) {
                meld_flags &= ~kMeldAllGreen;
            }
        } else {
            meld_flags |= (kMeldSuited0 << static_cast<u32>(f / 9));
            const int r = f % 9;
            if (r == 0 || r == 8) {
                meld_flags |= kMeldHasTerminal;
            } else {
                meld_flags |= kMeldHasTanyao;
            }
            if (!is_all_green_tile(f)) {
                meld_flags &= ~kMeldAllGreen;
            }
        }
    };

    for (int slot = 0; slot < kMaxMelds; ++slot) {
        const u16 m = e.melds[slot];
        if (meld_is_empty(m)) {
            continue;
        }
        if (!meld_is_closed_kan(m)) {
            meld_flags &= ~kMeldConcealed;
        }
        if (!meld_has_outside(m)) {
            meld_flags &= ~kMeldHasOutside;
        }
        n_kan += meld_is_kan(m) ? 1 : 0;
        n_closed_kan += meld_is_closed_kan(m) ? 1 : 0;
        meld_fu_total += meld_fu(m);
        const int target = meld_target_type(m);
        if (meld_is_chi(m)) {
            const int start = clamp_int(target - mahcu::chi_index(meld_action(m)), 0, 31);
            meld_chow |= 1U << static_cast<u32>(start);
            add_face(start, 1);
            add_face(start + 1, 1);
            add_face(start + 2, 1);
        } else {
            if ((meld_is_pon(m) || meld_is_kan(m)) && target < 27) {
                meld_pung |= 1U << static_cast<u32>(target);
            }
            const int amt = (meld_is_pon(m) ? 3 : 0) + (meld_is_kan(m) ? 4 : 0);
            if (amt > 0) {
                add_face(target, amt);
            }
        }
    }

    out.meld_chow = meld_chow;
    out.meld_pung = meld_pung;
    out.meld_flags = meld_flags;
    out.meld_hz_triplets = hz_trips;
    out.n_kan = static_cast<u8>(n_kan);
    out.n_closed_kan = static_cast<u8>(n_closed_kan);
    out.meld_fu_total = static_cast<u8>(meld_fu_total);
    out.meld_red_fan = static_cast<u8>(meld_red_fan);
    out.meld_dora_fan = static_cast<u8>(meld_dora_fan);
    out.mc = static_cast<u8>(mc);
}

// 100% bit-exact SWAR 52-yaku tsumo scorer matching sp_leaf_yaku_tsumo_hopper in mortal_v4_sp.cu.
inline YakuValue sp_leaf_yaku_tsumo(
    const Tables& tables,
    const SpMeldInfo& mi,
    const ShantenBase6& sb,
    const i8* dora34,
    u32 wm,
    u32 wp,
    u32 ws,
    u32 wz,
    int win_t37,
    int wf,
    int prev_w,
    int seat_w,
    bool assume_r,
    int base_hand_dora,
    int base_red_fan
) noexcept {
    const bool is_hand_concealed = (mi.meld_flags & kMeldConcealed) != 0U;
    const bool meld_outside = (mi.meld_flags & kMeldHasOutside) != 0U;

    const u32 h_ge3 = ((wz & (wz >> 1U)) | (wz >> 2U)) & 0x00049249U;
    const u32 h_eq2 = (~wz & (wz >> 1U) & ~(wz >> 2U)) & 0x00049249U;
    const u32 h_eq3 = (wz & (wz >> 1U) & ~(wz >> 2U)) & 0x00049249U;
    const u32 flat_h_ge3 = mahcu::swar::pack7_step3(h_ge3) | static_cast<u32>(mi.meld_hz_triplets);
    const u32 flat_h_ge2 = mahcu::swar::pack7_step3(((wz >> 1U) | (wz >> 2U)) & 0x00049249U) |
        static_cast<u32>(mi.meld_hz_triplets);

    const int four_winds = std::popcount(flat_h_ge3 & 0x0FU);
    const int three_dragons = std::popcount((flat_h_ge3 >> 4U) & 0x07U);

    const u32 suited_or = wm | wp | ws;
    const bool has_tanyao =
        ((mi.meld_flags & kMeldHasTanyao) != 0U) || ((suited_or & 0x00FFFFF8U) != 0U);
    const bool has_honor = ((mi.meld_flags & kMeldHasHonor) != 0U) || ((wz & 0x001FFFFFU) != 0U);
    const bool suited0 = ((mi.meld_flags & kMeldSuited0) != 0U) || ((wm & 0x07FFFFFFU) != 0U);
    const bool suited1 = ((mi.meld_flags & kMeldSuited1) != 0U) || ((wp & 0x07FFFFFFU) != 0U);
    const bool suited2 = ((mi.meld_flags & kMeldSuited2) != 0U) || ((ws & 0x07FFFFFFU) != 0U);
    const int flush_suits = (suited0 ? 1 : 0) + (suited1 ? 1 : 0) + (suited2 ? 1 : 0);
    const bool is_flush = (flush_suits == 1);
    const bool has_suited = (flush_suits > 0);
    const bool has_outside_in_flatten =
        ((mi.meld_flags & kMeldHasTerminal) != 0U) || ((suited_or & 0x07000007U) != 0U);
    const bool is_all_green = ((mi.meld_flags & kMeldAllGreen) != 0U) &&
        ((wm & 0x07FFFFFFU) == 0U) && ((wp & 0x07FFFFFFU) == 0U) && ((ws & 0x071C7007U) == 0U) &&
        ((wz & 0x001C7FFFU) == 0U);

    const int c_seat = static_cast<int>((wz >> static_cast<u32>(seat_w * 3)) & 7U);
    const int c_prev = static_cast<int>((wz >> static_cast<u32>(prev_w * 3)) & 7U);
    const bool is_pinfu_base = is_hand_concealed && (mi.mc == 0U) && (wf < 27) &&
        ((h_ge3 & 0x00000249U) == 0U) && (c_seat == 0) && (c_prev == 0) &&
        ((wz & 0x001FF000U) == 0U);

    const int concealed_honor_pungs = std::popcount(h_ge3) + static_cast<int>(mi.n_closed_kan);
    const bool seat_pair = (c_seat == 2);
    const bool prev_pair = (c_prev == 2);
    const int wind_pair_fu =
        (seat_w == prev_w && seat_pair) ? 4 : ((seat_pair ? 2 : 0) + (prev_pair ? 2 : 0));
    const bool any_dragon_pair = (h_eq2 & 0x00049000U) != 0U;
    int fu_base = 2 + static_cast<int>(mi.meld_fu_total) + wind_pair_fu +
        (any_dragon_pair ? 2 : 0) + 8 * std::popcount(h_eq3);
    if (wf >= 27 && ((wz >> static_cast<u32>((wf - 27) * 3)) & 7U) == 2U) {
        fu_base += 2;
    }

    const int code0 = sb.code[0] + ((wf < 9) ? pow5(wf) : 0);
    const int code1 = sb.code[1] + ((wf >= 9 && wf < 18) ? pow5(wf - 9) : 0);
    const int code2 = sb.code[2] + ((wf >= 18 && wf < 27) ? pow5(wf - 18) : 0);
    const int wf_suit = (wf < 27) ? (wf / 9) : -1;
    const int wf_pos = (wf < 27) ? (wf - wf_suit * 9) : 0;

    int best_key = -1;
    int best_p_fan = 0;
    bool best_p_has_yaku = false;
    bool best_p_ryan = false;
    int fu_best = 20;
    bool four_pungs = false;
    bool any_nine_gates = false;

    const u32* const y0 = &tables.yaku[static_cast<std::size_t>(code0) * 3U];
    const u32* const y1 = &tables.yaku[static_cast<std::size_t>(code1) * 3U];
    const u32* const y2 = &tables.yaku[static_cast<std::size_t>(code2) * 3U];
    const u32 y0_0 = y0[0];
    const u32 y1_0 = y1[0];
    const u32 y2_0 = y2[0];

    for (int pat = 0; pat < 3; ++pat) {
        const u32 e0 = (pat == 0) ? y0_0 : y0[pat];
        const u32 e1 = (pat == 0) ? y1_0 : y1[pat];
        const u32 e2 = (pat == 0) ? y2_0 : y2[pat];
        if (pat > 0 && e0 == y0_0 && e1 == y1_0 && e2 == y2_0) {
            continue;
        }
        bool ps_pinfu = is_pinfu_base;
        bool ps_outside = meld_outside;
        int ps_dc = 0;
        u32 ps_chow = mi.meld_chow;
        u32 ps_pung = mi.meld_pung;
        int ps_cpung = concealed_honor_pungs;
        bool ps_ng = false;
        int ps_fu = fu_base;

        for (int suit = 0; suit < 3; ++suit) {
            const u32 entry = (suit == 0) ? e0 : ((suit == 1) ? e1 : e2);
            const int head = static_cast<int>(entry & 0xFU);
            const int chow = static_cast<int>((entry >> 4U) & 0x7FU);
            const int pung = static_cast<int>((entry >> 11U) & 0x1FFU);
            const int n_pung = static_cast<int>((entry >> 20U) & 0x7U);
            const int n_dc = static_cast<int>((entry >> 23U) & 0x3U);
            const int out_c = static_cast<int>((entry >> 25U) & 0x1U);
            const int ng_c = static_cast<int>(entry >> 26U);

            const bool in_range = (suit == wf_suit);
            const int open_end = ((chow ^ (chow & 1)) << 2) | (chow ^ (chow & 0x40));
            ps_pinfu = ps_pinfu && (!in_range || (((open_end >> wf_pos) & 1) == 1)) && (pung == 0);
            ps_outside = ps_outside && (out_c == 1);
            ps_dc += n_dc;
            ps_chow |= static_cast<u32>(chow) << static_cast<u32>(9 * suit);
            ps_pung |= static_cast<u32>(pung) << static_cast<u32>(9 * suit);
            ps_cpung += n_pung;
            ps_ng = ps_ng || (ng_c == 1);

            const int outside_pung = pung & 0x101;
            const int n_outside_pung = (outside_pung & 1) + ((outside_pung >> 8) & 1);
            const bool strong = in_range &&
                (((((1 << head) | ((chow & 1) << 2) | (chow & 0x40) | (chow << 1)) >> wf_pos) &
                  1) == 1);
            ps_fu += 4 * n_pung + 4 * n_outside_pung + (strong ? 2 : 0);
        }

        if (ps_pinfu) {
            ps_fu = 0;
        }
        ps_fu += 20;
        if (!is_hand_concealed && ps_fu == 20) {
            ps_fu += 10;
        }

        four_pungs = four_pungs || (ps_cpung == 4);
        any_nine_gates = any_nine_gates || ps_ng;

        int p_fan = 0;
        bool p_has_yaku = false;
        const bool p_ryan = (ps_dc == 2);
        if (ps_pinfu) {
            p_fan += is_hand_concealed ? 1 : 0;
            p_has_yaku = true;
        }
        if (is_hand_concealed && ps_dc == 1) {
            p_fan += 1;
            p_has_yaku = true;
        }
        if (p_ryan) {
            p_fan += is_hand_concealed ? 3 : 0;
            p_has_yaku = true;
        }
        if (ps_outside && has_honor && has_tanyao) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if (ps_outside && !has_honor) {
            p_fan += is_hand_concealed ? 3 : 2;
            p_has_yaku = true;
        }
        if (((ps_chow & 0x49U) == 0x49U) || (((ps_chow >> 9U) & 0x49U) == 0x49U) ||
            (((ps_chow >> 18U) & 0x49U) == 0x49U)) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if ((ps_chow & (ps_chow >> 9U) & (ps_chow >> 18U) & 0xFFU) != 0U) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if ((ps_pung & (ps_pung >> 9U) & (ps_pung >> 18U) & 0x1FFU) != 0U) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (ps_chow == 0U) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (ps_cpung == 3) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (mi.n_kan == 3U) {
            p_fan += 2;
            p_has_yaku = true;
        }

        const int key = p_fan * 200 + ps_fu;
        if (pat == 0 || key > best_key) {
            best_key = key;
            best_p_fan = p_fan;
            best_p_has_yaku = p_has_yaku;
            best_p_ryan = p_ryan;
            fu_best = ps_fu;
        }
    }

    const int rem10 = fu_best % 10;
    if (rem10 != 0) {
        fu_best += 10 - rem10;
    }

    if (!best_p_ryan && mi.mc == 0U) {
        const u32 p_m = (~wm & (wm >> 1U) & ~(wm >> 2U)) & 0x01249249U;
        const u32 p_p = (~wp & (wp >> 1U) & ~(wp >> 2U)) & 0x01249249U;
        const u32 p_s = (~ws & (ws >> 1U) & ~(ws >> 2U)) & 0x01249249U;
        const int hand_pairs =
            std::popcount(p_m | (p_p << 1U) | (p_s << 2U)) + std::popcount(h_eq2);
        if (hand_pairs == 7) {
            best_p_fan = 2;
            best_p_has_yaku = true;
            fu_best = 25;
        }
    }

    if (three_dragons == 3 || four_pungs || !has_suited || is_all_green || !has_tanyao ||
        any_nine_gates || four_winds >= 3 || mi.n_kan == 4U) {
        int ym = 0;
        if (three_dragons == 3) {
            ++ym;
        }
        if (four_pungs) {
            const int wtc = swar_cnt(wm, wp, ws, wz, wf);
            if (wtc >= 3) {
                ++ym;
            }
            if (wtc == 2) {
                ++ym;
            }
        }
        if (!has_suited) {
            ++ym;
        }
        if (is_all_green) {
            ++ym;
        }
        if (!has_tanyao && !has_honor) {
            ++ym;
        }
        if (any_nine_gates) {
            ++ym;
        }
        if (!has_tanyao) {
            const bool all_o = ((wm & 7U) != 0U) && (((wm >> 24U) & 7U) != 0U) &&
                ((wp & 7U) != 0U) && (((wp >> 24U) & 7U) != 0U) && ((ws & 7U) != 0U) &&
                (((ws >> 24U) & 7U) != 0U) &&
                (((wz | (wz >> 1U) | (wz >> 2U)) & 0x00049249U) == 0x00049249U);
            if (all_o) {
                ++ym;
            }
        }
        if (four_winds == 4) {
            ++ym;
        }
        if (four_winds == 3 && ((flat_h_ge2 & 0x0FU) == 0x0FU)) {
            ++ym;
        }
        if (mi.n_kan == 4U) {
            ++ym;
        }
        if (ym > 0) {
            return {true, ym, 0};
        }
    }

    int h_fan = 0;
    bool h_has_yaku = false;
    if (!has_honor && !has_outside_in_flatten) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (is_flush && has_honor) {
        h_fan += is_hand_concealed ? 3 : 2;
        h_has_yaku = true;
    }
    if (is_flush && !has_honor) {
        h_fan += is_hand_concealed ? 6 : 5;
        h_has_yaku = true;
    }
    if (!has_tanyao) {
        h_fan += 2;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x10U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x20U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x40U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (((flat_h_ge2 & 0x70U) == 0x70U) && (three_dragons >= 2)) {
        h_fan += 2;
        h_has_yaku = true;
    }
    if (is_hand_concealed) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (assume_r) {
        h_fan += is_hand_concealed ? 1 : 0;
        h_has_yaku = true;
    }
    if (((flat_h_ge3 >> static_cast<u32>(prev_w)) & 1U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (((flat_h_ge3 >> static_cast<u32>(seat_w)) & 1U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }

    const bool has_yaku = best_p_has_yaku || h_has_yaku;
    const int fan_dora =
        base_hand_dora + static_cast<int>(dora34[wf]) + static_cast<int>(mi.meld_dora_fan);
    const int red_fan = base_red_fan + ((win_t37 >= 34) ? 1 : 0);
    return {has_yaku, best_p_fan + h_fan + fan_dora + red_fan, fu_best};
}

inline u32 insert_drawn_sorted(u32 key, u8 t37) noexcept {
    u8 a0 = static_cast<u8>(key & 0xFFU);
    u8 a1 = static_cast<u8>((key >> 8U) & 0xFFU);
    u8 a2 = static_cast<u8>((key >> 16U) & 0xFFU);
    u8 a3 = t37;
    auto cswap = [](u8& x, u8& y) noexcept {
        if (y < x) {
            const u8 t = x;
            x = y;
            y = t;
        }
    };
    cswap(a2, a3);
    cswap(a1, a2);
    cswap(a0, a1);
    return static_cast<u32>(a0) | (static_cast<u32>(a1) << 8U) | (static_cast<u32>(a2) << 16U) |
        0xFF000000U;
}

inline u32 hash_sp_key(u32 hm, u32 hp, u32 hs, u32 hz, u32 dk, u32 kind_sh) noexcept {
    u32 h = hm * 2654435761U;
    h ^= hp * 2246822519U;
    h = (h << 13U) | (h >> 19U);
    h ^= hs * 3266489917U;
    h ^= hz * 668265263U;
    h = (h << 15U) | (h >> 17U);
    h ^= dk * 374761393U;
    h ^= kind_sh * 1640531527U;
    h ^= (h >> 16U);
    return h;
}

inline bool cand_better(const SpCandSummary& a, const SpCandSummary& b) noexcept {
    if (a.ev[0] != b.ev[0]) {
        return a.ev[0] > b.ev[0];
    }
    if (a.wp[0] != b.wp[0]) {
        return a.wp[0] > b.wp[0];
    }
    if (a.tp[0] != b.tp[0]) {
        return a.tp[0] > b.tp[0];
    }
    if (a.shanten_down != b.shanten_down) {
        return a.shanten_down < b.shanten_down;
    }
    if (a.n_req_tiles != b.n_req_tiles) {
        return a.n_req_tiles > b.n_req_tiles;
    }
    return discard_priority_key(static_cast<int>(a.t37)) >
        discard_priority_key(static_cast<int>(b.t37));
}

inline bool cand_better_ukeire(const SpCandSummary& a, const SpCandSummary& b) noexcept {
    if (a.shanten_down != b.shanten_down) {
        return a.shanten_down < b.shanten_down;
    }
    if (a.n_req_tiles != b.n_req_tiles) {
        return a.n_req_tiles > b.n_req_tiles;
    }
    return discard_priority_key(static_cast<int>(a.t37)) >
        discard_priority_key(static_cast<int>(b.t37));
}

}  // namespace detail

// Thread-local L2/L3-resident SP hash cache: compact 32 B keys (512 KiB for 2^14 slots) +
// sequential bump-allocated float arena reset per hand (keeps active footprint in 1 MiB L2).
struct alignas(64) MortalThreadCache {
    static constexpr int kDefaultCacheBits = 14;

    std::vector<detail::SpCpuCacheKey> keys;
    std::vector<float> val_arena;
    detail::ObsScratch obs_scratch{};
    alignas(64) float sp_not_tsumo_p[124][kMortalMaxSpTurns] = {};
    std::uint32_t mask = 0U;
    std::uint32_t gen = 0U;
    std::uint32_t val_cursor = 0U;
    std::uint32_t val_cap = 0U;

    explicit MortalThreadCache(int cache_bits = kDefaultCacheBits) {
        init(cache_bits);
    }

    MortalThreadCache(const MortalThreadCache&) = delete;
    MortalThreadCache& operator=(const MortalThreadCache&) = delete;
    MortalThreadCache(MortalThreadCache&&) noexcept = default;
    MortalThreadCache& operator=(MortalThreadCache&&) noexcept = default;

    void init(int cache_bits) {
        const int bits = mahcu::clamp_int(cache_bits, 8, 20);
        const std::size_t n = std::size_t{1U} << static_cast<unsigned>(bits);
        keys.assign(n, detail::SpCpuCacheKey{});
        const std::size_t vcap = n * 48U;
        val_arena.resize(vcap);
        mask = static_cast<std::uint32_t>(n - 1U);
        gen = 0U;
        val_cursor = 0U;
        val_cap = static_cast<std::uint32_t>(vcap);
    }

    void bump_gen() noexcept {
        val_cursor = 0U;
        ++gen;
        if (gen >= 0xFFFFFFF0U) {
            std::fill(keys.begin(), keys.end(), detail::SpCpuCacheKey{});
            gen = 1U;
        }
    }

    void prefetch_h(std::uint32_t h0) const noexcept {
        __builtin_prefetch(&keys[h0 & mask & ~3U], 0, 1);
    }

    HYDRA3_MORTAL_ALWAYS_INLINE const float* lookup_ptr_h(
        std::uint32_t h0,
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh
    ) const noexcept {
        const std::uint32_t base = h0 & mask & ~3U;
        const std::uint32_t g = gen;
        const detail::SpCpuCacheKey* const kptr = keys.data();
        const std::uint32_t m = mask;
        for (std::uint32_t probe = 0U; probe < 8U; ++probe) {
            const detail::SpCpuCacheKey& k = kptr[(base + probe) & m];
            if (k.gen != g) {
                return nullptr;
            }
            if (k.hm == hm &&
                ((k.hp ^ hp) | (k.hs ^ hs) | (k.hz ^ hz) | (k.drawn_key ^ dk) |
                 (k.kind_sh ^ kind_sh)) == 0U) {
                return val_arena.data() + k.val_off;
            }
        }
        return nullptr;
    }

    HYDRA3_MORTAL_ALWAYS_INLINE bool lookup_h(
        std::uint32_t h0,
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh,
        int sh,
        int t_min,
        int T,
        float* out_tp,
        float* out_wp,
        float* out_ev
    ) const noexcept {
        const float* src = lookup_ptr_h(h0, hm, hp, hs, hz, dk, kind_sh);
        if (src == nullptr) {
            return false;
        }
        const int len = T - t_min;
        if (len > 0) {
            if (sh > 0) {
                const float* s_wp = src + len;
                const float* s_ev = s_wp + len;
                for (int i = 0; i < len; ++i) {
                    out_tp[t_min + i] = src[i];
                    out_wp[t_min + i] = s_wp[i];
                    out_ev[t_min + i] = s_ev[i];
                }
            } else {
                const float* s_ev = src + len;
                for (int i = 0; i < len; ++i) {
                    out_wp[t_min + i] = src[i];
                    out_ev[t_min + i] = s_ev[i];
                }
            }
        }
        return true;
    }

    bool lookup(
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh,
        int sh,
        int t_min,
        int T,
        float* out_tp,
        float* out_wp,
        float* out_ev
    ) const noexcept {
        const std::uint32_t h0 = detail::hash_sp_key(hm, hp, hs, hz, dk, kind_sh);
        return lookup_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
    }

    void store_h(
        std::uint32_t h0,
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh,
        int sh,
        int t_min,
        int T,
        const float* in_tp,
        const float* in_wp,
        const float* in_ev
    ) noexcept {
        const int len = T - t_min;
        const std::uint32_t need =
            (len > 0) ? static_cast<std::uint32_t>(len * ((sh > 0) ? 3 : 2)) : 0U;
        if (val_cursor + need > val_cap) {
            return;
        }
        const std::uint32_t base = h0 & mask & ~3U;
        const std::uint32_t g = gen;
        const std::uint32_t m = mask;
        detail::SpCpuCacheKey* const kptr = keys.data();
        std::uint32_t dst_idx = (base + (h0 & 3U)) & m;
        for (std::uint32_t probe = 0U; probe < 8U; ++probe) {
            const std::uint32_t idx = (base + probe) & m;
            const detail::SpCpuCacheKey& k = kptr[idx];
            if (k.gen != g) {
                dst_idx = idx;
                break;
            }
            if (k.hm == hm &&
                ((k.hp ^ hp) | (k.hs ^ hs) | (k.hz ^ hz) | (k.drawn_key ^ dk) |
                 (k.kind_sh ^ kind_sh)) == 0U) {
                return;
            }
        }
        const std::uint32_t off = val_cursor;
        val_cursor = off + need;
        detail::SpCpuCacheKey& dk_slot = kptr[dst_idx];
        dk_slot.gen = g;
        dk_slot.val_off = off;
        dk_slot.hm = hm;
        dk_slot.hp = hp;
        dk_slot.hs = hs;
        dk_slot.hz = hz;
        dk_slot.drawn_key = dk;
        dk_slot.kind_sh = kind_sh;
        if (len > 0) {
            float* dst = val_arena.data() + off;
            if (sh > 0) {
                float* d_wp = dst + len;
                float* d_ev = d_wp + len;
                for (int i = 0; i < len; ++i) {
                    dst[i] = in_tp[t_min + i];
                    d_wp[i] = in_wp[t_min + i];
                    d_ev[i] = in_ev[t_min + i];
                }
            } else {
                float* d_ev = dst + len;
                for (int i = 0; i < len; ++i) {
                    dst[i] = in_wp[t_min + i];
                    d_ev[i] = in_ev[t_min + i];
                }
            }
        }
    }

    void store(
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh,
        int sh,
        int t_min,
        int T,
        const float* in_tp,
        const float* in_wp,
        const float* in_ev
    ) noexcept {
        const std::uint32_t h0 = detail::hash_sp_key(hm, hp, hs, hz, dk, kind_sh);
        store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, in_tp, in_wp, in_ev);
    }
};

namespace detail {

struct SpTurnOut {
    float tp[kMortalMaxSpTurns] = {};
    float wp[kMortalMaxSpTurns] = {};
    float ev[kMortalMaxSpTurns] = {};
};

struct SpHandKey {
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    u32 dk = 0U;
    u32 h0 = 0U;
};

struct SpParentStep {
    const ShantenBase6* parent_sb = nullptr;
    int changed_f = -1;
    int changed_old_c = 0;
    int changed_delta = 0;
    u32 changed_row_w = 0U;
};

struct SpCpuCtx {
    const ExtractedState* e = nullptr;
    const Tables* tables = nullptr;
    MortalThreadCache* cache = nullptr;
    SpMeldInfo meld_info{};
    const float (*tsumo_p)[kMortalMaxSpTurns] = nullptr;
    float (*not_tsumo_p)[kMortalMaxSpTurns] = nullptr;
    u64 not_tsumo_ready[2] = {0ULL, 0ULL};
    u64 root_rmask = 0ULL;
    int root_rcnt = 0;
    u8* cur_wall = nullptr;
    const i8* dora34 = nullptr;
    u8 cur_aka_wall = 0U;
    int n_left = 0;
    int T = 0;
    int root_sh = 0;
    int len_div3 = 0;
    int prev_w = 0;
    int seat_w = 0;
    bool calc_haitei = false;
    bool assume_riichi = false;
    bool calc_w_riichi = false;
    bool is_oya = false;
    bool use_cache = false;
};

// Bit-exact lazy row generator for not_tsumo_p[sreq_c][0..T-1] (eliminates ~90% of FP divisions).
inline const float* get_not_tsumo_row(SpCpuCtx& ctx, int sreq_c) noexcept {
    const int wi = sreq_c >> 6;
    const u64 bit = 1ULL << static_cast<u32>(sreq_c & 63);
    float* row = ctx.not_tsumo_p[sreq_c];
    if ((ctx.not_tsumo_ready[wi] & bit) == 0ULL) {
        ctx.not_tsumo_ready[wi] |= bit;
        float acc = 1.0F;
        row[0] = 1.0F;
        const int n_left = ctx.n_left;
        const int T = ctx.T;
        for (int j = 0; j + 1 < T; ++j) {
            const int num = n_left - sreq_c - j;
            const int den = n_left - j;
            if (num > 0 && den > 0) {
                acc *= static_cast<float>(num) / static_cast<float>(den);
                row[j + 1] = acc;
            } else {
                acc = 0.0F;
                row[j + 1] = 0.0F;
            }
        }
    }
    return row;
}

struct LeafUraBase {
    int hand_dora = 0;
    int red_fan = 0;
    int tot_w = 0;
    int n1 = 0;
    int n2 = 0;
    int n3 = 0;
    int n4 = 0;
};

inline bool compute_leaf_scores(
    const SpCpuCtx& ctx,
    const ShantenBase6& sb,
    const LeafUraBase& ub,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int win_t37,
    float out_sc4[4]
) noexcept {
    const int wf = to_tile_type(win_t37);
    const int c_old = swar_cnt(hm, hp, hs, hz, wf);
    u32 wm = hm;
    u32 wp = hp;
    u32 ws = hs;
    u32 wz = hz;
    swar_add_t37(wm, wp, ws, wz, win_t37);

    const YakuValue yv = sp_leaf_yaku_tsumo(
        *ctx.tables,
        ctx.meld_info,
        sb,
        ctx.dora34,
        wm,
        wp,
        ws,
        wz,
        win_t37,
        wf,
        ctx.prev_w,
        ctx.seat_w,
        ctx.assume_riichi,
        ub.hand_dora,
        ub.red_fan
    );
    if (!yv.has_yaku) {
        return false;
    }
    if (yv.fu == 0) {
        const float ypts =
            static_cast<float>((ctx.is_oya ? 48000 : 32000) * ((yv.fan > 0) ? yv.fan : 1));
        out_sc4[0] = ypts;
        out_sc4[1] = ypts;
        out_sc4[2] = ypts;
        out_sc4[3] = ypts;
        return true;
    }

    const int fu = yv.fu;
    const int han = yv.fan;
    const int fu_idx = (fu == 25) ? 15 : ((fu >= 20 && fu <= 160) ? (((fu - 20) * 205) >> 11) : -1);

    if (ctx.assume_riichi && ctx.e->n_dora_ind == 1U) {
        const int dec_wf = (ctx.cur_wall[wf] > 0U) ? 1 : 0;
        const int tot_w = ub.tot_w - dec_wf;
        int n_arr[5] = {0, ub.n1, ub.n2, ub.n3, ub.n4};
        const int wc_pf = static_cast<int>(ctx.cur_wall[dora_prev(wf)]);
        if (c_old >= 1 && c_old <= 4) {
            n_arr[c_old] -= wc_pf;
        }
        const int c_new = c_old + 1;
        if (c_new >= 1 && c_new <= 4) {
            n_arr[c_new] += wc_pf;
        }
        if (dec_wf != 0) {
            const int c_nxt = swar_cnt(hm, hp, hs, hz, dora_next(wf));
            if (c_nxt >= 1 && c_nxt <= 4) {
                --n_arr[c_nxt];
            }
        }
        const int n1 = n_arr[1];
        const int n2 = n_arr[2];
        const int n3 = n_arr[3];
        const int n4 = n_arr[4];
        const int sum_ind = n1 + n2 + n3 + n4;
        const int n0 = (tot_w > sum_ind) ? (tot_w - sum_ind) : 0;
        const float inv_w = (tot_w > 0) ? (1.0F / static_cast<float>(tot_w)) : 0.0F;
        const float p0 = static_cast<float>(n0) * inv_w;
        const float p1 = static_cast<float>(n1) * inv_w;
        const float p2 = static_cast<float>(n2) * inv_w;
        const float p3 = static_cast<float>(n3) * inv_w;
        const float p4 = static_cast<float>(n4) * inv_w;
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            if (n0 > 0) {
                ev += p0 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i);
            }
            if (n1 > 0) {
                ev += p1 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + 1);
            }
            if (n2 > 0) {
                ev += p2 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + 2);
            }
            if (n3 > 0) {
                ev += p3 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + 3);
            }
            if (n4 > 0) {
                ev += p4 * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + 4);
            }
            out_sc4[i] = ev;
        }
    } else if (ctx.assume_riichi && ctx.e->n_dora_ind > 1U) {
        const int row = (ctx.e->n_dora_ind <= 5U) ? (static_cast<int>(ctx.e->n_dora_ind) - 1) : 4;
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            for (int j = 0; j < 13; ++j) {
                const float p = kUradoraProb[row][j];
                if (p > 0.0F) {
                    ev += p * tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i + j);
                }
            }
            out_sc4[i] = ev;
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            out_sc4[i] = tsumo_pts_fast(ctx.is_oya, fu_idx, fu, han + i);
        }
    }
    return true;
}

inline void sp_eval_discard_miss(
    SpCpuCtx& ctx,
    const SpHandKey& hk,
    int sh,
    int depth,
    SpTurnOut& out,
    const SpParentStep* pstep
) noexcept;

inline void sp_eval_draw_miss(
    SpCpuCtx& ctx,
    const SpHandKey& hk,
    int sh,
    int depth,
    SpTurnOut& out,
    const SpParentStep* pstep
) noexcept;

HYDRA3_MORTAL_ALWAYS_INLINE void sp_push_draw_item(
    u8 cur_aka_wall,
    int f,
    int c,
    int w_cnt,
    u32 new_w,
    u64& rmask,
    int& sum_req,
    u8* item_t37,
    u8* item_cnt,
    u8* item_old_c,
    u32* item_row_w,
    int& n_items
) noexcept {
    rmask |= (1ULL << static_cast<u32>(f));
    sum_req += w_cnt;
    const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
    if (suit5 >= 0 && ((cur_aka_wall >> static_cast<u32>(suit5)) & 1U) != 0U) {
        if (w_cnt >= 2) {
            item_t37[n_items] = static_cast<u8>(f);
            item_cnt[n_items] = static_cast<u8>(w_cnt - 1);
            item_old_c[n_items] = static_cast<u8>(c);
            item_row_w[n_items] = new_w;
            ++n_items;
        }
        item_t37[n_items] = static_cast<u8>(34 + suit5);
        item_cnt[n_items] = 1U;
        item_old_c[n_items] = static_cast<u8>(c);
        item_row_w[n_items] = new_w;
        ++n_items;
    } else {
        item_t37[n_items] = static_cast<u8>(f);
        item_cnt[n_items] = static_cast<u8>(w_cnt);
        item_old_c[n_items] = static_cast<u8>(c);
        item_row_w[n_items] = new_w;
        ++n_items;
    }
}

inline void sp_eval_draw_leaf(
    SpCpuCtx& ctx,
    const ShantenBase6& sb,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    const u8* item_t37,
    const u8* item_cnt,
    int n_items,
    int sum_req,
    int t_min,
    float out_wp[kMortalMaxSpTurns],
    float out_ev[kMortalMaxSpTurns]
) noexcept {
    const int T = ctx.T;
    for (int t = t_min; t < T; ++t) {
        out_wp[t] = 0.0F;
        out_ev[t] = 0.0F;
    }
    if (n_items <= 0) {
        return;
    }

    const bool ar = ctx.assume_riichi;
    const bool wr = ctx.calc_w_riichi;
    const bool ht = ctx.calc_haitei;
    const bool do_ura1 = ar && (ctx.e->n_dora_ind == 1U);

    LeafUraBase ub{};
    const u32 suit_words[4] = {
        hm & 0x07FFFFFFU,
        hp & 0x07FFFFFFU,
        hs & 0x07FFFFFFU,
        hz & 0x001FFFFFU,
    };
    int n_arr[5] = {};
    constexpr u32 kSuitLsb = 0x01249249U;
    for (int s = 0; s < 4; ++s) {
        const u32 w = suit_words[s];
        const int base_f = s * 9;
        u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
        while (nz != 0U) {
            const u32 bit = static_cast<u32>(std::countr_zero(nz));
            nz &= (nz - 1U);
            const int r = static_cast<int>((bit * 11U) >> 5U);
            const int c = static_cast<int>((w >> bit) & 7U);
            const int cur_f = base_f + r;
            ub.hand_dora += c * static_cast<int>(ctx.dora34[cur_f]);
            if (do_ura1 && c <= 4) {
                n_arr[c] += static_cast<int>(ctx.cur_wall[dora_prev(cur_f)]);
            }
        }
    }
    if (do_ura1) {
        ub.n1 = n_arr[1];
        ub.n2 = n_arr[2];
        ub.n3 = n_arr[3];
        ub.n4 = n_arr[4];
        ub.tot_w = ctx.n_left - ctx.root_sh;
    }
    ub.red_fan = static_cast<int>((hz >> 21U) & 1U) + static_cast<int>((hz >> 22U) & 1U) +
        static_cast<int>((hz >> 23U) & 1U) + static_cast<int>(ctx.meld_info.meld_red_fan);

    const int sreq_c = (sum_req < 124) ? sum_req : 123;
    const float* m_row = get_not_tsumo_row(ctx, sreq_c);
    float tot_w[kMortalMaxSpTurns] = {};
    float tot_ev[kMortalMaxSpTurns] = {};
    float tot_ipp[kMortalMaxSpTurns] = {};
    float tot_wr_s0 = 0.0F;
    float tot_wr_d0 = 0.0F;

    for (int i = 0; i < n_items; ++i) {
        float sc[4] = {};
        if (!compute_leaf_scores(ctx, sb, ub, hm, hp, hs, hz, static_cast<int>(item_t37[i]), sc)) {
            continue;
        }
        const float* tp_row = ctx.tsumo_p[static_cast<int>(item_cnt[i]) - 1];
        for (int t = t_min; t < T; ++t) {
            const float m = m_row[t];
            if (m <= 0.0F) {
                break;
            }
            const float w = tp_row[t] * m;
            const int ht_l = (ht && t == T - 1) ? 1 : 0;
            tot_w[t] += w;
            tot_ev[t] += w * sc[ht_l];
            if (ar && wr && t_min == 0) {
                tot_wr_s0 += w * sc[1 + ht_l];
                if (t == 0) {
                    tot_wr_d0 += w * (sc[2 + ht_l] - sc[1 + ht_l]);
                } else {
                    tot_ipp[t] += w * (sc[1 + ht_l] - sc[ht_l]);
                }
            } else if (ar) {
                tot_ipp[t] += w * (sc[1 + ht_l] - sc[ht_l]);
            }
        }
    }

    float s_wp = 0.0F;
    float s_ev = 0.0F;
    for (int t = T - 1; t >= t_min; --t) {
        s_wp += tot_w[t];
        s_ev += tot_ev[t];
        const float m = m_row[t];
        if (m > 0.0F) {
            const float inv_m = 1.0F / m;
            out_wp[t] = s_wp * inv_m;
            if (ar && wr && t == 0) {
                out_ev[0] = (tot_wr_s0 + tot_wr_d0) * inv_m;
            } else if (ar) {
                out_ev[t] = (s_ev + tot_ipp[t]) * inv_m;
            } else {
                out_ev[t] = s_ev * inv_m;
            }
        }
    }
}

inline void sp_eval_draw_miss(
    SpCpuCtx& ctx,
    const SpHandKey& hk,
    int sh,
    int depth,
    SpTurnOut& out,
    const SpParentStep* pstep
) noexcept {
    const u32 hm = hk.hm;
    const u32 hp = hk.hp;
    const u32 hs = hk.hs;
    const u32 hz = hk.hz;
    const u32 dk = hk.dk;
    const u32 h0 = hk.h0;
    const int T = ctx.T;
    const int t_min = ctx.root_sh - sh;
    const u32 kind_sh = static_cast<u32>(sh);
    const bool do_cache = ctx.use_cache && (depth >= 2);
    float* const out_tp = out.tp;
    float* const out_wp = out.wp;
    float* const out_ev = out.ev;

    ShantenBase6 sb;
    const u32 hand_words[4] = {hm, hp, hs, hz};
    const int target_sh = sh - 1;
    u8 item_t37[37];
    u8 item_cnt[37];
    u8 item_old_c[37];
    u32 item_row_w[37];
    int n_items = 0;
    int sum_req = 0;
    u64 rmask = 0ULL;

    if (sh == 0) {
        if (pstep != nullptr) {
            shanten_base_step_header_from_parent(
                *pstep->parent_sb,
                pstep->changed_f,
                pstep->changed_old_c,
                pstep->changed_delta,
                pstep->changed_row_w,
                ctx.len_div3,
                sb
            );
        } else {
            shanten_base_init_header(*ctx.tables, hm, hp, hs, hz, ctx.len_div3, sb);
        }

        const u32 c0 = hm >> 27U;
        const u32 c1 = hp >> 27U;
        const u32 c2 = hs >> 27U;
        const u32 c3 = swar_honor_sum(hz);
        if (c0 + c1 + c2 + c3 == static_cast<u32>(3 * ctx.len_div3 + 1)) {
            u32 std_win_suit_mask = 0U;
            u32 win_zero_mask[4] = {};
            const u32 k_arr[4] = {c0 / 3U, c1 / 3U, c2 / 3U, c3 / 3U};
            const u32 m0 = c0 - 3U * k_arr[0];
            const u32 m1 = c1 - 3U * k_arr[1];
            const u32 m2 = c2 - 3U * k_arr[2];
            const u32 m3 = c3 - 3U * k_arr[3];
            const u32 mask1 = ((m0 == 1U) ? 1U : 0U) | ((m1 == 1U) ? 2U : 0U) |
                ((m2 == 1U) ? 4U : 0U) | ((m3 == 1U) ? 8U : 0U);
            const u32 mask2 = ((m0 == 2U) ? 1U : 0U) | ((m1 == 2U) ? 2U : 0U) |
                ((m2 == 2U) ? 4U : 0U) | ((m3 == 2U) ? 8U : 0U);
            const int n1 = std::popcount(mask1);
            const int n2 = std::popcount(mask2);
            if (n1 == 1 && n2 == 0) {
                const int s1 = std::countr_zero(mask1);
                bool others_ok = true;
                for (int g = 0; g < 4; ++g) {
                    if (g != s1 && !sh_d0_is_zero(sb.row_w[g], k_arr[g])) {
                        others_ok = false;
                        break;
                    }
                }
                if (others_ok) {
                    std_win_suit_mask = mask1;
                    win_zero_mask[s1] = ((1U << (2U * (k_arr[s1] + 1U))) - 1U) << 8U;
                }
            } else if (n1 == 0 && n2 == 2) {
                const int sA = std::countr_zero(mask2);
                const int sB = std::countr_zero(mask2 & (mask2 - 1U));
                bool zeros_ok = true;
                for (int g = 0; g < 4; ++g) {
                    if (g != sA && g != sB && !sh_d0_is_zero(sb.row_w[g], k_arr[g])) {
                        zeros_ok = false;
                        break;
                    }
                }
                if (zeros_ok) {
                    if (sh_d1_is_zero(sb.row_w[sB], k_arr[sB])) {
                        std_win_suit_mask |= (1U << static_cast<u32>(sA));
                        win_zero_mask[sA] = (1U << (2U * (k_arr[sA] + 1U))) - 1U;
                    }
                    if (sh_d1_is_zero(sb.row_w[sA], k_arr[sA])) {
                        std_win_suit_mask |= (1U << static_cast<u32>(sB));
                        win_zero_mask[sB] = (1U << (2U * (k_arr[sB] + 1U))) - 1U;
                    }
                }
            }

            u32 sp_suit_bits[4] = {0U, 0U, 0U, 0U};
            if (ctx.len_div3 == 4) {
                if (sb.base_pairs == 6U && sb.base_kinds >= 7U) {
                    constexpr u32 kSuitLsb = 0x01249249U;
                    constexpr u32 kHonorLsb = 0x00049249U;
                    for (int s = 0; s < 4; ++s) {
                        const u32 w = hand_words[s];
                        const u32 eq1 =
                            (w & ~(w >> 1U) & ~(w >> 2U)) & ((s < 3) ? kSuitLsb : kHonorLsb);
                        if (eq1 != 0U) {
                            sp_suit_bits[s] |= (s < 3) ? mahcu::swar::pack9_step3(eq1)
                                                       : mahcu::swar::pack7_step3(eq1);
                        }
                    }
                }
                if (sb.base_okinds == 13U) {
                    sp_suit_bits[0] |= 0x101U;
                    sp_suit_bits[1] |= 0x101U;
                    sp_suit_bits[2] |= 0x101U;
                    sp_suit_bits[3] |= 0x7FU;
                } else if (sb.base_okinds == 12U && sb.base_opairs > 0U) {
                    for (int s = 0; s < 3; ++s) {
                        if ((hand_words[s] & 7U) == 0U) {
                            sp_suit_bits[s] |= 1U;
                        }
                        if (((hand_words[s] >> 24U) & 7U) == 0U) {
                            sp_suit_bits[s] |= 0x100U;
                        }
                    }
                    const u32 hnz = (hz | (hz >> 1U) | (hz >> 2U)) & 0x00049249U;
                    sp_suit_bits[3] |= (~mahcu::swar::pack7_step3(hnz)) & 0x7FU;
                }
            }

            u8 cand_f[34];
            u8 cand_c[34];
            u8 cand_wcnt[34];
            u8 cand_suit[34];
            u8 cand_forced[34];
            int cand_code[34];
            int n_cand = 0;

            for (int s = 0; s < 4; ++s) {
                const bool do_std = ((std_win_suit_mask >> static_cast<u32>(s)) & 1U) != 0U;
                const u32 sp_b = sp_suit_bits[s];
                if (!do_std && sp_b == 0U) {
                    continue;
                }
                const u32 w = hand_words[s];
                const int base_f = s * 9;
                const int base_code = sb.code[s];
                u32 std_b = 0U;
                if (do_std) {
                    if (s < 3) {
                        constexpr u32 kSuitLsb = 0x01249249U;
                        const u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
                        const u32 act = (nz | (nz << 3U) | (nz >> 3U)) & kSuitLsb;
                        std_b = mahcu::swar::pack9_step3(act);
                    } else {
                        constexpr u32 kHonorLsb = 0x00049249U;
                        const u32 act = (w ^ (w >> 1U)) & kHonorLsb;
                        std_b = mahcu::swar::pack7_step3(act);
                    }
                }
                u32 comb = std_b | sp_b;
                while (comb != 0U) {
                    const int r = std::countr_zero(comb);
                    comb &= (comb - 1U);
                    const int c = static_cast<int>((w >> static_cast<u32>(r * 3)) & 7U);
                    const int f = base_f + r;
                    const int w_cnt = static_cast<int>(ctx.cur_wall[f]);
                    if (w_cnt <= 0 || c >= 4) {
                        continue;
                    }
                    const bool forced = ((sp_b >> static_cast<u32>(r)) & 1U) != 0U;
                    cand_f[n_cand] = static_cast<u8>(f);
                    cand_c[n_cand] = static_cast<u8>(c);
                    cand_wcnt[n_cand] = static_cast<u8>(w_cnt);
                    cand_suit[n_cand] = static_cast<u8>(s);
                    cand_forced[n_cand] = forced ? 1U : 0U;
                    if (!forced) {
                        const int new_code =
                            base_code + kFaceGroupDelta[static_cast<std::size_t>(f)];
                        cand_code[n_cand] = new_code;
                        __builtin_prefetch(&ctx.tables->shanten[new_code], 0, 1);
                    } else {
                        cand_code[n_cand] = 0;
                    }
                    ++n_cand;
                }
            }
            for (int i = 0; i < n_cand; ++i) {
                if (cand_forced[i] != 0U) {
                    sp_push_draw_item(
                        ctx.cur_aka_wall,
                        static_cast<int>(cand_f[i]),
                        static_cast<int>(cand_c[i]),
                        static_cast<int>(cand_wcnt[i]),
                        0U,
                        rmask,
                        sum_req,
                        item_t37,
                        item_cnt,
                        item_old_c,
                        item_row_w,
                        n_items
                    );
                } else {
                    const u32 new_w = ctx.tables->shanten[cand_code[i]];
                    if ((new_w & win_zero_mask[cand_suit[i]]) != 0U) {
                        continue;
                    }
                    sp_push_draw_item(
                        ctx.cur_aka_wall,
                        static_cast<int>(cand_f[i]),
                        static_cast<int>(cand_c[i]),
                        static_cast<int>(cand_wcnt[i]),
                        new_w,
                        rmask,
                        sum_req,
                        item_t37,
                        item_cnt,
                        item_old_c,
                        item_row_w,
                        n_items
                    );
                }
            }
        } else {
            shanten_base_finish_excl_from_words(sb);
            for (int f = 0; f < 34; ++f) {
                const int w_cnt = static_cast<int>(ctx.cur_wall[f]);
                const int c = swar_cnt(hm, hp, hs, hz, f);
                if (w_cnt <= 0 || c >= 4) {
                    continue;
                }
                const auto fu = static_cast<std::size_t>(f);
                const int s = static_cast<int>(kFaceSuit[fu]);
                const u32 new_w = ctx.tables->shanten[sb.code[s] + kFaceGroupDelta[fu]];
                if (shanten_inc_1tile_from_word(sb, f, c, 1, ctx.len_div3, new_w) == -1) {
                    sp_push_draw_item(
                        ctx.cur_aka_wall,
                        f,
                        c,
                        w_cnt,
                        new_w,
                        rmask,
                        sum_req,
                        item_t37,
                        item_cnt,
                        item_old_c,
                        item_row_w,
                        n_items
                    );
                }
            }
        }

        if (depth == 0) {
            ctx.root_rmask = rmask;
            ctx.root_rcnt = sum_req;
        }
        sp_eval_draw_leaf(
            ctx,
            sb,
            hm,
            hp,
            hs,
            hz,
            item_t37,
            item_cnt,
            n_items,
            sum_req,
            t_min,
            out_wp,
            out_ev
        );
        if (do_cache) {
            ctx.cache
                ->store_h(h0, hm, hp, hs, hz, dk, kind_sh, 0, t_min, T, out_tp, out_wp, out_ev);
        }
        return;
    }

    if (pstep != nullptr) {
        shanten_base_step_from_parent(
            *pstep->parent_sb,
            pstep->changed_f,
            pstep->changed_old_c,
            pstep->changed_delta,
            pstep->changed_row_w,
            ctx.len_div3,
            sb
        );
    } else {
        shanten_base_init(*ctx.tables, hm, hp, hs, hz, ctx.len_div3, sb);
    }

    const int base_chiitoi = (ctx.len_div3 == 4)
        ? (6 - static_cast<int>(sb.base_pairs) +
           ((sb.base_kinds < 7U) ? (7 - static_cast<int>(sb.base_kinds)) : 0))
        : 99;
    const int base_kokushi = (ctx.len_div3 == 4)
        ? (13 - static_cast<int>(sb.base_okinds) - ((sb.base_opairs > 0U) ? 1 : 0))
        : 99;
    const bool may_chiitoi = (base_chiitoi == sh);
    const bool may_kokushi = (base_kokushi == sh);
    const bool can_chiitoi_c0 = may_chiitoi && (sb.base_kinds < 7U);
    const bool can_kokushi_c0 = may_kokushi;
    const bool std_possible =
        (!may_chiitoi && !may_kokushi) || (shanten_std_from_sb_halves(sb) <= sh);

    u8 cand_f[34];
    u8 cand_c[34];
    u8 cand_wcnt[34];
    u8 cand_forced[34];
    int cand_code[34];
    int suit_end[4];
    int n_cand = 0;

#if HYDRA3_MORTAL_SIMD_X86
    const __m128i target_v = _mm_set1_epi8(static_cast<char>(target_sh + 1));
    const __m128i ones_v = _mm_set1_epi8(1);
#else
    const int target_v = target_sh + 1;
#endif

    // A closed quad (c == 4) blocks pairing/melding the 4th copy under the 4-copy cap,
    // so any isolated c == 0 face in any suit can improve standard shanten (e.g. tanki proto-pair).
    const bool has_quad = ((((hm | hp | hs) & 0x04924924U) | (hz & 0x00124924U)) != 0U);

    for (int s = 0; s < 4; ++s) {
        const u32 w = hand_words[s];
        const int base_f = s * 9;
        const int base_code = sb.code[s];
        bool std_suit_ok = std_possible;
        bool tight_no_2 = false;
#if HYDRA3_MORTAL_SIMD_X86
        if (std_suit_ok) {
            const __m128i cur_s = unpack_sh_row_sse(sb.row_w[s]);
            const __m128i d_lb = _mm_subs_epu8(cur_s, ones_v);
            if (!combine_sh_dp_le_sse(d_lb, sb.excl_comb[s], target_v)) {
                std_suit_ok = false;
            } else if (s < 3 && !has_quad) {
#if defined(__SSE4_1__)
                const __m128i d_ge2 =
                    _mm_blendv_epi8(_mm_set1_epi8(127), d_lb, _mm_cmpgt_epi8(cur_s, ones_v));
                tight_no_2 = !combine_sh_dp_le_sse(d_ge2, sb.excl_comb[s], target_v);
#endif
            }
        }
#endif
        if (!std_suit_ok && !may_chiitoi && !may_kokushi) {
            suit_end[s] = n_cand;
            continue;
        }
        u32 active = 0U;
        if (s < 3) {
            constexpr u32 kSuitLsb = 0x01249249U;
            if (can_chiitoi_c0) {
                active = kSuitLsb;
            } else {
                if (std_suit_ok) {
                    if (has_quad) {
                        active = kSuitLsb;
                    } else {
                        const u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
                        active = tight_no_2
                            ? ((nz | (nz << 3U) | (nz >> 3U)) & kSuitLsb)
                            : ((nz | (nz << 3U) | (nz << 6U) | (nz >> 3U) | (nz >> 6U)) & kSuitLsb);
                    }
                }
                if (may_chiitoi) {
                    active |= (w & ~(w >> 1U) & ~(w >> 2U)) & kSuitLsb;
                }
                if (can_kokushi_c0) {
                    active |= 0x01000001U;
                }
            }
        } else {
            constexpr u32 kHonorLsb = 0x00049249U;
            if (can_chiitoi_c0 || can_kokushi_c0 || (std_suit_ok && has_quad)) {
                active = kHonorLsb;
            } else if (std_suit_ok) {
                active = (w ^ (w >> 1U)) & kHonorLsb;
            } else if (may_chiitoi) {
                active = (w & ~(w >> 1U) & ~(w >> 2U)) & kHonorLsb;
            }
        }
        while (active != 0U) {
            const u32 bit = static_cast<u32>(std::countr_zero(active));
            active &= (active - 1U);
            const int r = static_cast<int>((bit * 11U) >> 5U);
            const int c = static_cast<int>((w >> bit) & 7U);
            const int f = base_f + r;
            const int w_cnt = static_cast<int>(ctx.cur_wall[f]);
            if (w_cnt <= 0 || c >= 4) {
                continue;
            }
            bool forced = false;
            if (may_chiitoi && (c == 1 || (c == 0 && can_chiitoi_c0))) {
                forced = true;
            } else if (
                may_kokushi && kFaceIsOrphan[static_cast<std::size_t>(f)] != 0U &&
                (c == 0 || (c == 1 && sb.base_opairs == 0U))
            ) {
                forced = true;
            }
            if (!forced && !std_suit_ok) {
                continue;
            }
            const int new_code = base_code + kFaceGroupDelta[static_cast<std::size_t>(f)];
            cand_f[n_cand] = static_cast<u8>(f);
            cand_c[n_cand] = static_cast<u8>(c);
            cand_wcnt[n_cand] = static_cast<u8>(w_cnt);
            cand_forced[n_cand] = forced ? 1U : 0U;
            cand_code[n_cand] = new_code;
            __builtin_prefetch(&ctx.tables->shanten[new_code], 0, 1);
            ++n_cand;
        }
        suit_end[s] = n_cand;
    }

    const u32* const sh_tbl = ctx.tables->shanten;
    if (!may_chiitoi && !may_kokushi) {
#if defined(__AVX2__)
        const __m256i target2 = _mm256_set1_epi8(static_cast<char>(target_sh + 1));
        const __m256i zero2 = _mm256_setzero_si256();
#endif
        int i = 0;
        for (int s = 0; s < 4; ++s) {
            const int end = suit_end[s];
            if (i >= end) {
                continue;
            }
#if defined(__AVX2__)
            const __m128i excl_s = sb.excl_comb[s];
            const __m256i excl2 = _mm256_broadcastsi128_si256(excl_s);
            for (; i + 1 < end; i += 2) {
                const u32 w0 = sh_tbl[cand_code[i]];
                const u32 w1 = sh_tbl[cand_code[i + 1]];
                const u32 mask2 = combine_sh_dp_le_avx2_pair(
                    unpack_sh_row_sse(w0),
                    unpack_sh_row_sse(w1),
                    excl2,
                    target2,
                    zero2
                );
                if ((mask2 & 0xFFFFU) != 0U) {
                    sp_push_draw_item(
                        ctx.cur_aka_wall,
                        static_cast<int>(cand_f[i]),
                        static_cast<int>(cand_c[i]),
                        static_cast<int>(cand_wcnt[i]),
                        w0,
                        rmask,
                        sum_req,
                        item_t37,
                        item_cnt,
                        item_old_c,
                        item_row_w,
                        n_items
                    );
                }
                if ((mask2 >> 16U) != 0U) {
                    sp_push_draw_item(
                        ctx.cur_aka_wall,
                        static_cast<int>(cand_f[i + 1]),
                        static_cast<int>(cand_c[i + 1]),
                        static_cast<int>(cand_wcnt[i + 1]),
                        w1,
                        rmask,
                        sum_req,
                        item_t37,
                        item_cnt,
                        item_old_c,
                        item_row_w,
                        n_items
                    );
                }
            }
            if (i < end) {
                const u32 w0 = sh_tbl[cand_code[i]];
                if (combine_sh_dp_le_sse(unpack_sh_row_sse(w0), excl_s, target_v)) {
                    sp_push_draw_item(
                        ctx.cur_aka_wall,
                        static_cast<int>(cand_f[i]),
                        static_cast<int>(cand_c[i]),
                        static_cast<int>(cand_wcnt[i]),
                        w0,
                        rmask,
                        sum_req,
                        item_t37,
                        item_cnt,
                        item_old_c,
                        item_row_w,
                        n_items
                    );
                }
                ++i;
            }
#else
            for (; i < end; ++i) {
                const u32 new_w = sh_tbl[cand_code[i]];
                if (!shanten_std_le_target_fast(sb, s, new_w, target_v)) {
                    continue;
                }
                sp_push_draw_item(
                    ctx.cur_aka_wall,
                    static_cast<int>(cand_f[i]),
                    static_cast<int>(cand_c[i]),
                    static_cast<int>(cand_wcnt[i]),
                    new_w,
                    rmask,
                    sum_req,
                    item_t37,
                    item_cnt,
                    item_old_c,
                    item_row_w,
                    n_items
                );
            }
#endif
        }
    } else {
        int i = 0;
        for (int s = 0; s < 4; ++s) {
            const int end = suit_end[s];
            for (; i < end; ++i) {
                const u32 new_w = sh_tbl[cand_code[i]];
                if (cand_forced[i] == 0U && !shanten_std_le_target_fast(sb, s, new_w, target_v)) {
                    continue;
                }
                sp_push_draw_item(
                    ctx.cur_aka_wall,
                    static_cast<int>(cand_f[i]),
                    static_cast<int>(cand_c[i]),
                    static_cast<int>(cand_wcnt[i]),
                    new_w,
                    rmask,
                    sum_req,
                    item_t37,
                    item_cnt,
                    item_old_c,
                    item_row_w,
                    n_items
                );
            }
        }
    }
    if (depth == 0) {
        ctx.root_rmask = rmask;
        ctx.root_rcnt = sum_req;
    }

    if (n_items <= 0) {
        for (int t = t_min; t < T; ++t) {
            out_tp[t] = 0.0F;
            out_wp[t] = 0.0F;
            out_ev[t] = 0.0F;
        }
        if (do_cache) {
            ctx.cache
                ->store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
        }
        return;
    }

    if (sh == 1 && T == ctx.root_sh) {
        const int t_last = T - 1;
        out_tp[t_last] = 0.0F;
        out_wp[t_last] = 0.0F;
        out_ev[t_last] = 0.0F;
        const int sreq_c = (sum_req < 124) ? sum_req : 123;
        const float* m_row = get_not_tsumo_row(ctx, sreq_c);
        const float m = m_row[t_last];
        if (m > 0.0F) {
            const float inv_m = 1.0F / m;
            float acc_tp = 0.0F;
            for (int i = 0; i < n_items; ++i) {
                const int cnt = static_cast<int>(item_cnt[i]);
                acc_tp += (ctx.tsumo_p[cnt - 1][t_last] * m) * inv_m;
            }
            out_tp[t_last] = acc_tp;
        }
        if (do_cache) {
            ctx.cache
                ->store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
        }
        return;
    }

    const int sreq_c = (sum_req < 124) ? sum_req : 123;
    const float* m_row = get_not_tsumo_row(ctx, sreq_c);
    float g_tp[kMortalMaxSpTurns] = {};
    float g_wp[kMortalMaxSpTurns] = {};
    float g_ev[kMortalMaxSpTurns] = {};
    SpTurnOut c_out;

    const int ch_sh = sh - 1;
    const int ch_depth = depth + 1;
    const int ch_t_min = ctx.root_sh - ch_sh;
    const int ch_len = T - ch_t_min;
    const u32 ch_kind_sh = (1U << 4U) | static_cast<u32>(ch_sh);
    const bool ch_do_cache = ctx.use_cache && (ch_depth >= 2);

    for (int i = 0; i < n_items; ++i) {
        const int t37 = static_cast<int>(item_t37[i]);
        u32 nhm = hm;
        u32 nhp = hp;
        u32 nhs = hs;
        u32 nhz = hz;
        swar_add_t37(nhm, nhp, nhs, nhz, t37);
        const u32 ndk = insert_drawn_sorted(dk, static_cast<u8>(t37));
        const u32 ch_h0 = ch_do_cache ? hash_sp_key(nhm, nhp, nhs, nhz, ndk, ch_kind_sh) : 0U;
        const float* hit_ptr = ch_do_cache
            ? ctx.cache->lookup_ptr_h(ch_h0, nhm, nhp, nhs, nhz, ndk, ch_kind_sh)
            : nullptr;

        const int cnt = static_cast<int>(item_cnt[i]);
        const float* tp_row = ctx.tsumo_p[cnt - 1];
        if (hit_ptr != nullptr) {
            if (sh == 1) {
                const float* h_wp = hit_ptr;
                const float* h_ev = hit_ptr + ch_len;
                for (int t = t_min; t < T; ++t) {
                    const float m = m_row[t];
                    if (m <= 0.0F) {
                        break;
                    }
                    const float w = tp_row[t] * m;
                    g_tp[t] += w;
                    if (t + 1 < T) {
                        const int k = t - t_min;
                        g_wp[t] += w * h_wp[k];
                        g_ev[t] += w * h_ev[k];
                    }
                }
            } else {
                const float* h_tp = hit_ptr;
                const float* h_wp = hit_ptr + ch_len;
                const float* h_ev = h_wp + ch_len;
                for (int t = t_min; t < T; ++t) {
                    const float m = m_row[t];
                    if (m <= 0.0F) {
                        break;
                    }
                    const float w = tp_row[t] * m;
                    if (t + 1 < T) {
                        const int k = t - t_min;
                        g_tp[t] += w * h_tp[k];
                        g_wp[t] += w * h_wp[k];
                        g_ev[t] += w * h_ev[k];
                    }
                }
            }
        } else {
            const int f = to_tile_type(t37);
            const u8 prev_wf = ctx.cur_wall[f];
            const u8 prev_aka = ctx.cur_aka_wall;
            if (prev_wf > 0U) {
                ctx.cur_wall[f] = static_cast<u8>(prev_wf - 1U);
            }
            if (t37 >= 34) {
                ctx.cur_aka_wall &= static_cast<u8>(~(1U << static_cast<u32>(t37 - 34)));
            }
            const SpHandKey chk{nhm, nhp, nhs, nhz, ndk, ch_h0};
            const SpParentStep step{&sb, f, static_cast<int>(item_old_c[i]), 1, item_row_w[i]};
            sp_eval_discard_miss(ctx, chk, ch_sh, ch_depth, c_out, &step);
            ctx.cur_wall[f] = prev_wf;
            ctx.cur_aka_wall = prev_aka;

            for (int t = t_min; t < T; ++t) {
                const float m = m_row[t];
                if (m <= 0.0F) {
                    break;
                }
                const float w = tp_row[t] * m;
                const bool has_next = (t + 1 < T);
                if (sh == 1) {
                    g_tp[t] += w;
                } else if (has_next) {
                    g_tp[t] += w * c_out.tp[t + 1];
                }
                if (has_next) {
                    g_wp[t] += w * c_out.wp[t + 1];
                    g_ev[t] += w * c_out.ev[t + 1];
                }
            }
        }
    }

    float s_tp = 0.0F;
    float s_wp = 0.0F;
    float s_ev = 0.0F;
    for (int t = T - 1; t >= t_min; --t) {
        s_tp += g_tp[t];
        s_wp += g_wp[t];
        s_ev += g_ev[t];
        const float m = m_row[t];
        if (m > 0.0F) {
            const float inv_m = 1.0F / m;
            out_tp[t] = s_tp * inv_m;
            out_wp[t] = s_wp * inv_m;
            out_ev[t] = s_ev * inv_m;
        } else {
            out_tp[t] = 0.0F;
            out_wp[t] = 0.0F;
            out_ev[t] = 0.0F;
        }
    }

    if (do_cache) {
        ctx.cache->store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
    }
}

inline void sp_eval_discard_miss(
    SpCpuCtx& ctx,
    const SpHandKey& hk,
    int sh,
    int depth,
    SpTurnOut& out,
    const SpParentStep* pstep
) noexcept {
    const u32 hm = hk.hm;
    const u32 hp = hk.hp;
    const u32 hs = hk.hs;
    const u32 hz = hk.hz;
    const u32 dk = hk.dk;
    const u32 h0 = hk.h0;
    const int T = ctx.T;
    const int t_min = ctx.root_sh - sh;
    const u32 kind_sh = (1U << 4U) | static_cast<u32>(sh);
    const bool do_cache = ctx.use_cache && (depth >= 2);
    float* const out_tp = out.tp;
    float* const out_wp = out.wp;
    float* const out_ev = out.ev;

    ShantenBase6 sb;
    const u32 suit_words[4] = {
        hm & 0x07FFFFFFU,
        hp & 0x07FFFFFFU,
        hs & 0x07FFFFFFU,
        hz & 0x001FFFFFU,
    };
    u8 keep_f[34];
    u8 keep_c[34];
    u32 keep_w[34];
    int n_keep = 0;

    if (sh == 0) {
        if (pstep != nullptr) {
            shanten_base_step_header_from_parent(
                *pstep->parent_sb,
                pstep->changed_f,
                pstep->changed_old_c,
                pstep->changed_delta,
                pstep->changed_row_w,
                ctx.len_div3,
                sb
            );
        } else {
            shanten_base_init_header(*ctx.tables, hm, hp, hs, hz, ctx.len_div3, sb);
        }

        const u32 c0 = hm >> 27U;
        const u32 c1 = hp >> 27U;
        const u32 c2 = hs >> 27U;
        const u32 c3 = swar_honor_sum(hz);
        if (c0 + c1 + c2 + c3 == static_cast<u32>(3 * ctx.len_div3 + 2)) {
            u8 std_mode[4] = {0U, 0U, 0U, 0U};
            u8 std_k[4] = {0U, 0U, 0U, 0U};
            const u32 k_arr[4] = {c0 / 3U, c1 / 3U, c2 / 3U, c3 / 3U};
            const u32 m0 = c0 - 3U * k_arr[0];
            const u32 m1 = c1 - 3U * k_arr[1];
            const u32 m2 = c2 - 3U * k_arr[2];
            const u32 m3 = c3 - 3U * k_arr[3];
            const u32 mask1 = ((m0 == 1U) ? 1U : 0U) | ((m1 == 1U) ? 2U : 0U) |
                ((m2 == 1U) ? 4U : 0U) | ((m3 == 1U) ? 8U : 0U);
            const u32 mask2 = ((m0 == 2U) ? 1U : 0U) | ((m1 == 2U) ? 2U : 0U) |
                ((m2 == 2U) ? 4U : 0U) | ((m3 == 2U) ? 8U : 0U);
            const int n1 = std::popcount(mask1);
            const int n2 = std::popcount(mask2);
            if (n1 == 2 && n2 == 0) {
                const int sA = std::countr_zero(mask1);
                const int sB = std::countr_zero(mask1 & (mask1 - 1U));
                bool zeros_ok = true;
                for (int g = 0; g < 4; ++g) {
                    if (g != sA && g != sB && !sh_d0_is_zero(sb.row_w[g], k_arr[g])) {
                        zeros_ok = false;
                        break;
                    }
                }
                if (zeros_ok) {
                    if (sh_d1_is_one(sb.row_w[sB], k_arr[sB])) {
                        std_mode[sA] = 1U;
                        std_k[sA] = static_cast<u8>(k_arr[sA]);
                    }
                    if (sh_d1_is_one(sb.row_w[sA], k_arr[sA])) {
                        std_mode[sB] = 1U;
                        std_k[sB] = static_cast<u8>(k_arr[sB]);
                    }
                }
            } else if (n1 == 1 && n2 == 2) {
                const int s1 = std::countr_zero(mask1);
                const int sA = std::countr_zero(mask2);
                const int sB = std::countr_zero(mask2 & (mask2 - 1U));
                const int g0 = 6 - s1 - sA - sB;
                if (sh_d0_is_zero(sb.row_w[g0], k_arr[g0]) &&
                    ((sh_d1_is_zero(sb.row_w[sA], k_arr[sA]) &&
                      sh_d0_is_one(sb.row_w[sB], k_arr[sB] + 1U)) ||
                     (sh_d1_is_zero(sb.row_w[sB], k_arr[sB]) &&
                      sh_d0_is_one(sb.row_w[sA], k_arr[sA] + 1U)))) {
                    std_mode[s1] = 1U;
                    std_k[s1] = static_cast<u8>(k_arr[s1]);
                }
            } else if (n1 == 0 && n2 == 1) {
                const int s2 = std::countr_zero(mask2);
                u32 bad_g_mask = 0U;
                for (int g = 0; g < 4; ++g) {
                    if (g != s2 && !sh_d0_is_zero(sb.row_w[g], k_arr[g])) {
                        bad_g_mask |= (1U << static_cast<u32>(g));
                    }
                }
                const int n_bad_g = std::popcount(bad_g_mask);
                if (n_bad_g == 0) {
                    std_mode[s2] = 2U;
                    std_k[s2] = static_cast<u8>(k_arr[s2]);
                }
                if (n_bad_g <= 1 && k_arr[s2] < 4U) {
                    const bool s2_d1_0 = sh_d1_is_zero(sb.row_w[s2], k_arr[s2]);
                    const bool s2_d0_1 = sh_d0_is_one(sb.row_w[s2], k_arr[s2] + 1U);
                    const u8 g_mode =
                        (s2_d1_0 && s2_d0_1) ? 5U : (s2_d1_0 ? 3U : (s2_d0_1 ? 4U : 0U));
                    if (g_mode != 0U) {
                        for (int g = 0; g < 4; ++g) {
                            if (g != s2 && k_arr[g] > 0U &&
                                (n_bad_g == 0 ||
                                 ((bad_g_mask >> static_cast<u32>(g)) & 1U) != 0U)) {
                                std_mode[g] = g_mode;
                                std_k[g] = static_cast<u8>(k_arr[g]);
                            }
                        }
                    }
                }
            }

            const bool need_chiitoi_disc0 =
                (ctx.len_div3 == 4) && (sb.base_pairs >= 6U) && (sb.base_kinds >= 7U);
            const bool need_kokushi_disc0 = (ctx.len_div3 == 4) && (sb.base_okinds >= 12U);
            const bool koku_non_o_ok = need_kokushi_disc0 &&
                (sb.base_okinds == 13U || (sb.base_okinds == 12U && sb.base_opairs > 0U));

            u8 cand_f[34];
            u8 cand_c[34];
            u8 cand_suit[34];
            u8 cand_forced[34];
            int cand_code[34];
            int n_cand = 0;
            constexpr u32 kSuitLsb = 0x01249249U;

            for (int s = 0; s < 4; ++s) {
                const u8 smode = std_mode[s];
                if (smode == 0U && !need_chiitoi_disc0 && !need_kokushi_disc0) {
                    continue;
                }
                const u32 w = suit_words[s];
                const int base_f = s * 9;
                const int base_code = sb.code[s];
                u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
                while (nz != 0U) {
                    const u32 bit = static_cast<u32>(std::countr_zero(nz));
                    nz &= (nz - 1U);
                    const int r = static_cast<int>((bit * 11U) >> 5U);
                    const int c = static_cast<int>((w >> bit) & 7U);
                    const int cur_f = base_f + r;
                    bool forced = false;
                    if (need_chiitoi_disc0) {
                        const int new_p = static_cast<int>(sb.base_pairs) - ((c == 2) ? 1 : 0);
                        const int new_k = static_cast<int>(sb.base_kinds) - ((c == 1) ? 1 : 0);
                        if (new_p == 6 && new_k >= 7) {
                            forced = true;
                        }
                    }
                    if (!forced && need_kokushi_disc0) {
                        if (kFaceIsOrphan[static_cast<std::size_t>(cur_f)] != 0U) {
                            const int new_ok =
                                static_cast<int>(sb.base_okinds) - ((c == 1) ? 1 : 0);
                            const int new_op =
                                static_cast<int>(sb.base_opairs) - ((c == 2) ? 1 : 0);
                            if (new_ok + ((new_op > 0) ? 1 : 0) == 13) {
                                forced = true;
                            }
                        } else if (koku_non_o_ok) {
                            forced = true;
                        }
                    }
                    if (!forced && smode == 0U) {
                        continue;
                    }
                    const int new_code =
                        base_code - kFaceGroupDelta[static_cast<std::size_t>(cur_f)];
                    cand_f[n_cand] = static_cast<u8>(cur_f);
                    cand_c[n_cand] = static_cast<u8>(c);
                    cand_suit[n_cand] = static_cast<u8>(s);
                    cand_forced[n_cand] = forced ? 1U : 0U;
                    cand_code[n_cand] = new_code;
                    __builtin_prefetch(&ctx.tables->shanten[new_code], 0, 1);
                    ++n_cand;
                }
            }

            for (int i = 0; i < n_cand; ++i) {
                const u32 new_w = ctx.tables->shanten[cand_code[i]];
                if (cand_forced[i] == 0U) {
                    const int s = static_cast<int>(cand_suit[i]);
                    const u32 k = static_cast<u32>(std_k[s]);
                    bool ok = false;
                    switch (std_mode[s]) {
                        case 1U:
                            ok = sh_d0_is_zero(new_w, k);
                            break;
                        case 2U:
                            ok = sh_d1_is_one(new_w, k);
                            break;
                        case 3U:
                            ok = sh_d0_is_one(new_w, k);
                            break;
                        case 4U:
                            ok = sh_d1_is_zero(new_w, k - 1U);
                            break;
                        default:
                            ok = sh_d0_is_one(new_w, k) || sh_d1_is_zero(new_w, k - 1U);
                            break;
                    }
                    if (!ok) {
                        continue;
                    }
                }
                keep_f[n_keep] = cand_f[i];
                keep_c[n_keep] = cand_c[i];
                keep_w[n_keep] = new_w;
                ++n_keep;
            }
        } else {
            shanten_base_finish_excl_from_words(sb);
            constexpr u32 kSuitLsb = 0x01249249U;
            for (int s = 0; s < 4; ++s) {
                const u32 w = suit_words[s];
                const int base_f = s * 9;
                const int base_code = sb.code[s];
                u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
                while (nz != 0U) {
                    const u32 bit = static_cast<u32>(std::countr_zero(nz));
                    nz &= (nz - 1U);
                    const int r = static_cast<int>((bit * 11U) >> 5U);
                    const int c = static_cast<int>((w >> bit) & 7U);
                    const int cur_f = base_f + r;
                    const u32 new_w =
                        ctx.tables
                            ->shanten[base_code - kFaceGroupDelta[static_cast<std::size_t>(cur_f)]];
                    if (shanten_inc_1tile_from_word(sb, cur_f, c, -1, ctx.len_div3, new_w) == 0) {
                        keep_f[n_keep] = static_cast<u8>(cur_f);
                        keep_c[n_keep] = static_cast<u8>(c);
                        keep_w[n_keep] = new_w;
                        ++n_keep;
                    }
                }
            }
        }
    } else {
        if (pstep != nullptr) {
            shanten_base_step_from_parent(
                *pstep->parent_sb,
                pstep->changed_f,
                pstep->changed_old_c,
                pstep->changed_delta,
                pstep->changed_row_w,
                ctx.len_div3,
                sb
            );
        } else {
            shanten_base_init(*ctx.tables, hm, hp, hs, hz, ctx.len_div3, sb);
        }

        const int base_chiitoi = (ctx.len_div3 == 4)
            ? (6 - static_cast<int>(sb.base_pairs) +
               ((sb.base_kinds < 7U) ? (7 - static_cast<int>(sb.base_kinds)) : 0))
            : 99;
        const int base_kokushi = (ctx.len_div3 == 4)
            ? (13 - static_cast<int>(sb.base_okinds) - ((sb.base_opairs > 0U) ? 1 : 0))
            : 99;
        const bool may_chiitoi = (base_chiitoi == sh);
        const bool may_kokushi = (base_kokushi == sh);
        const bool std_possible =
            (!may_chiitoi && !may_kokushi) || (shanten_std_from_sb_halves(sb) <= sh);

        u8 cand_f[34];
        u8 cand_c[34];
        u8 cand_forced[34];
        int cand_code[34];
        int suit_end[4];
        int n_cand = 0;
        constexpr u32 kSuitLsb = 0x01249249U;
        for (int s = 0; s < 4; ++s) {
            const u32 w = suit_words[s];
            const int base_f = s * 9;
            const int base_code = sb.code[s];
            u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
            while (nz != 0U) {
                const u32 bit = static_cast<u32>(std::countr_zero(nz));
                nz &= (nz - 1U);
                const int r = static_cast<int>((bit * 11U) >> 5U);
                const int c = static_cast<int>((w >> bit) & 7U);
                const int cur_f = base_f + r;
                bool forced = false;
                if (may_chiitoi && (c >= 3 || (c == 1 && sb.base_kinds > 7U))) {
                    forced = true;
                } else if (
                    may_kokushi &&
                    ((kFaceIsOrphan[static_cast<std::size_t>(cur_f)] == 0U) || c >= 3 ||
                     (c == 2 && sb.base_opairs > 1U))
                ) {
                    forced = true;
                }
                if (!forced && !std_possible) {
                    continue;
                }
                const int new_code = base_code - kFaceGroupDelta[static_cast<std::size_t>(cur_f)];
                cand_f[n_cand] = static_cast<u8>(cur_f);
                cand_c[n_cand] = static_cast<u8>(c);
                cand_forced[n_cand] = forced ? 1U : 0U;
                cand_code[n_cand] = new_code;
                __builtin_prefetch(&ctx.tables->shanten[new_code], 0, 1);
                ++n_cand;
            }
            suit_end[s] = n_cand;
        }

        const u32* const sh_tbl = ctx.tables->shanten;
#if HYDRA3_MORTAL_SIMD_X86
        const __m128i target_v = _mm_set1_epi8(static_cast<char>(sh + 1));
#else
        const int target_v = sh + 1;
#endif
        if (!may_chiitoi && !may_kokushi) {
#if defined(__AVX2__)
            const __m256i target2 = _mm256_set1_epi8(static_cast<char>(sh + 1));
            const __m256i zero2 = _mm256_setzero_si256();
#endif
            int i = 0;
            for (int s = 0; s < 4; ++s) {
                const int end = suit_end[s];
                if (i >= end) {
                    continue;
                }
#if defined(__AVX2__)
                const __m128i excl_s = sb.excl_comb[s];
                const __m256i excl2 = _mm256_broadcastsi128_si256(excl_s);
                for (; i + 1 < end; i += 2) {
                    const u32 w0 = sh_tbl[cand_code[i]];
                    const u32 w1 = sh_tbl[cand_code[i + 1]];
                    const u32 mask2 = combine_sh_dp_le_avx2_pair(
                        unpack_sh_row_sse(w0),
                        unpack_sh_row_sse(w1),
                        excl2,
                        target2,
                        zero2
                    );
                    if ((mask2 & 0xFFFFU) != 0U) {
                        keep_f[n_keep] = cand_f[i];
                        keep_c[n_keep] = cand_c[i];
                        keep_w[n_keep] = w0;
                        ++n_keep;
                    }
                    if ((mask2 >> 16U) != 0U) {
                        keep_f[n_keep] = cand_f[i + 1];
                        keep_c[n_keep] = cand_c[i + 1];
                        keep_w[n_keep] = w1;
                        ++n_keep;
                    }
                }
                if (i < end) {
                    const u32 w0 = sh_tbl[cand_code[i]];
                    if (combine_sh_dp_le_sse(unpack_sh_row_sse(w0), excl_s, target_v)) {
                        keep_f[n_keep] = cand_f[i];
                        keep_c[n_keep] = cand_c[i];
                        keep_w[n_keep] = w0;
                        ++n_keep;
                    }
                    ++i;
                }
#else
                for (; i < end; ++i) {
                    const u32 new_w = sh_tbl[cand_code[i]];
                    if (!shanten_std_le_target_fast(sb, s, new_w, target_v)) {
                        continue;
                    }
                    keep_f[n_keep] = cand_f[i];
                    keep_c[n_keep] = cand_c[i];
                    keep_w[n_keep] = new_w;
                    ++n_keep;
                }
#endif
            }
        } else {
            int i = 0;
            for (int s = 0; s < 4; ++s) {
                const int end = suit_end[s];
                for (; i < end; ++i) {
                    const u32 new_w = sh_tbl[cand_code[i]];
                    if (cand_forced[i] == 0U &&
                        !shanten_std_le_target_fast(sb, s, new_w, target_v)) {
                        continue;
                    }
                    keep_f[n_keep] = cand_f[i];
                    keep_c[n_keep] = cand_c[i];
                    keep_w[n_keep] = new_w;
                    ++n_keep;
                }
            }
        }
    }

    const int ch_depth = depth + 1;
    const u32 ch_kind_sh = static_cast<u32>(sh);
    const bool ch_do_cache = ctx.use_cache && (ch_depth >= 2);

    if (n_keep == 0) {
        for (int t = t_min; t < T; ++t) {
            out_tp[t] = 0.0F;
            out_wp[t] = 0.0F;
            out_ev[t] = 0.0F;
        }
    } else if (n_keep == 1) {
        const int cur_f = static_cast<int>(keep_f[0]);
        const int c = static_cast<int>(keep_c[0]);
        const int suit5 = (cur_f == 4) ? 0 : ((cur_f == 13) ? 1 : ((cur_f == 22) ? 2 : -1));
        int t37 = cur_f;
        if (suit5 >= 0 && c == 1 && (((hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
            t37 = 34 + suit5;
        }
        u32 nhm = hm;
        u32 nhp = hp;
        u32 nhs = hs;
        u32 nhz = hz;
        swar_sub_t37(nhm, nhp, nhs, nhz, t37);
        const u32 ch_h0 = ch_do_cache ? hash_sp_key(nhm, nhp, nhs, nhz, dk, ch_kind_sh) : 0U;
        const bool hit = ch_do_cache &&
            ctx.cache->lookup_h(
                ch_h0,
                nhm,
                nhp,
                nhs,
                nhz,
                dk,
                ch_kind_sh,
                sh,
                t_min,
                T,
                out_tp,
                out_wp,
                out_ev
            );
        if (!hit) {
            const SpHandKey chk{nhm, nhp, nhs, nhz, dk, ch_h0};
            const SpParentStep step{&sb, cur_f, c, -1, keep_w[0]};
            sp_eval_draw_miss(ctx, chk, sh, ch_depth, out, &step);
        }
        for (int t = t_min; t < T; ++t) {
            if (out_ev[t] < 0.0F) {
                out_ev[t] = 0.0F;
            }
        }
    } else {
        const int len = T - t_min;
        std::int64_t best_key[kMortalMaxSpTurns];
        {
            const int cur_f = static_cast<int>(keep_f[0]);
            const int c = static_cast<int>(keep_c[0]);
            const int suit5 = (cur_f == 4) ? 0 : ((cur_f == 13) ? 1 : ((cur_f == 22) ? 2 : -1));
            int t37 = cur_f;
            if (suit5 >= 0 && c == 1 && (((hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                t37 = 34 + suit5;
            }
            u32 nhm = hm;
            u32 nhp = hp;
            u32 nhs = hs;
            u32 nhz = hz;
            swar_sub_t37(nhm, nhp, nhs, nhz, t37);
            const u32 ch_h0 = ch_do_cache ? hash_sp_key(nhm, nhp, nhs, nhz, dk, ch_kind_sh) : 0U;
            const bool hit = ch_do_cache &&
                ctx.cache->lookup_h(
                    ch_h0,
                    nhm,
                    nhp,
                    nhs,
                    nhz,
                    dk,
                    ch_kind_sh,
                    sh,
                    t_min,
                    T,
                    out_tp,
                    out_wp,
                    out_ev
                );
            if (!hit) {
                const SpHandKey chk{nhm, nhp, nhs, nhz, dk, ch_h0};
                const SpParentStep step{&sb, cur_f, c, -1, keep_w[0]};
                sp_eval_draw_miss(ctx, chk, sh, ch_depth, out, &step);
            }
            const std::int64_t pri0 =
                static_cast<std::int64_t>(kDiscardPriKey[static_cast<std::size_t>(t37)]);
            for (int t = t_min; t < T; ++t) {
                const float ce = (out_ev[t] < 0.0F) ? 0.0F : out_ev[t];
                out_ev[t] = ce;
                best_key[t] = (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri0;
            }
        }

        SpTurnOut c_out;
        for (int i = 1; i < n_keep; ++i) {
            const int cur_f = static_cast<int>(keep_f[i]);
            const int c = static_cast<int>(keep_c[i]);
            const int suit5 = (cur_f == 4) ? 0 : ((cur_f == 13) ? 1 : ((cur_f == 22) ? 2 : -1));
            int t37 = cur_f;
            if (suit5 >= 0 && c == 1 && (((hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                t37 = 34 + suit5;
            }
            u32 nhm = hm;
            u32 nhp = hp;
            u32 nhs = hs;
            u32 nhz = hz;
            swar_sub_t37(nhm, nhp, nhs, nhz, t37);
            const u32 ch_h0 = ch_do_cache ? hash_sp_key(nhm, nhp, nhs, nhz, dk, ch_kind_sh) : 0U;
            const float* hit_ptr = ch_do_cache
                ? ctx.cache->lookup_ptr_h(ch_h0, nhm, nhp, nhs, nhz, dk, ch_kind_sh)
                : nullptr;
            const std::int64_t pri_new =
                static_cast<std::int64_t>(kDiscardPriKey[static_cast<std::size_t>(t37)]);

            if (hit_ptr != nullptr) {
                if (sh > 0) {
                    const float* h_tp = hit_ptr;
                    const float* h_wp = hit_ptr + len;
                    const float* h_ev = h_wp + len;
                    for (int k = 0; k < len; ++k) {
                        const int t = t_min + k;
                        const float ce = (h_ev[k] < 0.0F) ? 0.0F : h_ev[k];
                        const std::int64_t kn =
                            (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri_new;
                        const bool better = (kn > best_key[t]);
                        best_key[t] = better ? kn : best_key[t];
                        out_tp[t] = better ? h_tp[k] : out_tp[t];
                        out_wp[t] = better ? h_wp[k] : out_wp[t];
                        out_ev[t] = better ? ce : out_ev[t];
                    }
                } else {
                    const float* h_wp = hit_ptr;
                    const float* h_ev = hit_ptr + len;
                    for (int k = 0; k < len; ++k) {
                        const int t = t_min + k;
                        const float ce = (h_ev[k] < 0.0F) ? 0.0F : h_ev[k];
                        const std::int64_t kn =
                            (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri_new;
                        const bool better = (kn > best_key[t]);
                        best_key[t] = better ? kn : best_key[t];
                        out_wp[t] = better ? h_wp[k] : out_wp[t];
                        out_ev[t] = better ? ce : out_ev[t];
                    }
                }
            } else {
                const SpHandKey chk{nhm, nhp, nhs, nhz, dk, ch_h0};
                const SpParentStep step{&sb, cur_f, c, -1, keep_w[i]};
                sp_eval_draw_miss(ctx, chk, sh, ch_depth, c_out, &step);
                if (sh > 0) {
                    for (int t = t_min; t < T; ++t) {
                        const float ce = (c_out.ev[t] < 0.0F) ? 0.0F : c_out.ev[t];
                        const std::int64_t kn =
                            (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri_new;
                        const bool better = (kn > best_key[t]);
                        best_key[t] = better ? kn : best_key[t];
                        out_tp[t] = better ? c_out.tp[t] : out_tp[t];
                        out_wp[t] = better ? c_out.wp[t] : out_wp[t];
                        out_ev[t] = better ? ce : out_ev[t];
                    }
                } else {
                    for (int t = t_min; t < T; ++t) {
                        const float ce = (c_out.ev[t] < 0.0F) ? 0.0F : c_out.ev[t];
                        const std::int64_t kn =
                            (static_cast<std::int64_t>(static_cast<int>(ce)) << 16) | pri_new;
                        const bool better = (kn > best_key[t]);
                        best_key[t] = better ? kn : best_key[t];
                        out_wp[t] = better ? c_out.wp[t] : out_wp[t];
                        out_ev[t] = better ? ce : out_ev[t];
                    }
                }
            }
        }
    }

    if (do_cache) {
        ctx.cache->store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
    }
}

inline void sp_eval_draw(
    SpCpuCtx& ctx,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    u32 dk,
    int sh,
    int depth,
    float out_tp[kMortalMaxSpTurns],
    float out_wp[kMortalMaxSpTurns],
    float out_ev[kMortalMaxSpTurns],
    u64* out_rmask = nullptr,
    int* out_rcnt = nullptr,
    const ShantenBase6* parent_sb = nullptr,
    int changed_f = -1,
    int changed_old_c = 0,
    int changed_delta = 0,
    u32 changed_row_w = 0U
) noexcept {
    const int T = ctx.T;
    const int t_min = ctx.root_sh - sh;
    const u32 kind_sh = static_cast<u32>(sh);
    const bool do_cache = ctx.use_cache && (depth >= 2);
    const u32 h0 = do_cache ? hash_sp_key(hm, hp, hs, hz, dk, kind_sh) : 0U;
    if (do_cache &&
        ctx.cache
            ->lookup_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev)) {
        return;
    }
    const SpHandKey hk{hm, hp, hs, hz, dk, h0};
    const SpParentStep pstep{parent_sb, changed_f, changed_old_c, changed_delta, changed_row_w};
    SpTurnOut tmp;
    sp_eval_draw_miss(ctx, hk, sh, depth, tmp, (parent_sb != nullptr) ? &pstep : nullptr);
    for (int t = t_min; t < T; ++t) {
        if (sh > 0) {
            out_tp[t] = tmp.tp[t];
        }
        out_wp[t] = tmp.wp[t];
        out_ev[t] = tmp.ev[t];
    }
    if (out_rmask != nullptr) {
        *out_rmask = ctx.root_rmask;
    }
    if (out_rcnt != nullptr) {
        *out_rcnt = ctx.root_rcnt;
    }
}

inline void sp_eval_discard(
    SpCpuCtx& ctx,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    u32 dk,
    int sh,
    int depth,
    float out_tp[kMortalMaxSpTurns],
    float out_wp[kMortalMaxSpTurns],
    float out_ev[kMortalMaxSpTurns],
    const ShantenBase6* parent_sb = nullptr,
    int changed_f = -1,
    int changed_old_c = 0,
    int changed_delta = 0,
    u32 changed_row_w = 0U
) noexcept {
    const int T = ctx.T;
    const int t_min = ctx.root_sh - sh;
    const u32 kind_sh = (1U << 4U) | static_cast<u32>(sh);
    const bool do_cache = ctx.use_cache && (depth >= 2);
    const u32 h0 = do_cache ? hash_sp_key(hm, hp, hs, hz, dk, kind_sh) : 0U;
    if (do_cache &&
        ctx.cache
            ->lookup_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev)) {
        return;
    }
    const SpHandKey hk{hm, hp, hs, hz, dk, h0};
    const SpParentStep pstep{parent_sb, changed_f, changed_old_c, changed_delta, changed_row_w};
    SpTurnOut tmp;
    sp_eval_discard_miss(ctx, hk, sh, depth, tmp, (parent_sb != nullptr) ? &pstep : nullptr);
    for (int t = t_min; t < T; ++t) {
        if (sh > 0) {
            out_tp[t] = tmp.tp[t];
        }
        out_wp[t] = tmp.wp[t];
        out_ev[t] = tmp.ev[t];
    }
}

template <typename Writer>
inline void run_sp_fallback_ev(const ExtractedState& e, const Tables& tables, Writer& w) noexcept {
    if ((e.flags & (kMfCanTsumo | kMfCanRon)) == 0U) {
        return;
    }
    float fallback_ev = 0.0F;
    const bool is_ron = ((e.flags & kMfCanRon) != 0U) && ((e.flags & kMfCanTsumo) == 0U);
    const bool is_oya = (e.oya_rel == 0U);
    if (!is_ron && ((e.flags3 & kMf3FirstTurnTenhou) != 0U)) {
        fallback_ev = static_cast<float>(point_from_base(is_oya, 8000).tsumo_total);
    } else {
        const int wt =
            is_ron ? static_cast<int>(e.last_kawa_tile) : static_cast<int>(e.last_self_tsumo);
        u32 hm = e.hm;
        u32 hp = e.hp;
        u32 hs = e.hs;
        u32 hz = e.hz;
        if (!is_ron && wt >= 0) {
            swar_sub_t37(hm, hp, hs, hz, wt);
        }
        i8 h37[37];
        i8 dora34[34];
        swar_to_h37(hm, hp, hs, hz, h37);
        for (int f = 0; f < 34; ++f) {
            dora34[f] = static_cast<i8>(e.dora_factor[f]);
        }
        const YakuValue yv = yaku_evaluate(
            tables,
            h37,
            e.melds,
            static_cast<int>((hz >> 24U) & 7U),
            wt,
            (e.flags2 & kMf2RiichiAcc) != 0U,
            is_ron,
            static_cast<int>(e.bakaze) - 27,
            static_cast<int>(e.jikaze) - 27,
            dora34,
            true,
            nullptr,
            false
        );
        const bool is_yak = (yv.has_yaku && yv.fu == 0);
        int sit_fan = 0;
        if (!is_yak && yv.fu > 0) {
            if ((e.flags2 & kMf2IsIppatsu) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U) {
                ++sit_fan;
            }
            if ((e.flags2 & kMf2CanWRiichi) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U) {
                ++sit_fan;
            }
            if (is_ron) {
                if ((e.flags3 & kMf3RobbingKan) != 0U) {
                    ++sit_fan;
                } else if ((e.flags2 & kMf2IsHaitei) != 0U) {
                    ++sit_fan;
                }
            } else {
                if ((e.flags2 & kMf2CanAfterKan) != 0U) {
                    ++sit_fan;
                } else if ((e.flags2 & kMf2IsHaitei) != 0U) {
                    ++sit_fan;
                }
            }
        }
        if (yv.has_yaku || sit_fan > 0) {
            const int fan = yv.fan + sit_fan;
            const MortalPoint mp = is_yak ? point_from_base(is_oya, 8000 * ((fan > 0) ? fan : 1))
                                          : point_calc(is_oya, yv.fu, (fan > 0) ? fan : 1);
            fallback_ev = static_cast<float>(mp.tsumo_total);
        }
    }
    if (fallback_ev > 0.0F) {
        w.fill(889, std::fmin(fallback_ev, 100000.0F) * 1.0e-5F);
        w.fill(890, std::fmin(fallback_ev, 30000.0F) / 30000.0F);
    }
}

template <typename Writer>
inline void emit_sp_cand_channels(
    const SpCandSummary* cands,
    int nc,
    int cur_sh,
    int T,
    bool can_disc_orig,
    Writer& w
) noexcept {
    if (nc <= 0) {
        return;
    }

    int best_ev_i = 0;
    int best_uk_i = 0;
    for (int i = 1; i < nc; ++i) {
        if (cand_better(cands[i], cands[best_ev_i])) {
            best_ev_i = i;
        }
        if (cand_better_ukeire(cands[i], cands[best_uk_i])) {
            best_uk_i = i;
        }
    }

    const float max_ev = (cur_sh <= 3) ? cands[best_ev_i].ev[0] : 0.0F;
    const float max_tp0 = (cur_sh <= 3) ? cands[best_ev_i].tp[0] : 0.0F;
    if (max_ev > 0.0F) {
        w.fill(889, std::fmin(max_ev, 100000.0F) * 1.0e-5F);
        w.fill(890, std::fmin(max_ev, 30000.0F) / 30000.0F);
    }

    if (can_disc_orig) {
        for (int ci = 0; ci < nc; ++ci) {
            const int df = to_tile_type(static_cast<int>(cands[ci].t37));
            const int req_ch = (cands[ci].shanten_down == 0U) ? (891 + df) : (925 + df);
            u64 rm = cands[ci].req_face_mask;
            while (rm != 0ULL) {
                const int rf = std::countr_zero(rm);
                rm &= (rm - 1ULL);
                w.assign(req_ch, rf, 1.0F);
            }
        }
        w.assign(959, to_tile_type(static_cast<int>(cands[best_uk_i].t37)), 1.0F);
    } else {
        u64 rm = cands[0].req_face_mask;
        while (rm != 0ULL) {
            const int rf = std::countr_zero(rm);
            rm &= (rm - 1ULL);
            w.assign(960, rf, 1.0F);
        }
    }

    if (cur_sh <= 3 && max_tp0 > 0.0F) {
        const float ev_scale = (max_ev < 1.0F) ? 0.0F : (1.0F / max_ev);
        if (can_disc_orig) {
            for (int ci = 0; ci < nc; ++ci) {
                const int df = to_tile_type(static_cast<int>(cands[ci].t37));
                for (int t = 0; t < T; ++t) {
                    if (cands[ci].tp[t] > 0.0F) {
                        w.assign(961 + t, df, std::fmin(std::fmax(cands[ci].tp[t], 0.0F), 1.0F));
                        w.assign(978 + t, df, std::fmin(std::fmax(cands[ci].wp[t], 0.0F), 1.0F));
                        w.assign(
                            995 + t,
                            df,
                            std::fmin(std::fmax(cands[ci].ev[t], 0.0F) * ev_scale, 1.0F)
                        );
                    }
                }
            }
        } else {
            for (int t = 0; t < T; ++t) {
                if (cands[0].tp[t] <= 0.0F) {
                    break;
                }
                w.fill(961 + t, std::fmin(std::fmax(cands[0].tp[t], 0.0F), 1.0F));
                w.fill(978 + t, std::fmin(std::fmax(cands[0].wp[t], 0.0F), 1.0F));
                w.fill(995 + t, std::fmin(std::fmax(cands[0].ev[t], 0.0F) * ev_scale, 1.0F));
            }
        }
    }
}

template <typename Writer>
inline void run_sp_tables(
    const ExtractedState& e,
    const Tables& tables,
    MortalThreadCache& cache,
    Writer& w
) noexcept {
    const bool can_disc_orig = (e.flags & kMfCanDiscard) != 0U;
    int tsumos_left = 0;
    bool calc_haitei = false;
    if (can_disc_orig) {
        tsumos_left = static_cast<int>(e.tiles_left) / 4;
        calc_haitei = (static_cast<int>(e.tiles_left) % 4 == 0);
    } else {
        const int off = 4 - static_cast<int>(e.target_rel);
        const int rem =
            (static_cast<int>(e.tiles_left) > off) ? (static_cast<int>(e.tiles_left) - off) : 0;
        tsumos_left = rem / 4;
        calc_haitei = (rem % 4 == 0);
    }
    if (tsumos_left > kMortalMaxSpTurns) {
        tsumos_left = kMortalMaxSpTurns;
    }

    if (e.tiles_left < 4U || e.real_time_shanten < 0 || tsumos_left < 1) {
        run_sp_fallback_ev(e, tables, w);
        return;
    }

    const bool rii_disc_rewrite = can_disc_orig && ((e.flags2 & kMf2RiichiAcc) != 0U);
    const bool sp_can_disc = can_disc_orig && !rii_disc_rewrite;
    const int cur_sh = static_cast<int>(e.real_time_shanten);
    const int len_div3 = static_cast<int>(e.len_div3);

    float tsumo_p_buf[4][kMortalMaxSpTurns];
    u8 cur_wall_buf[34];
    i8 dora34_buf[34];

    SpCpuCtx ctx{};
    ctx.e = &e;
    ctx.tables = &tables;
    ctx.cache = &cache;
    ctx.tsumo_p = tsumo_p_buf;
    ctx.not_tsumo_p = cache.sp_not_tsumo_p;
    ctx.cur_wall = cur_wall_buf;
    ctx.dora34 = dora34_buf;
    ctx.T = tsumos_left;
    ctx.root_sh = cur_sh;
    ctx.len_div3 = len_div3;
    ctx.prev_w = static_cast<int>(e.bakaze) - 27;
    ctx.seat_w = static_cast<int>(e.jikaze) - 27;
    ctx.calc_haitei = calc_haitei;
    ctx.is_oya = (e.oya_rel == 0U);
    ctx.assume_riichi = ((e.flags2 & kMf2IsMenzen) != 0U) && (e.scores_rel[0] >= 1000);
    ctx.calc_w_riichi = sp_can_disc && ((e.flags2 & kMf2CanWRiichi) != 0U);
    ctx.use_cache = (cur_sh >= 1);

    int n_left = 0;
    for (int f = 0; f < 34; ++f) {
        const int wf = (e.tiles_seen[f] < 4U) ? (4 - static_cast<int>(e.tiles_seen[f])) : 0;
        cur_wall_buf[f] = static_cast<u8>(wf);
        dora34_buf[f] = static_cast<i8>(e.dora_factor[f]);
        n_left += wf;
    }
    if (n_left <= 0) {
        return;
    }
    ctx.n_left = n_left;
    ctx.cur_aka_wall = static_cast<u8>((~e.akas_seen_mask) & 7U);

    u32 cur_hm = e.hm;
    u32 cur_hp = e.hp;
    u32 cur_hs = e.hs;
    u32 cur_hz = e.hz;
    if (rii_disc_rewrite && e.last_self_tsumo >= 0) {
        swar_sub_t37(cur_hm, cur_hp, cur_hs, cur_hz, static_cast<int>(e.last_self_tsumo));
    }

    const int T = tsumos_left;
    // Exact Pass-4A pruning: when cur_sh in {2, 3} and T < cur_sh, all tp/wp/ev are identically 0.
    const bool need_tree = (cur_sh <= 3) && !((cur_sh == 2 && T < 2) || (cur_sh == 3 && T < 3));
    if (need_tree) {
        compute_meld_info(e, ctx.dora34, static_cast<int>((cur_hz >> 24U) & 7U), ctx.meld_info);
        for (int t = 0; t < T; ++t) {
            const float denom = static_cast<float>(n_left - t);
            const float inv_d = (denom > 0.0F) ? (1.0F / denom) : 0.0F;
            tsumo_p_buf[0][t] = 1.0F * inv_d;
            tsumo_p_buf[1][t] = 2.0F * inv_d;
            tsumo_p_buf[2][t] = 3.0F * inv_d;
            tsumo_p_buf[3][t] = 4.0F * inv_d;
        }
        if (ctx.use_cache) {
            cache.bump_gen();
        }
    }

    auto compute_req =
        [&](u32 hm, u32 hp, u32 hs, u32 hz, int sh_b, u64& rmask, int& rcnt) noexcept {
            ShantenBase6 sb{};
            shanten_base_init(tables, hm, hp, hs, hz, len_div3, sb);
            u64 m = 0ULL;
            int tot = 0;
            for (int f = 0; f < 34; ++f) {
                if (ctx.cur_wall[f] == 0U) {
                    continue;
                }
                const int hc = swar_cnt(hm, hp, hs, hz, f);
                if (hc < 4 && shanten_inc_1tile(tables, sb, f, hc, 1, len_div3) < sh_b) {
                    m |= (1ULL << static_cast<u32>(f));
                    tot += static_cast<int>(ctx.cur_wall[f]);
                }
            }
            rmask = m;
            rcnt = tot;
        };

    SpCandSummary cands[kMaxCandsPerSlot];
    int nc = 0;
    if (sp_can_disc) {
        ShantenBase6 sb_root{};
        shanten_base_init(tables, cur_hm, cur_hp, cur_hs, cur_hz, len_div3, sb_root);
        for (int f = 0; f < 34 && nc < kMaxCandsPerSlot; ++f) {
            const int cnt = swar_cnt(cur_hm, cur_hp, cur_hs, cur_hz, f);
            if (cnt <= 0) {
                continue;
            }
            const auto fu = static_cast<std::size_t>(f);
            const int s_f = static_cast<int>(kFaceSuit[fu]);
            const int new_code = sb_root.code[s_f] - kFaceGroupDelta[fu];
            const u32 new_w = tables.shanten[new_code];
            const int sh_a = shanten_inc_1tile_from_word(sb_root, f, cnt, -1, len_div3, new_w);
            const bool sdown = (sh_a > cur_sh);
            if (cur_sh <= 3 && sdown) {
                continue;
            }
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            int t37 = f;
            if (suit5 >= 0 && cnt == 1 && (((cur_hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                t37 = 34 + suit5;
            }
            SpCandSummary& cs = cands[nc++];
            cs = SpCandSummary{};
            cs.t37 = static_cast<u8>(t37);
            cs.shanten_down = sdown ? 1U : 0U;

            u32 dm = cur_hm;
            u32 dp = cur_hp;
            u32 ds = cur_hs;
            u32 dz = cur_hz;
            swar_sub_t37(dm, dp, ds, dz, t37);
            u64 rmask = 0ULL;
            int rcnt = 0;
            if (need_tree) {
                sp_eval_draw(
                    ctx,
                    dm,
                    dp,
                    ds,
                    dz,
                    0xFFFFFFFFU,
                    cur_sh,
                    0,
                    cs.tp,
                    cs.wp,
                    cs.ev,
                    &rmask,
                    &rcnt,
                    &sb_root,
                    f,
                    cnt,
                    -1,
                    new_w
                );
                if (cur_sh == 0) {
                    for (int t = 0; t < T; ++t) {
                        cs.tp[t] = 1.0F;
                    }
                }
            } else {
                compute_req(dm, dp, ds, dz, cur_sh + (sdown ? 1 : 0), rmask, rcnt);
            }
            cs.req_face_mask = rmask;
            cs.n_req_tiles = static_cast<u8>(rcnt);
        }
    } else {
        nc = 1;
        SpCandSummary& cs = cands[0];
        cs = SpCandSummary{};
        cs.t37 = rii_disc_rewrite ? static_cast<u8>(e.last_self_tsumo) : 37U;
        cs.shanten_down = 0U;
        u64 rmask = 0ULL;
        int rcnt = 0;
        if (need_tree) {
            sp_eval_draw(
                ctx,
                cur_hm,
                cur_hp,
                cur_hs,
                cur_hz,
                0xFFFFFFFFU,
                cur_sh,
                0,
                cs.tp,
                cs.wp,
                cs.ev,
                &rmask,
                &rcnt
            );
            if (cur_sh == 0) {
                for (int t = 0; t < T; ++t) {
                    cs.tp[t] = 1.0F;
                }
            }
        } else {
            compute_req(cur_hm, cur_hp, cur_hs, cur_hz, cur_sh, rmask, rcnt);
        }
        cs.req_face_mask = rmask;
        cs.n_req_tiles = static_cast<u8>(rcnt);
    }

    emit_sp_cand_channels(cands, nc, cur_sh, T, can_disc_orig, w);
}

inline bool eval_rule_based_agari(
    const State& st,
    const ExtractedState& e,
    const Tables* tables
) noexcept;

inline void apply_agari_guard_mask_if_needed(
    const State& st,
    const ExtractedState& e,
    const Tables& tables,
    u8* out_mask46
) noexcept;

template <typename Writer>
inline void encode_mortal_single_writer(
    const State& st,
    const Tables& tables,
    MortalThreadCache& cache,
    Writer& w,
    u8* out_mask46,
    bool at_kan_select,
    bool riichi_step2,
    bool apply_agari_guard_mask = false
) noexcept {
    ObsScratch& sm = cache.obs_scratch;
    extract_mortal_state(st, &tables, at_kan_select, false, sm, out_mask46);
    compute_discard_features(tables, sm);

    w.zero_all();
    emit_base_obs(st, sm, at_kan_select, w);
    run_sp_tables(sm.ext, tables, cache, w);

    if (riichi_step2) {
        const u64 rm = sm.ext.riichi_discard_aka_mask;
        for (int f = 0; f < 34; ++f) {
            const bool ok = (((rm >> static_cast<u32>(f)) & 1ULL) != 0ULL) ||
                (f == 4 && ((rm >> 34U) & 1ULL) != 0ULL) ||
                (f == 13 && ((rm >> 35U) & 1ULL) != 0ULL) ||
                (f == 22 && ((rm >> 36U) & 1ULL) != 0ULL);
            w.assign(874, f, ok ? 1.0F : 0.0F);
        }
        w.fill(878, 1.0F);
        w.fill(879, 0.0F);
        w.fill(885, 0.0F);
        w.fill(886, 0.0F);
        w.fill(887, 0.0F);
        w.fill(888, 0.0F);
        std::memset(out_mask46, 0, kMortalActSpace);
        for (int t = 0; t < 37; ++t) {
            if (((rm >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                out_mask46[t] = 1U;
            }
        }
    } else if (apply_agari_guard_mask && !at_kan_select) {
        apply_agari_guard_mask_if_needed(st, sm.ext, tables, out_mask46);
    }
    w.flush();
}

template <bool kNlc>
inline void encode_mortal_single_impl(
    const State& st,
    const Tables& tables,
    MortalThreadCache& cache,
    float* out_obs,
    u8* out_mask46,
    bool at_kan_select,
    bool riichi_step2,
    bool apply_agari_guard_mask = false
) noexcept {
    ObsWriter<kNlc> w{out_obs};
    encode_mortal_single_writer(
        st,
        tables,
        cache,
        w,
        out_mask46,
        at_kan_select,
        riichi_step2,
        apply_agari_guard_mask
    );
}

inline void encode_mortal_single_packed_impl(
    const State& st,
    const Tables& tables,
    MortalThreadCache& cache,
    u32* out_bin,
    float* out_cont,
    u8* out_mask46,
    bool at_kan_select,
    bool riichi_step2,
    bool apply_agari_guard_mask = false
) noexcept {
    ObsWriterPacked w{};
    w.out_bin = out_bin;
    w.out_cont = out_cont;
    encode_mortal_single_writer(
        st,
        tables,
        cache,
        w,
        out_mask46,
        at_kan_select,
        riichi_step2,
        apply_agari_guard_mask
    );
}

// Exact official Mortal 0308 rule_based_agari_guard (libriichi agent_helper.rs:272-368).
// Works identically with tables != nullptr (yaku_evaluate) OR tables == nullptr (cached MahCu yaku).
inline bool eval_rule_based_agari(
    const State& st,
    const ExtractedState& e,
    const Tables* tables
) noexcept {
    const bool is_all_last = (e.round_idx >= 7);
    const bool is_oya = (e.oya_rel == 0U);
    if (!is_all_last || is_oya || e.rank < 3U) {
        return true;
    }
    if (e.bakaze == 29U) {
        if (e.kyoku < 3U) {
            return true;
        }
    } else {
        if (e.scores_rel[0] < 30000 && e.scores_rel[1] < 30000 && e.scores_rel[2] < 30000 &&
            e.scores_rel[3] < 30000) {
            return true;
        }
    }

    const bool is_ron = ((e.flags & kMfCanRon) != 0U) && ((e.flags & kMfCanTsumo) == 0U);
    const int win_t37 =
        is_ron ? static_cast<int>(e.last_kawa_tile) : static_cast<int>(e.last_self_tsumo);
    const int win_f = (win_t37 >= 0) ? to_tile_type(win_t37) : 0;

    u8 full_cnt[34];
    u8 seen_copy[34];
    i8 dora_buf[34];
    for (int f = 0; f < 34; ++f) {
        full_cnt[f] =
            static_cast<u8>(swar_cnt(e.hm, e.hp, e.hs, e.hz, f) + ((is_ron && f == win_f) ? 1 : 0));
        seen_copy[f] = e.tiles_seen[f];
        dora_buf[f] = static_cast<i8>(e.dora_factor[f]);
    }
    for (int k = 0; k < static_cast<int>(e.n_ankans) && k < 4; ++k) {
        full_cnt[e.ankan_tiles[k]] = static_cast<u8>(full_cnt[e.ankan_tiles[k]] + 4U);
    }

    int opt_ura_fan = 0;
    if ((e.flags2 & kMf2RiichiAcc) != 0U) {
        int left_ura = static_cast<int>(e.n_dora_ind);
        for (int want = 4; want >= 1 && left_ura > 0; --want) {
            for (int f = 0; f < 34 && left_ura > 0; ++f) {
                if (static_cast<int>(full_cnt[f]) != want) {
                    continue;
                }
                const int ind_f = dora_prev(f);
                while (left_ura > 0 && seen_copy[ind_f] < 4U) {
                    ++seen_copy[ind_f];
                    ++dora_buf[f];
                    opt_ura_fan += want;
                    --left_ura;
                }
            }
        }
    }

    int fan = 0;
    int fu = 0;
    bool is_yak = false;
    if (tables != nullptr) {
        u32 hm = e.hm;
        u32 hp = e.hp;
        u32 hs = e.hs;
        u32 hz = e.hz;
        if (!is_ron && win_t37 >= 0) {
            swar_sub_t37(hm, hp, hs, hz, win_t37);
        }
        i8 h37_buf[37];
        swar_to_h37(hm, hp, hs, hz, h37_buf);
        const int mc = static_cast<int>((e.hz >> 24U) & 7U);
        const YakuValue yv = yaku_evaluate(
            *tables,
            h37_buf,
            e.melds,
            mc,
            win_t37,
            (e.flags2 & kMf2RiichiAcc) != 0U,
            is_ron,
            static_cast<int>(e.bakaze) - 27,
            static_cast<int>(e.jikaze) - 27,
            dora_buf,
            true,
            nullptr,
            false
        );
        fan = yv.fan;
        fu = yv.fu;
        is_yak = (fu == 0 && yv.has_yaku);
    } else {
        const int self = static_cast<int>(e.self_seat);
        const bool has_yaku = st.players.has_yaku[self][kWinCurrentTile];
        fu = static_cast<int>(st.players.fu[self][kWinCurrentTile]);
        fan = static_cast<int>(st.players.fan[self][kWinCurrentTile]);
        is_yak = (fu == 0 && has_yaku);
        if (!is_yak && (e.flags2 & kMf2RiichiAcc) != 0U) {
            int actual_ura_fan = 0;
            for (int d = 0; d < static_cast<int>(e.n_dora_ind) && d < kMaxDoraIndicators; ++d) {
                const int ui = static_cast<int>(st.round.ura_dora_indicators[d]);
                if (ui >= 0 && ui < 37) {
                    actual_ura_fan += static_cast<int>(full_cnt[dora_next(to_tile_type(ui))]);
                }
            }
            fan = fan - actual_ura_fan + opt_ura_fan;
        }
    }

    if (!is_yak) {
        if ((e.flags2 & kMf2IsIppatsu) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U) {
            ++fan;
        }
        if ((e.flags2 & kMf2CanWRiichi) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U) {
            ++fan;
        }
        if (is_ron) {
            if ((e.flags3 & kMf3RobbingKan) != 0U) {
                ++fan;
            } else if ((e.flags2 & kMf2IsHaitei) != 0U) {
                ++fan;
            }
        } else {
            if ((e.flags2 & kMf2CanAfterKan) != 0U) {
                ++fan;
            } else if ((e.flags2 & kMf2IsHaitei) != 0U) {
                ++fan;
            }
        }
    }

    MortalPoint mp = is_yak ? point_from_base(false, 8000 * ((fan > 0) ? fan : 1))
                            : point_calc(false, (fu > 0) ? fu : 30, (fan > 0) ? fan : 1);
    if ((e.flags3 & kMf3FirstTurnTenhou) != 0U && !is_ron) {
        mp = point_from_base(false, 8000);
    }

    i32 sc0 = e.scores_rel[0];
    i32 sc1 = e.scores_rel[1];
    i32 sc2 = e.scores_rel[2];
    i32 sc3 = e.scores_rel[3];
    const int kyo = static_cast<int>(e.kyotaku) * 1000;
    const int hnb = static_cast<int>(e.honba);
    if (is_ron) {
        const int tgt = static_cast<int>(e.target_rel & 3U);
        const int delta = mp.ron + hnb * 300;
        sc0 += mp.ron + kyo + hnb * 300;
        if (tgt == 0) {
            sc0 -= delta;
        } else if (tgt == 1) {
            sc1 -= delta;
        } else if (tgt == 2) {
            sc2 -= delta;
        } else {
            sc3 -= delta;
        }
    } else {
        const int oya = static_cast<int>(e.oya_rel);
        sc0 += mp.tsumo_total + kyo + hnb * 300;
        sc1 -= ((oya == 1) ? mp.tsumo_oya : mp.tsumo_ko) + hnb * 100;
        sc2 -= ((oya == 2) ? mp.tsumo_oya : mp.tsumo_ko) + hnb * 100;
        sc3 -= ((oya == 3) ? mp.tsumo_oya : mp.tsumo_ko) + hnb * 100;
    }
    if (sc0 < 30000 && sc1 < 30000 && sc2 < 30000 && sc3 < 30000) {
        return true;
    }
    int new_rk = 0;
    if (sc1 > sc0 || (sc1 == sc0 && e.init_wind_rel[1] < e.init_wind_rel[0])) {
        ++new_rk;
    }
    if (sc2 > sc0 || (sc2 == sc0 && e.init_wind_rel[2] < e.init_wind_rel[0])) {
        ++new_rk;
    }
    if (sc3 > sc0 || (sc3 == sc0 && e.init_wind_rel[3] < e.init_wind_rel[0])) {
        ++new_rk;
    }
    return new_rk < 3;
}

inline void apply_agari_guard_mask_if_needed(
    const State& st,
    const ExtractedState& e,
    const Tables& tables,
    u8* out_mask46
) noexcept {
    if (out_mask46[43] == 0U || e.round_idx < 7U || e.oya_rel == 0U || e.rank < 3U) {
        return;
    }
    if (!eval_rule_based_agari(st, e, &tables)) {
        bool has_alt = false;
        for (int k = 0; k < kMortalActSpace; ++k) {
            if (k != 43 && out_mask46[k] != 0U) {
                has_alt = true;
                break;
            }
        }
        if (has_alt) {
            out_mask46[43] = 0U;
        }
    }
}

inline u64 compute_riichi_discard_mask(const ExtractedState& e, const Tables* tables) noexcept {
    u64 rii_d = 0ULL;
    const int len_div3 = static_cast<int>(e.len_div3);
    if (tables != nullptr) {
        ShantenBase6 sb{};
        shanten_base_init(*tables, e.hm, e.hp, e.hs, e.hz, len_div3, sb);
        for (int t = 0; t < 37; ++t) {
            if (((e.discard_cand_aka_mask >> static_cast<u32>(t)) & 1ULL) == 0ULL) {
                continue;
            }
            const int f = to_tile_type(t);
            const int c = swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
            if (c > 0 && shanten_inc_1tile(*tables, sb, f, c, -1, len_div3) <= 0) {
                rii_d |= (1ULL << static_cast<u32>(t));
            }
        }
    } else {
        for (int t = 0; t < 37; ++t) {
            if (((e.discard_cand_aka_mask >> static_cast<u32>(t)) & 1ULL) == 0ULL) {
                continue;
            }
            const int f = to_tile_type(t);
            if (swar_cnt(e.hm, e.hp, e.hs, e.hz, f) <= 0) {
                continue;
            }
            u32 tm = e.hm;
            u32 tp = e.hp;
            u32 ts = e.hs;
            u32 tz = e.hz;
            swar_add(tm, tp, ts, tz, f, -1);
            if (is_tenpai_no_tables(tm, tp, ts, tz, len_div3)) {
                rii_d |= (1ULL << static_cast<u32>(t));
            }
        }
    }
    return rii_d;
}

}  // namespace detail

inline void encode_mortal_single(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalThreadCache& cache,
    float* out_obs_nlc_or_nchw,
    std::uint8_t* out_mask46,
    bool at_kan_select = false,
    bool nlc_layout = true
) noexcept {
    if (out_obs_nlc_or_nchw == nullptr || out_mask46 == nullptr) {
        return;
    }
    if (nlc_layout) {
        detail::encode_mortal_single_impl<true>(
            st,
            tables,
            cache,
            out_obs_nlc_or_nchw,
            out_mask46,
            at_kan_select,
            false
        );
    } else {
        detail::encode_mortal_single_impl<false>(
            st,
            tables,
            cache,
            out_obs_nlc_or_nchw,
            out_mask46,
            at_kan_select,
            false
        );
    }
}

inline void encode_mortal_single_ext(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalThreadCache& cache,
    float* out_obs_nlc_or_nchw,
    std::uint8_t* out_mask46,
    bool at_kan_select = false,
    bool riichi_step2 = false,
    bool nlc_layout = true,
    bool apply_agari_guard_mask = false
) noexcept {
    if (out_obs_nlc_or_nchw == nullptr || out_mask46 == nullptr) {
        return;
    }
    if (nlc_layout) {
        detail::encode_mortal_single_impl<true>(
            st,
            tables,
            cache,
            out_obs_nlc_or_nchw,
            out_mask46,
            at_kan_select,
            riichi_step2,
            apply_agari_guard_mask
        );
    } else {
        detail::encode_mortal_single_impl<false>(
            st,
            tables,
            cache,
            out_obs_nlc_or_nchw,
            out_mask46,
            at_kan_select,
            riichi_step2,
            apply_agari_guard_mask
        );
    }
}

// Lossless bit-packed single-state encoder writing uint32[34, 30] binary bitplanes +
// float32[34, 81] continuous channels (9.12x smaller output traffic, 0.000000e+00 diff).
inline void encode_mortal_packed_single(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalThreadCache& cache,
    std::uint32_t* out_bin_34x30,
    float* out_cont_34x81,
    std::uint8_t* out_mask46,
    bool at_kan_select = false,
    bool riichi_step2 = false,
    bool apply_agari_guard_mask = false
) noexcept {
    if (out_bin_34x30 == nullptr || out_cont_34x81 == nullptr || out_mask46 == nullptr) {
        return;
    }
    detail::encode_mortal_single_packed_impl(
        st,
        tables,
        cache,
        out_bin_34x30,
        out_cont_34x81,
        out_mask46,
        at_kan_select,
        riichi_step2,
        apply_agari_guard_mask
    );
}

// Fast exact shanten/turn classifier (no history replay) for sh==3 parallel splitting & LPT.
// Matches `extract_mortal_state + compute_discard_features` identically for all `rt_sh >= 1`.
inline void mortal_classify_sp_slot(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    int& out_rt_sh,
    int& out_T,
    int& out_len_div3
) noexcept {
    const int self = static_cast<int>(st.current_player) & 3;
    const int last_p = static_cast<int>(st.round.last_player);
    const int target = static_cast<int>(st.round.target);
    const int target_rel = (last_p >= 0) ? ((last_p - self + 4) & 3) : 0;
    const int last_self_tsumo = (target < 0) ? static_cast<int>(st.round.last_draw) : -1;
    const int tiles_left = mahcu::clamp_int(
        static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1,
        0,
        70
    );

    mahcu::u32 hm = 0U;
    mahcu::u32 hp = 0U;
    mahcu::u32 hs = 0U;
    mahcu::u32 hz = 0U;
    detail::pack_player_swar_hand(st, self, hm, hp, hs, hz);
    const int mc_self = static_cast<int>((hz >> 24U) & 7U);
    const int len_div3 = (mc_self <= 4) ? (4 - mc_self) : 0;
    out_len_div3 = len_div3;

    mahcu::u64 disc_aka = 0ULL;
    for (int t = 0; t < 37; ++t) {
        if (st.legal_action_mask[t] != 0U) {
            disc_aka |= (1ULL << static_cast<mahcu::u32>(t));
        }
    }
    if (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U && last_self_tsumo >= 0) {
        disc_aka |= (1ULL << static_cast<mahcu::u32>(last_self_tsumo));
    }
    for (int s = 0; s < 3; ++s) {
        const int f5 = s * 9 + 4;
        if (((hz >> static_cast<mahcu::u32>(21 + s)) & 1U) != 0U &&
            detail::swar_cnt(hm, hp, hs, hz, f5) == 1) {
            disc_aka &= ~(1ULL << static_cast<mahcu::u32>(f5));
        }
    }
    const bool can_disc = (disc_aka != 0ULL);

    int tsumos_left = 0;
    if (tiles_left >= 4) {
        if (can_disc) {
            tsumos_left = tiles_left / 4;
        } else {
            const int off = 4 - target_rel;
            const int rem = (tiles_left > off) ? (tiles_left - off) : 0;
            tsumos_left = rem / 4;
        }
        if (tsumos_left > kMortalMaxSpTurns) {
            tsumos_left = kMortalMaxSpTurns;
        }
    }
    out_T = tsumos_left;

    mahcu::u32 h3n1_m = hm;
    mahcu::u32 h3n1_p = hp;
    mahcu::u32 h3n1_s = hs;
    mahcu::u32 h3n1_z = hz;
    if (last_self_tsumo >= 0) {
        detail::swar_sub_t37(h3n1_m, h3n1_p, h3n1_s, h3n1_z, last_self_tsumo);
    }
    const int st_sh = (can_disc && last_self_tsumo < 0)
        ? detail::shanten_swar(tables, hm, hp, hs, hz, len_div3)
        : detail::shanten_swar(tables, h3n1_m, h3n1_p, h3n1_s, h3n1_z, len_div3);
    const int e_sh = (st_sh < 0) ? 0 : st_sh;

    int rt_sh = e_sh;
    if (can_disc && (e_sh == 2 || e_sh == 3 || e_sh == 4) && tsumos_left >= 2) {
        detail::ShantenBase6 sb{};
        detail::shanten_base_init(tables, hm, hp, hs, hz, len_div3, sb);
        for (int f = 0; f < 34; ++f) {
            const int c = detail::swar_cnt(hm, hp, hs, hz, f);
            if (c <= 0) {
                continue;
            }
            const bool has_cand = (((disc_aka >> static_cast<mahcu::u32>(f)) & 1ULL) != 0ULL) ||
                (f == 4 && ((disc_aka >> 34U) & 1ULL) != 0ULL) ||
                (f == 13 && ((disc_aka >> 35U) & 1ULL) != 0ULL) ||
                (f == 22 && ((disc_aka >> 36U) & 1ULL) != 0ULL);
            if (has_cand && detail::shanten_inc_1tile(tables, sb, f, c, -1, len_div3) < e_sh) {
                rt_sh = e_sh - 1;
                break;
            }
        }
    }
    out_rt_sh = rt_sh;
}

// Depth-1 draw-split scratch for a single sh==3 candidate (`!sp_can_disc` or `nc < 6`).
struct alignas(64) MortalSh3Depth1Cand {
    mahcu::u32 hm = 0U;
    mahcu::u32 hp = 0U;
    mahcu::u32 hs = 0U;
    mahcu::u32 hz = 0U;
    mahcu::u8 item_t37[37] = {};
    mahcu::u8 item_cnt[37] = {};
    int n_items = 0;
    int sum_req = 0;
    mahcu::u64 rmask = 0ULL;
    float item_tp[37][kMortalMaxSpTurns] = {};
    float item_wp[37][kMortalMaxSpTurns] = {};
    float item_ev[37][kMortalMaxSpTurns] = {};
};

// Reusable per-hand state for fine-grained parallel sh==3 SP execution (bit-exact with single).
struct MortalSh3Job {
    int slot = 0;
    int lane = 0;
    int T = 0;
    int n_left = 0;
    int len_div3 = 0;
    int prev_w = 0;
    int seat_w = 0;
    mahcu::u8 cur_wall[34] = {};
    mahcu::i8 dora34[34] = {};
    mahcu::u8 cur_aka_wall = 0U;
    bool can_disc_orig = false;
    bool sp_can_disc = false;
    bool calc_haitei = false;
    bool is_oya = false;
    bool assume_riichi = false;
    bool calc_w_riichi = false;
    bool depth1_split = false;
    bool fallback_only = false;
    detail::SpMeldInfo meld_info{};
    float tsumo_p[4][kMortalMaxSpTurns] = {};
    int nc = 0;
    detail::SpCandSummary cands[detail::kMaxCandsPerSlot] = {};
    mahcu::u32 cand_hm[detail::kMaxCandsPerSlot] = {};
    mahcu::u32 cand_hp[detail::kMaxCandsPerSlot] = {};
    mahcu::u32 cand_hs[detail::kMaxCandsPerSlot] = {};
    mahcu::u32 cand_hz[detail::kMaxCandsPerSlot] = {};
    int depth1_cand_base = -1;
    detail::ObsScratch sm{};
};

struct MortalSh3Task {
    int job_idx = 0;
    int cand_idx = 0;
    int item_idx = -1;  // -1: full cand sp_eval_draw(sh=3,0); >=0: depth-1 sp_eval_discard(sh=2,1)
};

// Phase A: parallel extraction + meld/tsumo_p + root candidate list for one sh==3 hand.
inline void mortal_sh3_prep_job(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    int slot,
    int lane,
    std::uint8_t* out_mask46,
    MortalSh3Job& job
) noexcept {
    job.slot = slot;
    job.lane = lane;
    job.nc = 0;
    job.n_left = 0;
    job.depth1_split = false;
    job.fallback_only = false;
    job.depth1_cand_base = -1;

    detail::extract_mortal_state(st, &tables, false, false, job.sm, out_mask46);
    detail::compute_discard_features(tables, job.sm);
    const detail::ExtractedState& e = job.sm.ext;

    const bool can_disc_orig = (e.flags & detail::kMfCanDiscard) != 0U;
    int tsumos_left = 0;
    bool calc_haitei = false;
    if (can_disc_orig) {
        tsumos_left = static_cast<int>(e.tiles_left) / 4;
        calc_haitei = (static_cast<int>(e.tiles_left) % 4 == 0);
    } else {
        const int off = 4 - static_cast<int>(e.target_rel);
        const int rem =
            (static_cast<int>(e.tiles_left) > off) ? (static_cast<int>(e.tiles_left) - off) : 0;
        tsumos_left = rem / 4;
        calc_haitei = (rem % 4 == 0);
    }
    if (tsumos_left > kMortalMaxSpTurns) {
        tsumos_left = kMortalMaxSpTurns;
    }

    job.T = tsumos_left;
    job.can_disc_orig = can_disc_orig;
    job.calc_haitei = calc_haitei;
    if (e.tiles_left < 4U || e.real_time_shanten < 0 || tsumos_left < 1) {
        job.fallback_only = true;
        return;
    }

    const bool rii_disc_rewrite = can_disc_orig && ((e.flags2 & detail::kMf2RiichiAcc) != 0U);
    const bool sp_can_disc = can_disc_orig && !rii_disc_rewrite;
    const int len_div3 = static_cast<int>(e.len_div3);

    job.sp_can_disc = sp_can_disc;
    job.len_div3 = len_div3;
    job.prev_w = static_cast<int>(e.bakaze) - 27;
    job.seat_w = static_cast<int>(e.jikaze) - 27;
    job.is_oya = (e.oya_rel == 0U);
    job.assume_riichi = ((e.flags2 & detail::kMf2IsMenzen) != 0U) && (e.scores_rel[0] >= 1000);
    job.calc_w_riichi = sp_can_disc && ((e.flags2 & detail::kMf2CanWRiichi) != 0U);

    int n_left = 0;
    for (int f = 0; f < 34; ++f) {
        const int wf = (e.tiles_seen[f] < 4U) ? (4 - static_cast<int>(e.tiles_seen[f])) : 0;
        job.cur_wall[f] = static_cast<mahcu::u8>(wf);
        job.dora34[f] = static_cast<mahcu::i8>(e.dora_factor[f]);
        n_left += wf;
    }
    job.n_left = n_left;
    if (n_left <= 0) {
        return;
    }
    job.cur_aka_wall = static_cast<mahcu::u8>((~e.akas_seen_mask) & 7U);

    mahcu::u32 cur_hm = e.hm;
    mahcu::u32 cur_hp = e.hp;
    mahcu::u32 cur_hs = e.hs;
    mahcu::u32 cur_hz = e.hz;
    if (rii_disc_rewrite && e.last_self_tsumo >= 0) {
        detail::swar_sub_t37(cur_hm, cur_hp, cur_hs, cur_hz, static_cast<int>(e.last_self_tsumo));
    }

    detail::compute_meld_info(e, job.dora34, static_cast<int>((cur_hz >> 24U) & 7U), job.meld_info);
    for (int t = 0; t < tsumos_left; ++t) {
        const float denom = static_cast<float>(n_left - t);
        const float inv_d = (denom > 0.0F) ? (1.0F / denom) : 0.0F;
        job.tsumo_p[0][t] = 1.0F * inv_d;
        job.tsumo_p[1][t] = 2.0F * inv_d;
        job.tsumo_p[2][t] = 3.0F * inv_d;
        job.tsumo_p[3][t] = 4.0F * inv_d;
    }

    int nc = 0;
    if (sp_can_disc) {
        detail::ShantenBase6 sb_root{};
        detail::shanten_base_init(tables, cur_hm, cur_hp, cur_hs, cur_hz, len_div3, sb_root);
        for (int f = 0; f < 34 && nc < detail::kMaxCandsPerSlot; ++f) {
            const int cnt = detail::swar_cnt(cur_hm, cur_hp, cur_hs, cur_hz, f);
            if (cnt <= 0) {
                continue;
            }
            const int sh_a = detail::shanten_inc_1tile(tables, sb_root, f, cnt, -1, len_div3);
            if (sh_a > 3) {
                continue;
            }
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            int t37 = f;
            if (suit5 >= 0 && cnt == 1 &&
                (((cur_hz >> static_cast<mahcu::u32>(21 + suit5)) & 1U) != 0U)) {
                t37 = 34 + suit5;
            }
            detail::SpCandSummary& cs = job.cands[nc];
            cs = detail::SpCandSummary{};
            cs.t37 = static_cast<mahcu::u8>(t37);
            cs.shanten_down = 0U;

            mahcu::u32 dm = cur_hm;
            mahcu::u32 dp = cur_hp;
            mahcu::u32 ds = cur_hs;
            mahcu::u32 dz = cur_hz;
            detail::swar_sub_t37(dm, dp, ds, dz, t37);
            job.cand_hm[nc] = dm;
            job.cand_hp[nc] = dp;
            job.cand_hs[nc] = ds;
            job.cand_hz[nc] = dz;
            ++nc;
        }
    } else {
        nc = 1;
        detail::SpCandSummary& cs = job.cands[0];
        cs = detail::SpCandSummary{};
        cs.t37 = rii_disc_rewrite ? static_cast<mahcu::u8>(e.last_self_tsumo) : 37U;
        cs.shanten_down = 0U;
        job.cand_hm[0] = cur_hm;
        job.cand_hp[0] = cur_hp;
        job.cand_hs[0] = cur_hs;
        job.cand_hz[0] = cur_hz;
    }
    job.nc = nc;
    job.depth1_split = (!sp_can_disc) || (nc < 6);
}

// Precompute depth-0 improving draws (`item_t37/item_cnt/rmask/sum_req`) for depth-1 splitting.
inline void mortal_sh3_prep_depth1_cand(
    const mahcu::Tables& tables,
    MortalSh3Job& job,
    int ci,
    MortalSh3Depth1Cand& d1
) noexcept {
    const mahcu::u32 hm = job.cand_hm[ci];
    const mahcu::u32 hp = job.cand_hp[ci];
    const mahcu::u32 hs = job.cand_hs[ci];
    const mahcu::u32 hz = job.cand_hz[ci];
    d1.hm = hm;
    d1.hp = hp;
    d1.hs = hs;
    d1.hz = hz;

    detail::ShantenBase6 sb{};
    detail::shanten_base_init(tables, hm, hp, hs, hz, job.len_div3, sb);
    int n_items = 0;
    int sum_req = 0;
    mahcu::u64 rmask = 0ULL;
    const mahcu::u32 hand_words[4] = {hm, hp, hs, hz};
    for (int s = 0; s < 4; ++s) {
        mahcu::u32 w = hand_words[s];
        const int n_f = (s < 3) ? 9 : 7;
        const int base_f = s * 9;
        for (int r = 0; r < n_f; ++r) {
            const int c = static_cast<int>(w & 7U);
            w >>= 3U;
            const int f = base_f + r;
            const int w_cnt = static_cast<int>(job.cur_wall[f]);
            if (w_cnt <= 0 || c >= 4 ||
                detail::shanten_inc_1tile(tables, sb, f, c, 1, job.len_div3) != 2) {
                continue;
            }
            rmask |= (1ULL << static_cast<mahcu::u32>(f));
            sum_req += w_cnt;
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            if (suit5 >= 0 && ((job.cur_aka_wall >> static_cast<mahcu::u32>(suit5)) & 1U) != 0U) {
                if (w_cnt >= 2) {
                    d1.item_t37[n_items] = static_cast<mahcu::u8>(f);
                    d1.item_cnt[n_items] = static_cast<mahcu::u8>(w_cnt - 1);
                    ++n_items;
                }
                d1.item_t37[n_items] = static_cast<mahcu::u8>(34 + suit5);
                d1.item_cnt[n_items] = 1U;
                ++n_items;
            } else {
                d1.item_t37[n_items] = static_cast<mahcu::u8>(f);
                d1.item_cnt[n_items] = static_cast<mahcu::u8>(w_cnt);
                ++n_items;
            }
        }
    }
    d1.n_items = n_items;
    d1.sum_req = sum_req;
    d1.rmask = rmask;
    job.cands[ci].req_face_mask = rmask;
    job.cands[ci].n_req_tiles = static_cast<mahcu::u8>(sum_req);
}

// Phase B worker: executes one sh==3 candidate or depth-1 item task using worker's private cache.
inline void mortal_sh3_run_task(
    const mahcu::Tables& tables,
    MortalThreadCache& cache,
    MortalSh3Job& job,
    MortalSh3Depth1Cand* d1_cands,
    const MortalSh3Task& task,
    int& worker_last_job_idx
) noexcept {
    if (worker_last_job_idx != task.job_idx) {
        cache.bump_gen();
        worker_last_job_idx = task.job_idx;
    }

    mahcu::u8 local_wall[34];
    std::memcpy(local_wall, job.cur_wall, 34U);

    detail::SpCpuCtx ctx{};
    ctx.e = &job.sm.ext;
    ctx.tables = &tables;
    ctx.cache = &cache;
    ctx.meld_info = job.meld_info;
    ctx.tsumo_p = job.tsumo_p;
    ctx.not_tsumo_p = cache.sp_not_tsumo_p;
    ctx.cur_wall = local_wall;
    ctx.dora34 = job.dora34;
    ctx.cur_aka_wall = job.cur_aka_wall;
    ctx.n_left = job.n_left;
    ctx.T = job.T;
    ctx.root_sh = 3;
    ctx.len_div3 = job.len_div3;
    ctx.prev_w = job.prev_w;
    ctx.seat_w = job.seat_w;
    ctx.calc_haitei = job.calc_haitei;
    ctx.assume_riichi = job.assume_riichi;
    ctx.calc_w_riichi = job.calc_w_riichi;
    ctx.is_oya = job.is_oya;
    ctx.use_cache = true;

    const int ci = task.cand_idx;
    if (task.item_idx < 0) {
        detail::SpCandSummary& cs = job.cands[ci];
        mahcu::u64 rmask = 0ULL;
        int rcnt = 0;
        detail::sp_eval_draw(
            ctx,
            job.cand_hm[ci],
            job.cand_hp[ci],
            job.cand_hs[ci],
            job.cand_hz[ci],
            0xFFFFFFFFU,
            3,
            0,
            cs.tp,
            cs.wp,
            cs.ev,
            &rmask,
            &rcnt
        );
        cs.req_face_mask = rmask;
        cs.n_req_tiles = static_cast<mahcu::u8>(rcnt);
    } else {
        MortalSh3Depth1Cand& d1 = d1_cands[job.depth1_cand_base + ci];
        const int ii = task.item_idx;
        const int t37 = static_cast<int>(d1.item_t37[ii]);
        const int f = mahcu::to_tile_type(t37);
        mahcu::u32 nhm = d1.hm;
        mahcu::u32 nhp = d1.hp;
        mahcu::u32 nhs = d1.hs;
        mahcu::u32 nhz = d1.hz;
        detail::swar_add_t37(nhm, nhp, nhs, nhz, t37);
        const mahcu::u32 ndk =
            detail::insert_drawn_sorted(0xFFFFFFFFU, static_cast<mahcu::u8>(t37));
        if (static_cast<unsigned>(f) < 34U && ctx.cur_wall[f] > 0U) {
            ctx.cur_wall[f] = static_cast<mahcu::u8>(ctx.cur_wall[f] - 1U);
        }
        if (t37 >= 34 && t37 < 37) {
            ctx.cur_aka_wall &= static_cast<mahcu::u8>(~(1U << static_cast<mahcu::u32>(t37 - 34)));
        }
        detail::sp_eval_discard(
            ctx,
            nhm,
            nhp,
            nhs,
            nhz,
            ndk,
            2,
            1,
            d1.item_tp[ii],
            d1.item_wp[ii],
            d1.item_ev[ii]
        );
    }
}

namespace detail {

template <typename Writer>
inline void mortal_sh3_finalize_job_writer(
    const State& st,
    const Tables& tables,
    MortalSh3Job& job,
    const MortalSh3Depth1Cand* d1_cands,
    Writer& w,
    u8* out_mask46,
    bool apply_agari_guard_mask
) noexcept {
    if (job.depth1_split && job.depth1_cand_base >= 0 && job.n_left > 0 && !job.fallback_only) {
        const int T = job.T;
        for (int ci = 0; ci < job.nc; ++ci) {
            const MortalSh3Depth1Cand& d1 = d1_cands[job.depth1_cand_base + ci];
            SpCandSummary& cs = job.cands[ci];
            if (d1.n_items <= 0) {
                for (int t = 0; t < T; ++t) {
                    cs.tp[t] = 0.0F;
                    cs.wp[t] = 0.0F;
                    cs.ev[t] = 0.0F;
                }
                continue;
            }
            const int sreq_c = (d1.sum_req < 124) ? d1.sum_req : 123;
            float m_row[kMortalMaxSpTurns];
            float acc = 1.0F;
            m_row[0] = 1.0F;
            for (int j = 0; j + 1 < T; ++j) {
                const int num = job.n_left - sreq_c - j;
                const int den = job.n_left - j;
                if (num > 0 && den > 0) {
                    acc *= static_cast<float>(num) / static_cast<float>(den);
                    m_row[j + 1] = acc;
                } else {
                    acc = 0.0F;
                    m_row[j + 1] = 0.0F;
                }
            }
            float g_tp[kMortalMaxSpTurns] = {};
            float g_wp[kMortalMaxSpTurns] = {};
            float g_ev[kMortalMaxSpTurns] = {};
            for (int i = 0; i < d1.n_items; ++i) {
                const int cnt = static_cast<int>(d1.item_cnt[i]);
                const float* tp_row = job.tsumo_p[cnt - 1];
                const float* c_tp = d1.item_tp[i];
                const float* c_wp = d1.item_wp[i];
                const float* c_ev = d1.item_ev[i];
                for (int t = 0; t < T; ++t) {
                    const float m = m_row[t];
                    if (m <= 0.0F) {
                        break;
                    }
                    const float wt = tp_row[t] * m;
                    if (t + 1 < T) {
                        g_tp[t] += wt * c_tp[t + 1];
                        g_wp[t] += wt * c_wp[t + 1];
                        g_ev[t] += wt * c_ev[t + 1];
                    }
                }
            }
            float s_tp = 0.0F;
            float s_wp = 0.0F;
            float s_ev = 0.0F;
            for (int t = T - 1; t >= 0; --t) {
                s_tp += g_tp[t];
                s_wp += g_wp[t];
                s_ev += g_ev[t];
                const float m = m_row[t];
                if (m > 0.0F) {
                    const float inv_m = 1.0F / m;
                    cs.tp[t] = s_tp * inv_m;
                    cs.wp[t] = s_wp * inv_m;
                    cs.ev[t] = s_ev * inv_m;
                } else {
                    cs.tp[t] = 0.0F;
                    cs.wp[t] = 0.0F;
                    cs.ev[t] = 0.0F;
                }
            }
        }
    }

    w.zero_all();
    emit_base_obs(st, job.sm, false, w);
    if (job.fallback_only) {
        run_sp_fallback_ev(job.sm.ext, tables, w);
    } else if (job.n_left > 0) {
        emit_sp_cand_channels(job.cands, job.nc, 3, job.T, job.can_disc_orig, w);
    }
    if (apply_agari_guard_mask) {
        apply_agari_guard_mask_if_needed(st, job.sm.ext, tables, out_mask46);
    }
    w.flush();
}

}  // namespace detail

// Phase C: deterministic depth-1 reduction + packed obs emission for one sh==3 hand.
inline void mortal_sh3_finalize_job_packed(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalSh3Job& job,
    const MortalSh3Depth1Cand* d1_cands,
    std::uint32_t* out_bin_34x30,
    float* out_cont_34x81,
    std::uint8_t* out_mask46,
    bool apply_agari_guard_mask
) noexcept {
    detail::ObsWriterPacked w{};
    w.out_bin = out_bin_34x30;
    w.out_cont = out_cont_34x81;
    detail::mortal_sh3_finalize_job_writer(
        st,
        tables,
        job,
        d1_cands,
        w,
        out_mask46,
        apply_agari_guard_mask
    );
}

// Phase C: deterministic depth-1 reduction + unpacked NLC obs emission for one sh==3 hand.
inline void mortal_sh3_finalize_job_unpacked(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalSh3Job& job,
    const MortalSh3Depth1Cand* d1_cands,
    float* out_obs_nlc,
    std::uint8_t* out_mask46,
    bool apply_agari_guard_mask
) noexcept {
    detail::ObsWriter<true> w{out_obs_nlc};
    detail::mortal_sh3_finalize_job_writer(
        st,
        tables,
        job,
        d1_cands,
        w,
        out_mask46,
        apply_agari_guard_mask
    );
}

// Exact CPU unpacker from packed (uint32[34, 30], float32[34, 81]) -> NLC float32[34, 1012].
inline void unpack_mortal_packed_single_cpu(
    const std::uint32_t* in_bin_34x30,
    const float* in_cont_34x81,
    float* out_nlc_34x1012
) noexcept {
    if (in_bin_34x30 == nullptr || in_cont_34x81 == nullptr || out_nlc_34x1012 == nullptr) {
        return;
    }
    for (int col = 0; col < kMortalLen; ++col) {
        const std::uint32_t* b_row = in_bin_34x30 +
            static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalPackedBinWords);
        const float* c_row = in_cont_34x81 +
            static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalPackedContCh);
        float* dst =
            out_nlc_34x1012 + static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalInCh);
        for (int ch = 0; ch < kMortalInCh; ++ch) {
            const int bi =
                static_cast<int>(detail::kPackedChanMap.bin_idx[static_cast<std::size_t>(ch)]);
            if (bi >= 0) {
                dst[ch] = (((b_row[bi >> 5] >> static_cast<std::uint32_t>(bi & 31)) & 1U) != 0U)
                    ? 1.0F
                    : 0.0F;
            } else {
                const int ci =
                    static_cast<int>(detail::kPackedChanMap.cont_idx[static_cast<std::size_t>(ch)]);
                dst[ch] = c_row[ci];
            }
        }
    }
}

// Fast (~15 ns, zero history replay) quick-eval bypass check matching mortal_v4_obs.cu:906-919.
// Returns legal MahCu action id (>= 0) if bypassed (non-decision or forced single discard), else -1.
inline int mortal_try_quick_eval(const mahcu::State& st, bool enable_quick_eval = true) noexcept {
    const int self = static_cast<int>(st.current_player) & 3;
    const int target = static_cast<int>(st.round.target);
    const int last_self_tsumo = (target < 0) ? static_cast<int>(st.round.last_draw) : -1;

    mahcu::u64 disc_aka = 0ULL;
    for (int t = 0; t < 37; ++t) {
        if (st.legal_action_mask[t] != 0U) {
            disc_aka |= (1ULL << static_cast<mahcu::u32>(t));
        }
    }
    if (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U && last_self_tsumo >= 0) {
        disc_aka |= (1ULL << static_cast<mahcu::u32>(last_self_tsumo));
    }
    for (int s = 0; s < 3; ++s) {
        const int f5 = s * 9 + 4;
        if (st.players.hand_with_red[self][34 + s] > 0 && st.players.hand[self][f5] == 1) {
            disc_aka &= ~(1ULL << static_cast<mahcu::u32>(f5));
        }
    }

    const bool can_disc = (disc_aka != 0ULL);
    const bool is_non_dec = (st.legal_action_mask[mahcu::kActionDummy] != 0U) ||
        (!can_disc && st.legal_action_mask[mahcu::kActionKyuushu] != 0U);
    if (is_non_dec) {
        return (st.legal_action_mask[mahcu::kActionDummy] != 0U) ? mahcu::kActionDummy
                                                                 : mahcu::kActionKyuushu;
    }

    if (!enable_quick_eval || !can_disc || std::popcount(disc_aka) != 1) {
        return -1;
    }
    if (st.legal_action_mask[mahcu::kActionRiichi] != 0U ||
        st.legal_action_mask[mahcu::kActionTsumo] != 0U ||
        st.legal_action_mask[mahcu::kActionKyuushu] != 0U) {
        return -1;
    }
    for (int f = 0; f < 34; ++f) {
        if (st.legal_action_mask[37 + f] != 0U) {
            return -1;
        }
    }

    const int only_t = std::countr_zero(disc_aka);
    if (only_t == last_self_tsumo && st.legal_action_mask[mahcu::kActionTsumogiri] != 0U) {
        return mahcu::kActionTsumogiri;
    }
    if (st.legal_action_mask[only_t] != 0U) {
        return only_t;
    }
    return (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U) ? mahcu::kActionTsumogiri : only_t;
}

inline MortalDecodeResult mortal_decode_pass1(
    const mahcu::State& st,
    const float* q46,
    const std::uint8_t* mask46,
    bool enable_agari_guard = true,
    const mahcu::Tables* tables = nullptr
) noexcept {
    MortalDecodeResult res{};
    if (q46 == nullptr || mask46 == nullptr) {
        res.mahcu_action = mahcu::kActionPass;
        return res;
    }

    int m_act = -1;
    float best_q = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < kMortalActSpace; ++k) {
        if (mask46[k] != 0U) {
            if (m_act < 0 || q46[k] > best_q) {
                best_q = q46[k];
                m_act = k;
            }
        }
    }
    if (m_act < 0) {
        m_act = 45;
    }

    const int self = static_cast<int>(st.current_player) & 3;
    const int dealer = static_cast<int>(st.round.dealer) & 3;
    const int last_self_tsumo = (st.round.target < 0) ? static_cast<int>(st.round.last_draw) : -1;

    if (m_act == 43 && enable_agari_guard) {
        const bool is_all_last = (static_cast<int>(st.round.round) >= 7);
        const bool is_oya = (dealer == self);
        if (is_all_last && !is_oya) {
            int rk = 0;
            const mahcu::i32 s0 = st.round.score[self];
            const mahcu::i8 iw0 = st.round.init_wind[self];
            for (int rel = 1; rel < 4; ++rel) {
                const int ap = (self + rel) & 3;
                if (st.round.score[ap] > s0 ||
                    (st.round.score[ap] == s0 && st.round.init_wind[ap] < iw0)) {
                    ++rk;
                }
            }
            if (rk >= 3) {
                detail::ObsScratch sm{};
                detail::extract_mortal_state(st, tables, false, false, sm, nullptr);
                if (!detail::eval_rule_based_agari(st, sm.ext, tables)) {
                    int alt_act = -1;
                    float alt_q = -std::numeric_limits<float>::infinity();
                    for (int k = 0; k < kMortalActSpace; ++k) {
                        if (k == 43 || mask46[k] == 0U) {
                            continue;
                        }
                        if (alt_act < 0 || q46[k] > alt_q) {
                            alt_q = q46[k];
                            alt_act = k;
                        }
                    }
                    m_act = (alt_act >= 0) ? alt_act : 45;
                }
            }
        }
    }

    if (m_act == 37) {
        detail::ExtractedState e{};
        detail::pack_player_swar_hand(st, self, e.hm, e.hp, e.hs, e.hz);
        const int mc_self = static_cast<int>((e.hz >> 24U) & 7U);
        e.len_div3 = static_cast<mahcu::u8>((mc_self <= 4) ? (4 - mc_self) : 0);
        mahcu::u64 disc_aka = 0ULL;
        for (int t = 0; t < 37; ++t) {
            if (st.legal_action_mask[t] != 0U) {
                disc_aka |= (1ULL << static_cast<mahcu::u32>(t));
            }
        }
        if (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U && last_self_tsumo >= 0) {
            disc_aka |= (1ULL << static_cast<mahcu::u32>(last_self_tsumo));
        }
        for (int s = 0; s < 3; ++s) {
            const int f5 = s * 9 + 4;
            if (((e.hz >> static_cast<mahcu::u32>(21 + s)) & 1U) != 0U &&
                detail::swar_cnt(e.hm, e.hp, e.hs, e.hz, f5) == 1) {
                disc_aka &= ~(1ULL << static_cast<mahcu::u32>(f5));
            }
        }
        e.discard_cand_aka_mask = disc_aka;
        const mahcu::u64 rm = detail::compute_riichi_discard_mask(e, tables);
        const int rcnt = std::popcount(rm);
        if (rcnt <= 1) {
            const int d = (rcnt == 1) ? std::countr_zero(rm) : 0;
            res.mahcu_action = (d == last_self_tsumo) ? mahcu::kActionRiichiTsumogiri
                                                      : (mahcu::kActionRiichiDiscardFirst + d);
        } else {
            res.mahcu_action = -1;
            res.needs_step2_riichi = true;
        }
        return res;
    }

    if (m_act == 42) {
        if (st.players.legal_action_mask[self][mahcu::kActionOpenKan] != 0U) {
            res.mahcu_action = (st.legal_action_mask[mahcu::kActionOpenKan] != 0U)
                ? mahcu::kActionOpenKan
                : mahcu::kActionPass;
            return res;
        }
        mahcu::u64 kan_m = 0ULL;
        for (int f = 0; f < 34; ++f) {
            if (st.legal_action_mask[37 + f] != 0U) {
                kan_m |= (1ULL << static_cast<mahcu::u32>(f));
            }
        }
        if (std::popcount(kan_m) > 1) {
            res.mahcu_action = -1;
            res.needs_pass2_kan = true;
            return res;
        }
        res.mahcu_action = (kan_m != 0ULL) ? (37 + std::countr_zero(kan_m)) : mahcu::kActionPass;
        return res;
    }

    if (m_act >= 0 && m_act < 37) {
        if (m_act == last_self_tsumo && st.legal_action_mask[mahcu::kActionTsumogiri] != 0U) {
            res.mahcu_action = mahcu::kActionTsumogiri;
        } else if (st.legal_action_mask[m_act] != 0U) {
            res.mahcu_action = m_act;
        } else {
            res.mahcu_action = (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U)
                ? mahcu::kActionTsumogiri
                : m_act;
        }
        return res;
    }
    if (m_act == 38) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionChiLRed] != 0U)
            ? mahcu::kActionChiLRed
            : ((st.legal_action_mask[mahcu::kActionChiL] != 0U) ? mahcu::kActionChiL
                                                                : mahcu::kActionPass);
        return res;
    }
    if (m_act == 39) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionChiMRed] != 0U)
            ? mahcu::kActionChiMRed
            : ((st.legal_action_mask[mahcu::kActionChiM] != 0U) ? mahcu::kActionChiM
                                                                : mahcu::kActionPass);
        return res;
    }
    if (m_act == 40) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionChiRRed] != 0U)
            ? mahcu::kActionChiRRed
            : ((st.legal_action_mask[mahcu::kActionChiR] != 0U) ? mahcu::kActionChiR
                                                                : mahcu::kActionPass);
        return res;
    }
    if (m_act == 41) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionPonRed] != 0U)
            ? mahcu::kActionPonRed
            : ((st.legal_action_mask[mahcu::kActionPon] != 0U) ? mahcu::kActionPon
                                                               : mahcu::kActionPass);
        return res;
    }
    if (m_act == 43) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionTsumo] != 0U) ? mahcu::kActionTsumo
                                                                             : mahcu::kActionRon;
        return res;
    }
    if (m_act == 44) {
        res.mahcu_action = mahcu::kActionKyuushu;
        return res;
    }
    res.mahcu_action = mahcu::kActionPass;
    return res;
}

inline int mortal_decode_pass2_kan(
    const mahcu::State& st,
    const float* q46,
    const std::uint8_t* mask46
) noexcept {
    int best_f = -1;
    float best_q = -std::numeric_limits<float>::infinity();
    if (q46 != nullptr && mask46 != nullptr) {
        for (int f = 0; f < 34; ++f) {
            if (mask46[f] != 0U) {
                if (best_f < 0 || q46[f] > best_q) {
                    best_q = q46[f];
                    best_f = f;
                }
            }
        }
    }
    if (best_f < 0) {
        for (int f = 0; f < 34; ++f) {
            if (st.legal_action_mask[37 + f] != 0U) {
                best_f = f;
                break;
            }
        }
    }
    return (best_f >= 0) ? (37 + best_f) : mahcu::kActionPass;
}

inline int mortal_decode_step2_riichi(
    const mahcu::State& st,
    const float* q46,
    const std::uint8_t* mask46
) noexcept {
    int best_t = -1;
    float best_q = -std::numeric_limits<float>::infinity();
    if (q46 != nullptr && mask46 != nullptr) {
        for (int t = 0; t < 37; ++t) {
            if (mask46[t] != 0U) {
                if (best_t < 0 || q46[t] > best_q) {
                    best_q = q46[t];
                    best_t = t;
                }
            }
        }
    }
    if (best_t < 0) {
        best_t = 0;
    }
    const int last_self_tsumo = (st.round.target < 0) ? static_cast<int>(st.round.last_draw) : -1;
    return (best_t == last_self_tsumo) ? mahcu::kActionRiichiTsumogiri
                                       : (mahcu::kActionRiichiDiscardFirst + best_t);
}

// Shared O(n) quick-eval compaction + 4-bucket LPT ordering (early-game cur_sh==3 hands first)
// while preserving deterministic active_lanes slot order in out_nn_lanes[0..n_nn-1].
inline int mortal_compact_and_lpt_order(
    const mahcu::State* states,
    const int* active_lanes,
    int n_active,
    bool enable_quick_eval,
    int* out_nn_lanes,
    int* out_quick_actions,
    std::vector<std::uint8_t>& bucket_tag_scratch,
    std::vector<int>& work_order_out
) noexcept {
    if (n_active <= 0) {
        work_order_out.clear();
        return 0;
    }
    int n_nn = 0;
    int bucket_cnt[4] = {0, 0, 0, 0};
    bucket_tag_scratch.resize(static_cast<std::size_t>(n_active));

    for (int i = 0; i < n_active; ++i) {
        const int g = active_lanes[i];
        const int qa = mortal_try_quick_eval(states[g], enable_quick_eval);
        if (qa >= 0) {
            if (out_quick_actions != nullptr) {
                out_quick_actions[i] = qa;
            }
        } else {
            if (out_quick_actions != nullptr) {
                out_quick_actions[i] = -1;
            }
            const int slot = n_nn++;
            out_nn_lanes[slot] = g;
            const mahcu::State& st = states[g];
            const int self = static_cast<int>(st.current_player) & 3;
            const bool is_disc = (st.round.target < 0);
            const bool is_rii = st.players.riichi[self];
            const int tl = mahcu::clamp_int(
                static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) +
                    1,
                0,
                70
            );
            std::uint8_t b = 3U;
            if (is_disc && !is_rii) {
                b = (tl >= 48) ? 0U : ((tl >= 24) ? 1U : 2U);
            }
            bucket_tag_scratch[static_cast<std::size_t>(slot)] = b;
            ++bucket_cnt[b];
        }
    }

    if (n_nn == 0) {
        work_order_out.clear();
        return 0;
    }

    int off[4] = {
        0,
        bucket_cnt[0],
        bucket_cnt[0] + bucket_cnt[1],
        bucket_cnt[0] + bucket_cnt[1] + bucket_cnt[2],
    };
    work_order_out.resize(static_cast<std::size_t>(n_nn));
    for (int slot = 0; slot < n_nn; ++slot) {
        const int b = static_cast<int>(bucket_tag_scratch[static_cast<std::size_t>(slot)]);
        work_order_out[static_cast<std::size_t>(off[b]++)] = slot;
    }
    return n_nn;
}

// Persistent multi-threaded batch encoder with per-thread L2/L3 SP caches, LPT early-game-first
// scheduling, and lock-free chunk=1 atomic work-stealing across all host vCPUs.
struct MortalBatchEncoder {
    explicit MortalBatchEncoder(
        int num_threads = 0,
        int cache_bits = MortalThreadCache::kDefaultCacheBits
    )
        : num_threads_(
              num_threads > 0 ? num_threads
                              : std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
          ),
          cache_bits_(mahcu::clamp_int(cache_bits, 8, 20)) {}

    ~MortalBatchEncoder() {
        shutdown_pool();
    }

    MortalBatchEncoder(const MortalBatchEncoder&) = delete;
    MortalBatchEncoder& operator=(const MortalBatchEncoder&) = delete;

    [[nodiscard]] int num_threads() const noexcept {
        return num_threads_;
    }

    // Runs quick-eval bypass first across active_lanes[0..n_active-1]:
    //   - Writes out_quick_actions[i] = legal mahcu action if bypassed, else -1 (when non-null).
    //   - Compacts NN-needed lane ids into out_nn_lanes[0..n_nn-1] in deterministic ascending order.
    //   - Encodes out_obs[0..n_nn-1] and out_mask46[0..n_nn-1] in parallel using LPT work-stealing.
    // Returns n_nn (number of compacted NN slots encoded).
    int prepare_pass1_batch(
        const mahcu::State* states,
        const mahcu::Tables& tables,
        const int* active_lanes,
        int n_active,
        bool enable_quick_eval,
        bool nlc_layout,
        int* out_nn_lanes,
        float* out_obs,
        std::uint8_t* out_mask46,
        int* out_quick_actions
    ) {
        if (n_active <= 0) {
            return 0;
        }
        if (states == nullptr || active_lanes == nullptr || out_nn_lanes == nullptr ||
            out_obs == nullptr || out_mask46 == nullptr) {
            throw std::invalid_argument("prepare_pass1_batch: required pointer is null");
        }

        const BusyGuard guard(busy_);
        const int n_nn = mortal_compact_and_lpt_order(
            states,
            active_lanes,
            n_active,
            enable_quick_eval,
            out_nn_lanes,
            out_quick_actions,
            bucket_tag_,
            work_order_
        );
        if (n_nn == 0) {
            return 0;
        }

        job_kind_ = 1;
        job_packed_ = false;
        job_states_ = states;
        job_tables_ = &tables;
        job_lanes_ = out_nn_lanes;
        job_is_kan_ = nullptr;
        job_n_ = n_nn;
        job_nlc_ = nlc_layout;
        job_obs_ = out_obs;
        job_bin_ = nullptr;
        job_cont_ = nullptr;
        job_mask46_ = out_mask46;
        dispatch_job();
        return n_nn;
    }

    // Lossless bit-packed Pass-1 batch encoder writing uint32[n_nn, 34, 30] + float32[n_nn, 34, 81].
    int prepare_pass1_batch_packed(
        const mahcu::State* states,
        const mahcu::Tables& tables,
        const int* active_lanes,
        int n_active,
        bool enable_quick_eval,
        int* out_nn_lanes,
        std::uint32_t* out_bin,
        float* out_cont,
        std::uint8_t* out_mask46,
        int* out_quick_actions
    ) {
        if (n_active <= 0) {
            return 0;
        }
        if (states == nullptr || active_lanes == nullptr || out_nn_lanes == nullptr ||
            out_bin == nullptr || out_cont == nullptr || out_mask46 == nullptr) {
            throw std::invalid_argument("prepare_pass1_batch_packed: required pointer is null");
        }

        const BusyGuard guard(busy_);
        const int n_nn = mortal_compact_and_lpt_order(
            states,
            active_lanes,
            n_active,
            enable_quick_eval,
            out_nn_lanes,
            out_quick_actions,
            bucket_tag_,
            work_order_
        );
        if (n_nn == 0) {
            return 0;
        }

        job_kind_ = 1;
        job_packed_ = true;
        job_states_ = states;
        job_tables_ = &tables;
        job_lanes_ = out_nn_lanes;
        job_is_kan_ = nullptr;
        job_n_ = n_nn;
        job_nlc_ = true;
        job_obs_ = nullptr;
        job_bin_ = out_bin;
        job_cont_ = out_cont;
        job_mask46_ = out_mask46;
        dispatch_job();
        return n_nn;
    }

    // Encodes Pass-2 observations in parallel:
    //   - pass2_is_kan[i] != 0: at_kan_select=true view (ch 870=1, mask46[kan_cands]=1)
    //   - pass2_is_kan[i] == 0: post-riichi-declaration Step-2 view (ch 874/878/879/885..888 + mask)
    void prepare_pass2_batch(
        const mahcu::State* states,
        const mahcu::Tables& tables,
        const int* pass2_lanes,
        const std::uint8_t* pass2_is_kan,
        int n_pass2,
        bool nlc_layout,
        float* out_obs,
        std::uint8_t* out_mask46
    ) {
        if (n_pass2 <= 0) {
            return;
        }
        if (states == nullptr || pass2_lanes == nullptr || pass2_is_kan == nullptr ||
            out_obs == nullptr || out_mask46 == nullptr) {
            throw std::invalid_argument("prepare_pass2_batch: required pointer is null");
        }

        const BusyGuard guard(busy_);
        job_kind_ = 2;
        job_packed_ = false;
        job_states_ = states;
        job_tables_ = &tables;
        job_lanes_ = pass2_lanes;
        job_is_kan_ = pass2_is_kan;
        job_n_ = n_pass2;
        job_nlc_ = nlc_layout;
        job_obs_ = out_obs;
        job_bin_ = nullptr;
        job_cont_ = nullptr;
        job_mask46_ = out_mask46;
        dispatch_job();
    }

    void prepare_pass2_batch_packed(
        const mahcu::State* states,
        const mahcu::Tables& tables,
        const int* pass2_lanes,
        const std::uint8_t* pass2_is_kan,
        int n_pass2,
        std::uint32_t* out_bin,
        float* out_cont,
        std::uint8_t* out_mask46
    ) {
        if (n_pass2 <= 0) {
            return;
        }
        if (states == nullptr || pass2_lanes == nullptr || pass2_is_kan == nullptr ||
            out_bin == nullptr || out_cont == nullptr || out_mask46 == nullptr) {
            throw std::invalid_argument("prepare_pass2_batch_packed: required pointer is null");
        }

        const BusyGuard guard(busy_);
        job_kind_ = 2;
        job_packed_ = true;
        job_states_ = states;
        job_tables_ = &tables;
        job_lanes_ = pass2_lanes;
        job_is_kan_ = pass2_is_kan;
        job_n_ = n_pass2;
        job_nlc_ = true;
        job_obs_ = nullptr;
        job_bin_ = out_bin;
        job_cont_ = out_cont;
        job_mask46_ = out_mask46;
        dispatch_job();
    }

private:
    struct BusyGuard {
        std::atomic<bool>& flag;

        explicit BusyGuard(std::atomic<bool>& f) : flag(f) {
            bool expected = false;
            if (!flag.compare_exchange_strong(
                    expected,
                    true,
                    std::memory_order_acq_rel,
                    std::memory_order_acquire
                )) {
                throw std::logic_error(
                    "MortalBatchEncoder: concurrent or nested reentrancy detected"
                );
            }
        }

        ~BusyGuard() {
            flag.store(false, std::memory_order_release);
        }

        BusyGuard(const BusyGuard&) = delete;
        BusyGuard& operator=(const BusyGuard&) = delete;
    };

    void ensure_cache0() {
        if (caches_.empty()) {
            caches_.push_back(std::make_unique<MortalThreadCache>(cache_bits_));
        }
    }

    void ensure_pool() {
        ensure_cache0();
        if (pool_started_ || num_threads_ <= 1) {
            return;
        }
        while (static_cast<int>(caches_.size()) < num_threads_) {
            caches_.push_back(std::make_unique<MortalThreadCache>(cache_bits_));
        }
        start_b_ = std::make_unique<std::barrier<>>(num_threads_);
        done_b_ = std::make_unique<std::barrier<>>(num_threads_);
        stop_.store(false, std::memory_order_release);
        workers_.reserve(static_cast<std::size_t>(num_threads_ - 1));
        for (int t = 1; t < num_threads_; ++t) {
            workers_.emplace_back([this, t] {
                while (true) {
                    start_b_->arrive_and_wait();
                    if (stop_.load(std::memory_order_acquire)) {
                        break;
                    }
                    run_worker_loop(t);
                    done_b_->arrive_and_wait();
                }
            });
        }
        pool_started_ = true;
    }

    void shutdown_pool() noexcept {
        if (!pool_started_) {
            return;
        }
        stop_.store(true, std::memory_order_release);
        start_b_->arrive_and_wait();
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
        workers_.clear();
        start_b_.reset();
        done_b_.reset();
        pool_started_ = false;
    }

    void run_worker_loop(int tid) noexcept {
        MortalThreadCache& cache = *caches_[static_cast<std::size_t>(tid)];
        const int n = job_n_;
        while (true) {
            const int w_idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (w_idx >= n) {
                break;
            }
            const int slot =
                (job_kind_ == 1) ? work_order_[static_cast<std::size_t>(w_idx)] : w_idx;
            const int g = job_lanes_[slot];
            const bool is_kan = (job_kind_ == 2) && (job_is_kan_[slot] != 0U);
            const bool is_rii2 = (job_kind_ == 2) && !is_kan;
            std::uint8_t* mask_dst = job_mask46_ +
                static_cast<std::size_t>(slot) * static_cast<std::size_t>(kMortalActSpace);
            if (job_packed_) {
                std::uint32_t* bin_dst = job_bin_ +
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(kMortalPackedBinU32s);
                float* cont_dst = job_cont_ +
                    static_cast<std::size_t>(slot) *
                        static_cast<std::size_t>(kMortalPackedContFloats);
                detail::encode_mortal_single_packed_impl(
                    job_states_[g],
                    *job_tables_,
                    cache,
                    bin_dst,
                    cont_dst,
                    mask_dst,
                    is_kan,
                    is_rii2
                );
            } else {
                float* obs_dst = job_obs_ +
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(kMortalObsFloats);
                if (job_nlc_) {
                    detail::encode_mortal_single_impl<true>(
                        job_states_[g],
                        *job_tables_,
                        cache,
                        obs_dst,
                        mask_dst,
                        is_kan,
                        is_rii2
                    );
                } else {
                    detail::encode_mortal_single_impl<false>(
                        job_states_[g],
                        *job_tables_,
                        cache,
                        obs_dst,
                        mask_dst,
                        is_kan,
                        is_rii2
                    );
                }
            }
        }
    }

    void dispatch_job() {
        if (num_threads_ <= 1 || job_n_ <= 1) {
            ensure_cache0();
            next_idx_.store(0, std::memory_order_relaxed);
            run_worker_loop(0);
            return;
        }
        ensure_pool();
        next_idx_.store(0, std::memory_order_relaxed);
        start_b_->arrive_and_wait();
        run_worker_loop(0);
        done_b_->arrive_and_wait();
    }

    int num_threads_ = 1;
    int cache_bits_ = MortalThreadCache::kDefaultCacheBits;
    bool pool_started_ = false;
    std::vector<std::unique_ptr<MortalThreadCache>> caches_;
    std::unique_ptr<std::barrier<>> start_b_;
    std::unique_ptr<std::barrier<>> done_b_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> busy_{false};
    std::atomic<int> next_idx_{0};
    std::vector<std::uint8_t> bucket_tag_;
    std::vector<int> work_order_;

    int job_kind_ = 0;
    bool job_packed_ = false;
    const mahcu::State* job_states_ = nullptr;
    const mahcu::Tables* job_tables_ = nullptr;
    const int* job_lanes_ = nullptr;
    const std::uint8_t* job_is_kan_ = nullptr;
    int job_n_ = 0;
    bool job_nlc_ = true;
    float* job_obs_ = nullptr;
    std::uint32_t* job_bin_ = nullptr;
    float* job_cont_ = nullptr;
    std::uint8_t* job_mask46_ = nullptr;
};

}  // namespace hydra3::tpu_ext
