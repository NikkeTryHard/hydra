#pragma once

namespace hydra3::tpu_ext {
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
}  // namespace detail
}  // namespace hydra3::tpu_ext
