#pragma once

namespace hydra3::v8_joint_dfa {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

using UnifiedTenpaiDfa = hydra3::v8_dfa::UnifiedTenpaiAutomaton;

inline constexpr int kTileFaces = hydra3::v8_dfa::kTileFaces;
inline constexpr int kSuitRanks = hydra3::v8_dfa::kSuitRanks;
inline constexpr int kHonorFaces = hydra3::v8_dfa::kHonorFaces;
inline constexpr int kMaxConcealed = hydra3::v8_dfa::kMaxConcealed;
inline constexpr int kOpponents = 3;
inline constexpr int kKokushiShapes = hydra3::v8_dfa::kKokushiShapes;

inline constexpr u16 kMarkedDeadState = 0xFFFFU;
inline constexpr u16 kMarkedSuitStateCap = 5888U;
inline constexpr u16 kMarkedSuitFwdCap = 5760U;
inline constexpr u16 kMarkedSuitMaxWidth = 1408U;
inline constexpr u16 kMarkedSuitEdgeCap = 51200U;
inline constexpr u16 kMarkedSuitTermCap = 80U;

inline constexpr u16 kMarkedHonorStateCap = 224U;
inline constexpr u16 kMarkedHonorFwdCap = 160U;
inline constexpr u16 kMarkedHonorMaxWidth = 48U;
inline constexpr u16 kMarkedHonorEdgeCap = 1024U;
inline constexpr u16 kMarkedHonorTermCap = 48U;
static_assert(
    kMarkedHonorTermCap <= kMarkedSuitTermCap,
    "Marked suit term cap must bound marked honor term cap"
);
static_assert(
    kMarkedSuitMaxWidth < 4096U,
    "Marked suit width must fit in 12-bit packed reverse edge"
);

inline constexpr u16 kMarkedMaxRevInDeg = 448U;
inline constexpr int kMarkedMaxGroupCands = 2560;

// Marked standard-form terminal classes for a single suit or honor group.
inline constexpr u8 kMStdDead = 0U;
inline constexpr u8 kMStdC0 = 1U;
inline constexpr u8 kMStdWpOk = 2U;
inline constexpr u8 kMStdWpForb = 3U;
inline constexpr u8 kMStdCpOnly = 4U;
inline constexpr u8 kMStdW0Ok = 5U;
inline constexpr u8 kMStdW0Forb = 6U;
inline constexpr u8 kMStdCpW0Ok = 7U;
inline constexpr u8 kMStdCpW0Forb = 8U;
inline constexpr u8 kMarkedNumStdCls = 9U;

// Marked Chiitoitsu classes for a single group.
inline constexpr u8 kMChiiAllPairs = 0U;
inline constexpr u8 kMChiiOneOk = 1U;
inline constexpr u8 kMChiiOneForb = 2U;
inline constexpr u8 kMChiiDead = 3U;
inline constexpr u8 kMarkedNumChiiCls = 4U;

// Inter-group standard-form aggregate states (0..8) x Chiitoi states (0..3).
inline constexpr u8 kMSaC0 = 0U;
inline constexpr u8 kMSaDoneOk = 1U;
inline constexpr u8 kMSaDoneForb = 2U;
inline constexpr u8 kMSaCpOnly = 3U;
inline constexpr u8 kMSaW0Ok = 4U;
inline constexpr u8 kMSaW0Forb = 5U;
inline constexpr u8 kMSaCpW0Ok = 6U;
inline constexpr u8 kMSaCpW0Forb = 7U;
inline constexpr u8 kMSaDead = 8U;

inline constexpr u8 kMCaAllPairs = 0U;
inline constexpr u8 kMCaOneOk = 1U;
inline constexpr u8 kMCaOneForb = 2U;
inline constexpr u8 kMCaDead = 3U;

inline constexpr u8 kMarkedNumLiveAgg = 35U;
inline constexpr u8 kMarkedAggBothDead = 35U;

inline constexpr u64 kOrphanBitMask = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) |
    (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
}  // namespace hydra3::v8_joint_dfa
