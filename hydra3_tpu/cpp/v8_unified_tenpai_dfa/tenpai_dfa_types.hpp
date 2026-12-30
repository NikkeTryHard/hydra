#pragma once

namespace hydra3::v8_dfa {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

inline constexpr int kTileFaces = 34;
inline constexpr int kSuitRanks = 9;
inline constexpr int kHonorFaces = 7;
inline constexpr int kMaxConcealed = 13;
inline constexpr u8 kDeadState = 255U;

inline constexpr u16 kSuitStateCap = 1152U;
inline constexpr u16 kSuitFwdCap = 1088U;
inline constexpr u16 kSuitEdgeCap = 4480U;
inline constexpr u16 kSuitTermCap = 48U;

inline constexpr u16 kHonorStateCap = 128U;
inline constexpr u16 kHonorFwdCap = 104U;
inline constexpr u16 kHonorEdgeCap = 304U;
inline constexpr u16 kHonorTermCap = 32U;
static_assert(kHonorTermCap <= kSuitTermCap, "Suit term cap must bound honor term cap");

inline constexpr u16 kMaxRevInDeg = 96U;
inline constexpr int kMaxGroupCands = 512;
inline constexpr u8 kNumStdCls = 6U;
inline constexpr u8 kNumChiiCls = 3U;
inline constexpr u8 kNumLiveAgg = 20U;
inline constexpr u8 kAggBothDead = 20U;
inline constexpr int kKokushiShapes = 157;

inline constexpr std::array<int, 13> kOrphanFaces = {
    0,
    8,
    9,
    17,
    18,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
};

inline constexpr u8 kStdDead = 0U;
inline constexpr u8 kStdC0 = 1U;
inline constexpr u8 kStdWp = 2U;
inline constexpr u8 kStdCpOnly = 3U;
inline constexpr u8 kStdW0Only = 4U;
inline constexpr u8 kStdCpW0 = 5U;

inline constexpr u8 kChiiAllPairs = 0U;
inline constexpr u8 kChiiOneSingle = 1U;
inline constexpr u8 kChiiDead = 2U;

struct RevEdge {
    u8 prev = 0U;
    u8 count = 0U;
};

static_assert(sizeof(RevEdge) == 2U, "RevEdge must be compact 2 bytes");

struct TermInfo {
    u8 std_cls = kStdDead;
    u8 chii_cls = kChiiDead;
    u8 tot = 0U;
};
}  // namespace hydra3::v8_dfa
