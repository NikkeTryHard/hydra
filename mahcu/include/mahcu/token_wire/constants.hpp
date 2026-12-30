#pragma once

namespace mahcu {

// Wire geometry (python/hydra3/model_schema.py:10-46).
inline constexpr int kTokenWireVersion = 1;  // mahjax_tokens.py:111
inline constexpr int kActionWireVersion = 1;  // mahjax_actions.py:64
inline constexpr int kTokenCount = 39;
inline constexpr int kTokenWidth = 48;
inline constexpr int kTokenFloats = kTokenCount * kTokenWidth;
inline constexpr int kActionDescriptorCount = 87;
inline constexpr int kActionDescriptorWidth = 16;
inline constexpr int kActionDescriptorInts = kActionDescriptorCount * kActionDescriptorWidth;
inline constexpr int kActionKindCount = 13;
inline constexpr int kTokenTileFaces = 34;
inline constexpr int kTokenSeatToken = 34;
inline constexpr int kTokenMatchToken = 38;
inline constexpr int kTokenHistoryScale = kActionHistoryLength + 1;  // 201

// XLA lowers float division by a constant to multiplication by the
// round-to-nearest float32 reciprocal.  Reproduce that lowering so the
// encoder matches the Python producer bit for bit.
inline constexpr float kInvTwo = 1.0F / 2.0F;
inline constexpr float kInvThree = 1.0F / 3.0F;
inline constexpr float kInvFour = 1.0F / 4.0F;
inline constexpr float kInvFive = 1.0F / 5.0F;
inline constexpr float kInvEight = 1.0F / 8.0F;
inline constexpr float kInvSixteen = 1.0F / 16.0F;
inline constexpr float kInvSeventy = 1.0F / 70.0F;
inline constexpr float kInvHistoryScale = 1.0F / 201.0F;
inline constexpr float kInvHundredThousand = 1.0F / 100000.0F;

// XLA (JAX 0.12+) evaluates ``(score * 100.0f) * (1.0f / 100000.0f)``
// without reassociating 100 into kInvHundredThousand.
MAHCU_HD constexpr float scale_score(int score_units) noexcept {
    return static_cast<float>(score_units * 100) * kInvHundredThousand;
}

inline constexpr int kTokenCopyRecords = 4;
inline constexpr int kTokenCopyRecordWidth = 9;
inline constexpr int kTokenIndicatorFirst = 6;
inline constexpr int kTokenIndicatorCount = kMaxDoraIndicators;
inline constexpr int kTokenCopyRecordFirst = kTokenIndicatorFirst + kTokenIndicatorCount;
inline constexpr int kTokenReservedFeature =
    kTokenCopyRecordFirst + kTokenCopyRecords * kTokenCopyRecordWidth;

}  // namespace mahcu
