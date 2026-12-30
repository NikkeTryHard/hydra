#pragma once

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
}  // namespace hydra3::tpu_ext
