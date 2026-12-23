// Warp-cooperative zero-spill GPU launchers for Hydra3 v7.3 (wire_version=7) features:
//   - tok_ext [B, 39, 16] BF16 (yaku distances, open readiness, post-discard yaku deltas)
//   - cand_feat [TC, 16] BF16 (exact post-call kuikae lookahead, Trap #4 S3-C clean)
//   - Optional Option S3-C in-place sanitizer on tok_pub [B, 39, 128]
//   - Optional ReadingTarget dense actor auxiliary targets ([B, 3, 8] opp-seat + [B, 34, 3] tile)
// Strictly additive over packet_v72; STACK: 0 on sm_90a and sm_120a.
#pragma once

#include <cstdint>

#include "mahcu/common.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v72.hpp"

namespace mahcu::fast {
struct DeviceBatch;
}

namespace mahcu::cuda_detail {

inline constexpr int kV73MaxEvents = 96;
inline constexpr int kV73TokExtCols = 16;
inline constexpr int kV73CandFeatCols = 16;
inline constexpr int kV73ReadingOppCols = 8;
inline constexpr int kV73ReadingTileCols = 3;
inline constexpr int kV73CandTargetCols = 4;

struct PacketV73Config {
    int games = 0;
    int max_events = kV73MaxEvents;
    bool enable_s3_equiv = false;
    bool emit_reading_targets = false;
    RuleConfig rules{};
    V72EncodeMeta meta{};
    Tables tables{};
};

struct PacketV73Views {
    u16* tok_v72_pub_bf16 = nullptr;  // [B, 39, 128] (in-place S3-C sanitize if enabled)
    const std::int8_t* desc_i8 = nullptr;  // [B, 125, 16] dense OR [TC, 16] compact
    const std::uint32_t* offsets = nullptr;  // optional [B] (compact mode if non-null)
    const std::uint8_t* legal_count = nullptr;  // optional [B] (compact mode if non-null)
    u16* out_tok_ext_bf16 = nullptr;  // [B, 39, 16]
    u16* out_cand_feat_bf16 = nullptr;  // [B, 125, 16] dense OR [TC, 16] compact
    float* out_reading_opp_f32 = nullptr;  // optional [B, 3, 8]
    float* out_reading_tile_f32 = nullptr;  // optional [B, 34, 3]
};

void launch_packet_v73_public_fast(
    const fast::DeviceBatch& batch,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    void* stream
);

void launch_packet_v73_public_state(
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    void* stream
);

void launch_packet_v73_sanitize_s3(int games, u16* tok_v72_pub_bf16, void* stream);

}  // namespace mahcu::cuda_detail
