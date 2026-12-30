
#pragma once

namespace mahcu {

inline constexpr int kWireVersionV72 = 6;
inline constexpr int kTokenCountV72 = 39;
inline constexpr int kTokenWidthV72 = 128;
inline constexpr int kTokenFloatsV72 = kTokenCountV72 * kTokenWidthV72;
inline constexpr int kPrivExtraColsV72 = 16;
inline constexpr int kPrivTokenWidthV72 = kTokenWidthV72 + kPrivExtraColsV72;  // 144
inline constexpr int kPrivTokenFloatsV72 = kTokenCountV72 * kPrivTokenWidthV72;
inline constexpr int kMaxEventsV72 = 72;
inline constexpr int kWireVersionV73 = 7;
inline constexpr int kMaxEventsV73 = 96;
inline constexpr int kTokExtColsV73 = 16;
inline constexpr int kCandFeatColsV73 = 16;
inline constexpr int kLambdaChoicesV72 = 5;

inline constexpr float kLambdaGridV72[kLambdaChoicesV72] = {2.5F, 7.4F, 8.5F, 10.0F, 12.0F};

// Exact 6 permutations of the 3 numbered suits {Man=0, Pin=1, Sou=2}.
inline constexpr int kS3SuitPerm[6][3] = {
    {0, 1, 2},
    {1, 0, 2},
    {0, 2, 1},
    {2, 1, 0},
    {1, 2, 0},
    {2, 0, 1},
};

// Public event kinds (NEVER contains PASS_call — zero hidden-hand leakage!).
inline constexpr u32 kPubEvPad = 0U;
inline constexpr u32 kPubEvDiscTed = 1U;
inline constexpr u32 kPubEvDiscTsumo = 2U;
inline constexpr u32 kPubEvChi = 3U;
inline constexpr u32 kPubEvPon = 4U;
inline constexpr u32 kPubEvDaiminkan = 5U;
inline constexpr u32 kPubEvKakan = 6U;
inline constexpr u32 kPubEvAnkan = 7U;
inline constexpr u32 kPubEvRiichi = 8U;
inline constexpr u32 kPubEvDoraReveal = 9U;
inline constexpr int kPubEvKindCount = 10;

struct alignas(4) PublicEventV72 {
    u32 rel_seat : 2;  // 0=hero, 1=shimo, 2=toimen, 3=kami
    u32 kind : 4;  // kPubEv* (0..9, NEVER PASS_call)
    u32 tile37 : 6;  // 0..33 face, 34=0m, 35=0p, 36=0s
    u32 post_riichi : 1;  // any seat already in Riichi when event occurred
    u32 turn_bucket : 3;  // floor(turn / 3), clamped [0..7]
    u32 meld_tile_lo : 6;  // lowest face of called meld (for Chi/Pon/Kan), 0 otherwise
    u32 reserved : 10;  // zero-initialized
};

static_assert(sizeof(PublicEventV72) == 4U, "PublicEventV72 must be 4 bytes");

struct V72EncodeMeta {
    RuleMeta rule_meta{};
    int lambda_id{2};  // index into kLambdaGridV72 (default 2 -> 8.5)
    float lambda_val{8.5F};
    // ADR-V72-038 (VR-1B): strip face-down ura-dora & unify live+dead wall into unseen pool U.
    bool privq_factorization_a{false};
};

}  // namespace mahcu
