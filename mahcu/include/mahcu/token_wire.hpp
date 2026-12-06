// Actor-visible MahJax token wire, produced directly from a simulator State.
//
// This is a self-contained port of python/hydra3/mahjax_tokens.py and
// python/hydra3/mahjax_actions.py.  It deliberately reproduces the Python
// producer, including its sentinels, masked values and known quirks; the
// column layout is documented at each encoder below, and the places where this
// wire differs from the Rust native encoder are marked inline.
//
// The functions are MAHCU_HD so the CUDA kernel may call them per game.  No
// shanten, yaku, tables or observation construction happens here: the encoder
// reads only fields already present in State.
#pragma once

#include <cstdint>

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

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
MAHCU_HD inline constexpr float scale_score(int score_units) noexcept {
    return static_cast<float>(score_units * 100) * kInvHundredThousand;
}

inline constexpr int kTokenCopyRecords = 4;
inline constexpr int kTokenCopyRecordWidth = 9;
inline constexpr int kTokenIndicatorFirst = 6;
inline constexpr int kTokenIndicatorCount = kMaxDoraIndicators;
inline constexpr int kTokenCopyRecordFirst = kTokenIndicatorFirst + kTokenIndicatorCount;
inline constexpr int kTokenReservedFeature =
    kTokenCopyRecordFirst + kTokenCopyRecords * kTokenCopyRecordWidth;

namespace token_wire_detail {

// Descriptor columns (model_schema.py:35-46).
inline constexpr int kActionId = 0;
inline constexpr int kActionKind = 1;
inline constexpr int kActionSource = 2;
inline constexpr int kActionPrimaryFace = 3;
inline constexpr int kActionPrimaryRed = 4;
inline constexpr int kActionDrawnDiscard = 5;
inline constexpr int kActionDeclareRiichi = 6;
inline constexpr int kActionRemovalFirst = 7;
inline constexpr int kActionRemovalCount = 4;
inline constexpr int kActionRemovalRedFirst = kActionRemovalFirst + kActionRemovalCount;
inline constexpr int kActionClaimIntent = kActionRemovalRedFirst + kActionRemovalCount;

// Native census ordinals used by the Python descriptor producer
// (mahjax_actions.py:30-39).  ActionKind in mahcu/action.hpp is a different
// enum and is not used here.
inline constexpr int kKindPass = 0;
inline constexpr int kKindDiscard = 1;
inline constexpr int kKindTsumogiri = 2;
inline constexpr int kKindRiichiDiscard = 3;
inline constexpr int kKindChi = 4;
inline constexpr int kKindPon = 5;
inline constexpr int kKindDaiminkan = 6;
inline constexpr int kKindAnkan = 7;
inline constexpr int kKindKakan = 8;
inline constexpr int kKindRon = 9;
inline constexpr int kKindTsumo = 10;
inline constexpr int kKindAbortNineTerminals = 11;
inline constexpr int kKindAcceptAbortiveDraw = 12;

inline constexpr int kAbsentSeat = 4;

// Chi hand-tile offsets relative to the called tile (mahjax_actions.py:88-91).
// Functions keep the table usable from device code; a namespace-scope array
// is host-only under nvcc.
// Selected with compares rather than a local `int[6]` table: a dynamically
// indexed local array forces a 24-byte per-thread local frame in the packet
// kernel, which is exactly what `packet_warp_kernel` must avoid.
MAHCU_HD inline int chi_first_offset(int slot) {
    return (slot < 2) ? 1 : ((slot < 4) ? -1 : -2);
}

MAHCU_HD inline int chi_second_offset(int slot) {
    return (slot < 2) ? 2 : ((slot < 4) ? 1 : -1);
}

MAHCU_HD inline int mod4(int value) {
    const int reduced = value % 4;
    return reduced < 0 ? reduced + 4 : reduced;
}

MAHCU_HD inline bool is_five_face(int face) {
    return face >= 0 && face < 27 && (face % 9) == 4;
}

// 37-space tile id to the 34-space face it represents.
MAHCU_HD inline int tile_face(int tile) {
    if (tile == 34) {
        return 4;
    }
    if (tile == 35) {
        return 13;
    }
    if (tile == 36) {
        return 22;
    }
    return tile;
}

// 34-space five face to its red 37-space id.
MAHCU_HD inline int red_tile(int face) {
    if (face == 4) {
        return 34;
    }
    if (face == 13) {
        return 35;
    }
    if (face == 22) {
        return 36;
    }
    return face;
}

MAHCU_HD inline bool is_red_tile_id(int tile) {
    return tile >= 34 && tile < kTileTypesWithRed;
}

// Red-backed count of a five face in a MahJax 37-slot hand.
MAHCU_HD inline int own_red_count(const i8* hand37, int face) {
    if (!is_five_face(face)) {
        return 0;
    }
    return static_cast<int>(hand37[34 + face / 9]);
}

MAHCU_HD inline int own_black_count(const i8* hand37, int face) {
    return (face >= 0 && face < kTileTypes) ? static_cast<int>(hand37[face]) : 0;
}

// Round-to-nearest-even conversion from float32 to a bfloat16 bit pattern. It
// matches the cast that torch and JAX perform before a BF16 network consumes the
// token block.
MAHCU_HD inline std::uint16_t float_to_bfloat16_bits(float value) {
    union Bits {
        float f;
        std::uint32_t u;
    } conversion;

    conversion.f = value;
    std::uint32_t bits = conversion.u;
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        // Infinities and NaNs keep their top bits; adding a rounding bias could
        // turn a NaN payload into infinity.
        return static_cast<std::uint16_t>(bits >> 16);
    }
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

MAHCU_HD inline void store_token(float* out, int index, float value) {
    out[index] = value;
}

MAHCU_HD inline void store_token(std::uint16_t* out, int index, float value) {
    out[index] = float_to_bfloat16_bits(value);
}

#if defined(__CUDACC__)
MAHCU_HD inline void store_token(__nv_bfloat16* out, int index, float value) {
    out[index] = __float2bfloat16(value);
}
#endif

struct PublicCopy {
    i32 exposure = 0;
    i32 call = 0;
    i32 origin = 0;
    i32 owner_abs = kAbsentSeat;
    i32 source_abs = kAbsentSeat;
    i32 kind = 0;
    i32 index = 0;
    bool red = false;
    bool drawn = false;
};

// Lexicographic order of pub_sort_key in mahjax_tokens.py:611-621, with the
// candidate index as the final tie-break (the Python argmax order).
MAHCU_HD inline bool public_copy_less(const PublicCopy& a, const PublicCopy& b) {
    if (a.exposure != b.exposure) {
        return a.exposure < b.exposure;
    }
    if (a.call != b.call) {
        return a.call < b.call;
    }
    if (a.origin != b.origin) {
        return a.origin < b.origin;
    }
    if (a.owner_abs != b.owner_abs) {
        return a.owner_abs < b.owner_abs;
    }
    if (a.source_abs != b.source_abs) {
        return a.source_abs < b.source_abs;
    }
    if (a.kind != b.kind) {
        return a.kind < b.kind;
    }
    if (a.drawn != b.drawn) {
        return a.drawn < b.drawn;
    }
    if (a.red != b.red) {
        return a.red < b.red;
    }
    return a.index < b.index;
}

inline constexpr int kPublicCopySlots = 4;

// Insert into a sorted top-4 list.  Returns the new length.
MAHCU_HD inline int insert_public_copy(PublicCopy* slots, int length, const PublicCopy& value) {
    int position = 0;
    while (position < length && !public_copy_less(value, slots[position])) {
        ++position;
    }
    if (position >= kPublicCopySlots) {
        return length;
    }
    const int last = length < kPublicCopySlots ? length : kPublicCopySlots - 1;
    for (int index = last; index > position; --index) {
        slots[index] = slots[index - 1];
    }
    slots[position] = value;
    return length < kPublicCopySlots ? length + 1 : kPublicCopySlots;
}

struct MeldInfo {
    int seat = -1;
    int slot = -1;
    bool empty = true;
    int action = -1;
    int target = -1;
    int src = -1;
    bool target_red = false;
    bool chi = false;
    bool pon = false;
    bool open_kan = false;
    bool self_kan = false;
    bool ankan = false;
    bool kakan = false;
    bool kan = false;
    int chi_index = -1;
    int low = 0;
    int kind = 0;
    int count = 0;
    bool present[4] = {};
    int face[4] = {-1, -1, -1, -1};
    bool called[4] = {};
    bool contains_red = false;
    bool red[4] = {};
    // Filled after the action-history scan.
    int call = 0;
    int exposure[4] = {};
    int source[4] = {kAbsentSeat, kAbsentSeat, kAbsentSeat, kAbsentSeat};
    bool drawn[4] = {};
};

MAHCU_HD inline void decode_meld(const State& state, int seat, int slot, MeldInfo& meld) {
    meld.seat = seat;
    meld.slot = slot;
    const u16 word = state.players.melds[seat][slot];
    meld.empty = (word == kEmptyMeld);
    if (meld.empty) {
        return;
    }
    meld.action = static_cast<int>(word & 0x7FU);
    meld.target = static_cast<int>((word >> 7) & 0x3FU);
    meld.src = static_cast<int>((word >> 13) & 0x3U);
    meld.target_red = ((word >> 15) & 1U) != 0;
    meld.chi = meld.action >= kActionChiL && meld.action <= kActionChiRRed;
    meld.pon = meld.action == kActionPon || meld.action == kActionPonRed;
    meld.open_kan = meld.action == kActionOpenKan;
    meld.self_kan = meld.action >= kTileTypesWithRed && meld.action < kActionTsumogiri;
    meld.ankan = meld.self_kan && meld.src == 0;
    meld.kakan = meld.self_kan && meld.src != 0;
    meld.kan = meld.open_kan || meld.self_kan;
    if (meld.action == kActionChiL || meld.action == kActionChiLRed) {
        meld.chi_index = 0;
    } else if (meld.action == kActionChiM || meld.action == kActionChiMRed) {
        meld.chi_index = 1;
    } else if (meld.action == kActionChiR || meld.action == kActionChiRRed) {
        meld.chi_index = 2;
    }
    meld.low = meld.target - meld.chi_index;
    if (meld.chi) {
        meld.kind = kKindChi;
    } else if (meld.pon) {
        meld.kind = kKindPon;
    } else if (meld.open_kan) {
        meld.kind = kKindDaiminkan;
    } else if (meld.ankan) {
        meld.kind = kKindAnkan;
    } else if (meld.kakan) {
        meld.kind = kKindKakan;
    } else {
        meld.kind = 0;
    }
    meld.count = (meld.chi || meld.pon) ? 3 : (meld.kan ? 4 : 0);
    meld.contains_red = meld.target_red || meld.action == kActionPonRed ||
        meld.action == kActionChiLRed || meld.action == kActionChiMRed ||
        meld.action == kActionChiRRed || (meld.kan && is_five_face(meld.target));
    for (int tile_slot = 0; tile_slot < 4; ++tile_slot) {
        if (tile_slot < meld.count) {
            const int face = meld.chi ? meld.low + tile_slot : meld.target;
            if (face >= 0 && face < kTileTypes) {
                meld.present[tile_slot] = true;
                meld.face[tile_slot] = face;
                meld.called[tile_slot] = meld.chi
                    ? (tile_slot == meld.chi_index)
                    : ((meld.pon || meld.open_kan || meld.kakan) && tile_slot == 0);
            }
        }
        // red_slot in mahjax_tokens.py:480-492.
        bool red_slot = false;
        if (meld.chi) {
            red_slot = is_five_face(meld.face[tile_slot]);
        } else if (meld.ankan) {
            red_slot = tile_slot == 0;
        } else if (meld.target_red) {
            red_slot = tile_slot == 0;
        } else {
            red_slot = tile_slot == 1;
        }
        meld.red[tile_slot] = meld.present[tile_slot] && meld.contains_red && red_slot;
    }
}

MAHCU_HD inline bool action_legal(const State& state, int action) {
    return action >= 0 && action < kMaxActions && state.legal_action_mask[action] != 0;
}

MAHCU_HD inline bool any_action_legal(const State& state, int first, int last) {
    for (int action = first; action <= last; ++action) {
        if (state.legal_action_mask[action] != 0) {
            return true;
        }
    }
    return false;
}

struct EncodingContext {
    int actor = 0;
    bool active = false;
    bool is_discard_node = false;
    bool holds_draw = false;
    bool drawn_present = false;
    int drawn_face = -1;
    bool drawn_red = false;
    bool indicator_present[kMaxDoraIndicators] = {};
    int indicator_face[kMaxDoraIndicators] = {};
    bool indicator_red[kMaxDoraIndicators] = {};
    int discard_position[4][kMaxRiverTiles] = {};
    int creation_position[4][kMaxMelds] = {};
    int call_raw[4][kMaxMelds] = {};
    int public_count[kTileTypes] = {};
    int public_red_count[kTileTypes] = {};
    bool riichi_tile_present[kTileTypes] = {};
    bool riichi_called[kPlayers] = {};
    PublicCopy public_top[kTileTypes][kPublicCopySlots] = {};
    int public_top_length[kTileTypes] = {};
    MeldInfo melds[4][kMaxMelds] = {};
};

MAHCU_HD inline void prepare_context(const State& state, EncodingContext& context) {
    context.actor = static_cast<int>(state.current_player);
    context.active = state.terminated == 0 && state.truncated == 0;
    context.is_discard_node = context.active &&
        (any_action_legal(state, 0, kTileTypesWithRed - 1) ||
         state.legal_action_mask[kActionTsumogiri] != 0);
    context.holds_draw =
        context.active && (context.is_discard_node || state.legal_action_mask[kActionTsumo] != 0);
    const int last_draw = static_cast<int>(state.round.last_draw);
    context.drawn_present = context.holds_draw && last_draw >= 0 && last_draw < kTileTypesWithRed;
    context.drawn_face = context.drawn_present ? tile_face(last_draw) : -1;
    context.drawn_red = context.drawn_present && last_draw >= kTileTypes;

    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        const int indicator = static_cast<int>(state.round.dora_indicators[index]);
        context.indicator_present[index] = indicator >= 0;
        context.indicator_face[index] = tile_face(indicator);
        context.indicator_red[index] = context.indicator_present[index] && indicator >= kTileTypes;
    }

    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            decode_meld(state, seat, slot, context.melds[seat][slot]);
        }
    }

    // Public action history is [player, action, tsumogiri] per step
    // (mahjax_tokens.py:324-360, 450-460).
    bool kakan_occurrence[kActionHistoryLength] = {};
    for (int step = 0; step < kActionHistoryLength; ++step) {
        const int player = static_cast<int>(state.round.action_history[0][step]);
        const int action = static_cast<int>(state.round.action_history[1][step]);
        if (player < 0) {
            continue;
        }
        for (int seat = 0; seat < kPlayers; ++seat) {
            for (int slot = 0; slot < kMaxMelds; ++slot) {
                const MeldInfo& meld = context.melds[seat][slot];
                if (!meld.empty && meld.kakan && seat == player && meld.action == action) {
                    kakan_occurrence[step] = true;
                }
            }
        }
    }

    int discard_seen[kPlayers] = {};
    int creation_seen[kPlayers] = {};
    for (int step = 0; step < kActionHistoryLength; ++step) {
        const int player = static_cast<int>(state.round.action_history[0][step]);
        const int action = static_cast<int>(state.round.action_history[1][step]);
        if (player < 0) {
            continue;
        }
        const bool is_discard = action >= 0 && action < kTileTypesWithRed;
        const bool is_chi = action >= kActionChiL && action <= kActionChiRRed;
        const bool is_pon = action == kActionPon || action == kActionPonRed;
        const bool is_open_kan = action == kActionOpenKan;
        const bool is_self_kan = action >= kTileTypesWithRed && action < kActionTsumogiri;
        if (is_discard && player < kPlayers) {
            const int slot = discard_seen[player];
            if (slot < kMaxRiverTiles) {
                context.discard_position[player][slot] = step + 1;
            }
            ++discard_seen[player];
        }
        const bool creation_event =
            is_chi || is_pon || is_open_kan || (is_self_kan && !kakan_occurrence[step]);
        if (creation_event && player < kPlayers) {
            const int slot = creation_seen[player];
            if (slot < kMaxMelds) {
                context.creation_position[player][slot] = step + 1;
            }
            ++creation_seen[player];
        }
        if (is_self_kan) {
            for (int seat = 0; seat < kPlayers; ++seat) {
                for (int slot = 0; slot < kMaxMelds; ++slot) {
                    const MeldInfo& meld = context.melds[seat][slot];
                    if (!meld.empty && meld.kakan && seat == player && meld.action == action) {
                        const int position = step + 1;
                        if (position > context.call_raw[seat][slot]) {
                            // call_raw still holds the scratch kakan position here.
                            context.call_raw[seat][slot] = position;
                        }
                    }
                }
            }
        }
    }

    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            const int kakan_position = context.call_raw[seat][slot];
            const int creation = context.creation_position[seat][slot];
            MeldInfo& meld = context.melds[seat][slot];
            if (meld.empty) {
                context.call_raw[seat][slot] = 0;
                continue;
            }
            meld.call = (meld.kakan && kakan_position > 0) ? kakan_position : creation;
            context.call_raw[seat][slot] = meld.call;
        }
    }

    // Called-copy exposure: resolve the source river discard once per meld
    // (mahjax_tokens.py:482-521).
    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            MeldInfo& meld = context.melds[seat][slot];
            if (meld.empty) {
                continue;
            }
            const int call_raw = context.call_raw[seat][slot];
            int source_abs = kAbsentSeat;
            int called_exposure = 0;
            bool called_drawn = false;
            const bool may_call = meld.chi || meld.pon || meld.open_kan || meld.kakan;
            if (may_call && meld.src >= 0 && meld.src < kPlayers) {
                source_abs = (seat + meld.src) % kPlayers;
                const int target_tile = meld.target_red ? red_tile(meld.target) : meld.target;
                const int expected_type = meld.chi
                    ? 3 + meld.chi_index
                    : ((meld.pon || meld.kakan) ? 1 : (meld.open_kan ? 2 : 0));
                int best_slot = -1;
                int best_position = 0;
                for (int river_slot = 0; river_slot < kMaxRiverTiles; ++river_slot) {
                    const u16 entry = state.players.river[source_abs][river_slot];
                    if (entry == kEmptyRiver || (entry & kRiverGrayBit) == 0) {
                        continue;
                    }
                    const int river_tile = static_cast<int>(entry & kRiverTileMask);
                    const int river_type = static_cast<int>((entry >> kRiverMeldTypeShift) & 0x7U);
                    const int position = context.discard_position[source_abs][river_slot];
                    if (river_tile != target_tile || river_type != expected_type || position <= 0) {
                        continue;
                    }
                    if (call_raw > 0 && position >= call_raw) {
                        continue;
                    }
                    if (position > best_position) {
                        best_position = position;
                        best_slot = river_slot;
                    }
                }
                if (best_slot >= 0) {
                    called_exposure = best_position;
                    called_drawn =
                        (state.players.river[source_abs][best_slot] & kRiverTsumogiriBit) != 0;
                }
            }
            for (int tile_slot = 0; tile_slot < 4; ++tile_slot) {
                if (!meld.present[tile_slot]) {
                    continue;
                }
                if (meld.called[tile_slot]) {
                    meld.exposure[tile_slot] = called_exposure;
                    meld.source[tile_slot] = source_abs;
                    meld.drawn[tile_slot] = called_drawn;
                } else {
                    meld.exposure[tile_slot] = call_raw;
                    meld.source[tile_slot] = kAbsentSeat;
                    meld.drawn[tile_slot] = false;
                }
            }
        }
    }

    // One pass over the 165 public candidates (96 discards, 64 meld tiles,
    // 5 indicators), preserving mahjax_tokens.py candidate order.
    int candidate_index = 0;
    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxRiverTiles; ++slot, ++candidate_index) {
            const u16 entry = state.players.river[seat][slot];
            if (entry == kEmptyRiver) {
                continue;
            }
            const int tile = static_cast<int>(entry & kRiverTileMask);
            const int face = tile_face(tile);
            const bool riichi = (entry & kRiverRiichiBit) != 0;
            const bool gray = (entry & kRiverGrayBit) != 0;
            if (face >= 0 && face < kTileTypes && riichi) {
                context.riichi_tile_present[face] = true;
                if (gray) {
                    context.riichi_called[seat] = true;
                }
            }
            if (gray) {
                continue;
            }
            if (face < 0 || face >= kTileTypes) {
                continue;
            }
            ++context.public_count[face];
            const bool red = tile >= kTileTypes;
            const bool drawn = (entry & kRiverTsumogiriBit) != 0;
            if (red) {
                ++context.public_red_count[face];
            }
            PublicCopy copy;
            copy.exposure = context.discard_position[seat][slot];
            copy.call = 0;
            copy.origin = 3;
            copy.owner_abs = seat;
            copy.source_abs = kAbsentSeat;
            copy.kind = riichi ? kKindRiichiDiscard : (drawn ? kKindTsumogiri : kKindDiscard);
            copy.index = candidate_index;
            copy.red = red;
            copy.drawn = drawn;
            context.public_top_length[face] =
                insert_public_copy(context.public_top[face], context.public_top_length[face], copy);
        }
    }
    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            const MeldInfo& meld = context.melds[seat][slot];
            for (int tile_slot = 0; tile_slot < 4; ++tile_slot, ++candidate_index) {
                if (!meld.present[tile_slot]) {
                    continue;
                }
                const int face = meld.face[tile_slot];
                ++context.public_count[face];
                if (meld.red[tile_slot]) {
                    ++context.public_red_count[face];
                }
                PublicCopy copy;
                copy.exposure = meld.exposure[tile_slot];
                copy.call = meld.call;
                copy.origin = 4;
                copy.owner_abs = seat;
                copy.source_abs = meld.source[tile_slot];
                copy.kind = meld.kind;
                copy.index = candidate_index;
                copy.red = meld.red[tile_slot];
                copy.drawn = meld.drawn[tile_slot];
                context.public_top_length[face] = insert_public_copy(
                    context.public_top[face],
                    context.public_top_length[face],
                    copy
                );
            }
        }
    }
    for (int index = 0; index < kMaxDoraIndicators; ++index, ++candidate_index) {
        if (!context.indicator_present[index]) {
            continue;
        }
        const int face = context.indicator_face[index];
        if (face < 0 || face >= kTileTypes) {
            continue;
        }
        ++context.public_count[face];
        if (context.indicator_red[index]) {
            ++context.public_red_count[face];
        }
        PublicCopy copy;
        copy.exposure = index + 1;
        copy.call = 0;
        copy.origin = 5;
        copy.owner_abs = kAbsentSeat;
        copy.source_abs = kAbsentSeat;
        copy.kind = 13;
        copy.index = candidate_index;
        copy.red = context.indicator_red[index];
        copy.drawn = false;
        context.public_top_length[face] =
            insert_public_copy(context.public_top[face], context.public_top_length[face], copy);
    }
}

}  // namespace token_wire_detail

// Optional v8 token wire side-band features and B2_pub public-observer mode.
struct TokenExtV8 {
    const float* seat_ext_4x27{nullptr};  // optional [4, 27] Seat rows 34..37 cols 21..47
    const float* rule_vec_12{nullptr};  // optional [12] Match cols 16..27
    const float* phase_vec_8{nullptr};  // optional [8] Match cols 28..35
    const float* rule_ext_5{nullptr};  // optional [5] Match cols 37..41
    bool public_observer_view{false};  // Match col 36 (B2_pub public-observer view)
};

namespace token_wire_detail {

template <typename Out>
MAHCU_HD inline void encode_actor_tokens_impl(const State& state, const TokenExtV8* ext, Out* out) {
    EncodingContext context;
    prepare_context(state, context);

    const bool public_view = (ext != nullptr) && ext->public_observer_view;
    const int actor = context.actor;
    for (int face = 0; face < kTileTypes; ++face) {
        const int hand_count = public_view ? 0 : static_cast<int>(state.players.hand[actor][face]);
        const bool own_red = !public_view && is_five_face(face) &&
            state.players.hand_with_red[actor][34 + face / 9] > 0;
        const bool is_drawn_face =
            !public_view && context.drawn_present && context.drawn_face == face;
        const int held = hand_count < 4 ? hand_count : 4;

        const int base = face * kTokenWidth;
        store_token(out, base + 0, static_cast<float>(hand_count));
        store_token(out, base + 1, own_red ? 1.0F : 0.0F);
        store_token(out, base + 2, is_drawn_face ? 1.0F : 0.0F);
        store_token(out, base + 3, (context.drawn_red && is_drawn_face) ? 1.0F : 0.0F);
        store_token(out, base + 4, static_cast<float>(context.public_count[face]));
        store_token(out, base + 5, static_cast<float>(context.public_red_count[face]));
        for (int index = 0; index < kMaxDoraIndicators; ++index) {
            const bool visible =
                context.indicator_present[index] && context.indicator_face[index] == face;
            store_token(out, base + kTokenIndicatorFirst + index, visible ? 1.0F : 0.0F);
        }

        for (int record = 0; record < kTokenCopyRecords; ++record) {
            const int offset = base + kTokenCopyRecordFirst + record * kTokenCopyRecordWidth;
            const bool own_present = record < held;
            if (own_present) {
                const bool own_drawn = is_drawn_face && record == (held - 1);
                const int origin = own_drawn ? 2 : 1;
                const bool has_concealed_red =
                    own_red && (is_drawn_face ? (!context.drawn_red && held >= 2) : (held >= 1));
                const int concealed_red_slot = is_drawn_face ? (held - 2) : (held - 1);
                const bool red = (own_drawn && own_red && context.drawn_red) ||
                    (has_concealed_red && record == concealed_red_slot);
                store_token(out, offset + 0, 1.0F);
                store_token(out, offset + 1, static_cast<float>(origin));
                store_token(out, offset + 2, 0.0F);
                store_token(out, offset + 3, static_cast<float>(kAbsentSeat));
                store_token(out, offset + 4, 0.0F);
                store_token(out, offset + 5, 0.0F);
                store_token(out, offset + 6, red ? 1.0F : 0.0F);
                store_token(out, offset + 7, own_drawn ? 1.0F : 0.0F);
                store_token(out, offset + 8, 0.0F);
                continue;
            }
            const int public_index = record - held;
            if (public_index < context.public_top_length[face]) {
                const PublicCopy& copy = context.public_top[face][public_index];
                const int owner =
                    copy.owner_abs < kPlayers ? mod4(copy.owner_abs - actor) : kAbsentSeat;
                const int source =
                    copy.source_abs < kPlayers ? mod4(copy.source_abs - actor) : kAbsentSeat;
                store_token(out, offset + 0, 1.0F);
                store_token(out, offset + 1, static_cast<float>(copy.origin));
                store_token(out, offset + 2, static_cast<float>(owner));
                store_token(out, offset + 3, static_cast<float>(source));
                store_token(
                    out,
                    offset + 4,
                    copy.exposure > 0 ? static_cast<float>(copy.exposure) * kInvHistoryScale : 0.0F
                );
                store_token(
                    out,
                    offset + 5,
                    copy.call > 0 ? static_cast<float>(copy.call) * kInvHistoryScale : 0.0F
                );
                store_token(out, offset + 6, copy.red ? 1.0F : 0.0F);
                store_token(out, offset + 7, copy.drawn ? 1.0F : 0.0F);
                store_token(out, offset + 8, static_cast<float>(copy.kind));
                continue;
            }
            for (int field = 0; field < kTokenCopyRecordWidth; ++field) {
                store_token(out, offset + field, 0.0F);
            }
        }
        store_token(
            out,
            base + kTokenReservedFeature,
            context.riichi_tile_present[face] ? 1.0F : 0.0F
        );
    }

    // Seat rows 34..37 (mahjax_tokens.py:668-722), with Kamicha init_wind tie-break.
    int rank[kPlayers] = {};
    for (int seat = 0; seat < kPlayers; ++seat) {
        int better = 0;
        for (int other = 0; other < kPlayers; ++other) {
            const bool ahead = state.round.score[other] > state.round.score[seat] ||
                (state.round.score[other] == state.round.score[seat] &&
                 state.round.init_wind[other] < state.round.init_wind[seat]);
            if (ahead) {
                ++better;
            }
        }
        rank[seat] = better + 1;
    }
    int last_public[kPlayers] = {};
    int last_discard[kPlayers] = {};
    int last_call[kPlayers] = {};
    int last_riichi[kPlayers] = {};
    for (int step = 0; step < kActionHistoryLength; ++step) {
        const int player = static_cast<int>(state.round.action_history[0][step]);
        const int action = static_cast<int>(state.round.action_history[1][step]);
        if (player < 0 || player >= kPlayers) {
            continue;
        }
        const int position = step + 1;
        last_public[player] = position;
        if (action >= 0 && action < kTileTypesWithRed) {
            last_discard[player] = position;
        }
        if ((action >= kActionChiL && action <= kActionChiRRed) || action == kActionPon ||
            action == kActionPonRed || action == kActionOpenKan ||
            (action >= kTileTypesWithRed && action < kActionTsumogiri)) {
            last_call[player] = position;
        }
        if (action == kActionRiichi) {
            last_riichi[player] = position;
        }
    }
    const int round_index = static_cast<int>(state.round.round);
    const int round_wind = round_index / 4;
    const int dealer = static_cast<int>(state.round.dealer);
    const bool furiten = !public_view &&
        (state.players.furiten_by_discard[actor] != 0 || state.players.furiten_by_pass[actor] != 0);
    const int furiten_ordinal = furiten ? (state.players.riichi[actor] != 0 ? 2 : 1) : 0;
    for (int relative = 0; relative < kPlayers; ++relative) {
        const int seat = (actor + relative) % kPlayers;
        const int base = (kTokenSeatToken + relative) * kTokenWidth;
        const int last_public_raw = last_public[seat];
        const int last_discard_raw = last_discard[seat];
        const int last_call_raw = last_call[seat];
        const int last_riichi_raw = last_riichi[seat];
        int riichi_state = 0;
        if (state.players.riichi[seat] != 0) {
            riichi_state = 2;
        } else if (state.players.riichi_declared[seat] != 0) {
            riichi_state = 1;
        }
        store_token(out, base + 0, 1.0F);
        store_token(out, base + 1, static_cast<float>(relative) * kInvThree);
        store_token(out, base + 2, static_cast<float>(state.round.seat_wind[seat]) * kInvThree);
        store_token(out, base + 3, dealer == seat ? 1.0F : 0.0F);
        store_token(out, base + 4, scale_score(state.round.score[seat]));
        store_token(out, base + 5, static_cast<float>(rank[seat] - 1) * kInvThree);
        store_token(out, base + 6, static_cast<float>(riichi_state) * kInvTwo);
        store_token(out, base + 7, static_cast<float>(state.players.ippatsu[seat]));
        store_token(out, base + 8, static_cast<float>(state.players.meld_counts[seat]) * kInvFour);
        store_token(
            out,
            base + 9,
            last_public_raw > 0 ? static_cast<float>(last_public_raw) * kInvHistoryScale : 0.0F
        );
        store_token(
            out,
            base + 10,
            last_discard_raw > 0 ? static_cast<float>(last_discard_raw) * kInvHistoryScale : 0.0F
        );
        store_token(
            out,
            base + 11,
            last_call_raw > 0 ? static_cast<float>(last_call_raw) * kInvHistoryScale : 0.0F
        );
        store_token(
            out,
            base + 12,
            last_riichi_raw > 0 ? static_cast<float>(last_riichi_raw) * kInvHistoryScale : 0.0F
        );
        store_token(out, base + 13, static_cast<float>(state.round.init_wind[seat]) * kInvThree);
        store_token(out, base + 14, state.current_player == seat ? 1.0F : 0.0F);
        store_token(
            out,
            base + 15,
            relative == 0 ? static_cast<float>(furiten_ordinal) * kInvThree : 0.0F
        );
        const bool is_self = relative == 0;
        const bool can_tsumo =
            !public_view && is_self && context.active && state.legal_action_mask[kActionTsumo] != 0;
        const bool can_riichi = !public_view && is_self && context.active &&
            state.legal_action_mask[kActionRiichi] != 0;
        store_token(out, base + 16, can_tsumo ? 1.0F : 0.0F);
        store_token(out, base + 17, can_riichi ? 1.0F : 0.0F);
        store_token(out, base + 18, static_cast<float>(mod4(dealer - seat)) * kInvThree);
        store_token(
            out,
            base + 19,
            static_cast<float>(mod4(static_cast<int>(state.round.seat_wind[seat]) - round_wind)) *
                kInvThree
        );
        store_token(out, base + 20, context.riichi_called[seat] ? 1.0F : 0.0F);
        const float* seat_ext = (ext != nullptr && ext->seat_ext_4x27 != nullptr)
            ? (ext->seat_ext_4x27 + relative * 27)
            : nullptr;
        for (int column = 21; column < kTokenWidth; ++column) {
            store_token(out, base + column, seat_ext != nullptr ? seat_ext[column - 21] : 0.0F);
        }
    }

    // Match row 38 (mahjax_tokens.py:724-773).
    const int match_base = kTokenMatchToken * kTokenWidth;
    const int live_wall_raw =
        state.round.next_deck_ix - static_cast<int>(state.round.last_deck_ix) + 1;
    const int live_wall = live_wall_raw > 0 ? live_wall_raw : 0;
    int kan_count = 0;
    for (int seat = 0; seat < kPlayers; ++seat) {
        kan_count += static_cast<int>(state.players.n_kan[seat]);
    }
    int phase = 0;
    if (context.active) {
        if (context.is_discard_node ||
            (!public_view && state.legal_action_mask[kActionTsumo] != 0)) {
            phase = 1;
        } else if (state.round.kan_declared != 0) {
            phase = 3;
        } else {
            phase = 2;
        }
    }
    int score_max = state.round.score[0];
    int score_min = state.round.score[0];
    for (int seat = 1; seat < kPlayers; ++seat) {
        if (state.round.score[seat] > score_max) {
            score_max = state.round.score[seat];
        }
        if (state.round.score[seat] < score_min) {
            score_min = state.round.score[seat];
        }
    }
    store_token(out, match_base + 0, 1.0F);
    store_token(out, match_base + 1, static_cast<float>(round_wind) * kInvThree);
    store_token(
        out,
        match_base + 2,
        static_cast<float>((round_index % 4 + 4) % 4 + 1) * kInvSixteen
    );
    store_token(out, match_base + 3, static_cast<float>(state.round.honba) * kInvEight);
    store_token(out, match_base + 4, static_cast<float>(state.round.kyotaku) * kInvFour);
    store_token(out, match_base + 5, static_cast<float>(mod4(dealer - actor)) * kInvThree);
    store_token(out, match_base + 6, static_cast<float>(live_wall) * kInvSeventy);
    store_token(out, match_base + 7, static_cast<float>(kan_count) * kInvFour);
    store_token(out, match_base + 8, static_cast<float>(phase) * kInvFive);
    store_token(out, match_base + 9, dealer == actor ? 1.0F : 0.0F);
    store_token(out, match_base + 10, static_cast<float>(state.round.seat_wind[actor]) * kInvThree);
    store_token(out, match_base + 11, static_cast<float>(round_index) * kInvSixteen);
    store_token(out, match_base + 12, scale_score(score_max - score_min));
    store_token(out, match_base + 13, scale_score(state.round.score[actor]));
    store_token(out, match_base + 14, static_cast<float>(rank[actor] - 1) * kInvThree);
    store_token(
        out,
        match_base + 15,
        static_cast<float>(mod4(static_cast<int>(state.current_player) - actor)) * kInvThree
    );
    for (int i = 0; i < kRuleVector12Width; ++i) {
        const float value =
            (ext != nullptr && ext->rule_vec_12 != nullptr) ? ext->rule_vec_12[i] : 0.0F;
        store_token(out, match_base + 16 + i, value);
    }
    for (int i = 0; i < 8; ++i) {
        const float value =
            (ext != nullptr && ext->phase_vec_8 != nullptr) ? ext->phase_vec_8[i] : 0.0F;
        store_token(out, match_base + 28 + i, value);
    }
    store_token(out, match_base + 36, public_view ? 1.0F : 0.0F);
    for (int i = 0; i < kRuleVectorExt5Width; ++i) {
        const float value =
            (ext != nullptr && ext->rule_ext_5 != nullptr) ? ext->rule_ext_5[i] : 0.0F;
        store_token(out, match_base + 37 + i, value);
    }
    for (int column = 42; column < kTokenWidth; ++column) {
        store_token(out, match_base + column, 0.0F);
    }
}

}  // namespace token_wire_detail

// Writes exactly 39*48 row-major float32 values.  Every element is written.
MAHCU_HD inline void encode_actor_tokens(const State& state, float* out) {
    token_wire_detail::encode_actor_tokens_impl(state, nullptr, out);
}

// Writes exactly 39*48 bfloat16 values as host-readable bit patterns.
MAHCU_HD inline void encode_actor_tokens_bf16(const State& state, std::uint16_t* out) {
    token_wire_detail::encode_actor_tokens_impl(state, nullptr, out);
}

// Writes v8 [39, 48] float32 tokens with optional side-band and B2_pub sanitization.
MAHCU_HD inline void encode_actor_tokens_v8(const State& state, const TokenExtV8* ext, float* out) {
    token_wire_detail::encode_actor_tokens_impl(state, ext, out);
}

// Writes v8 [39, 48] bfloat16 bit patterns with optional side-band and B2_pub sanitization.
MAHCU_HD inline void encode_actor_tokens_v8_bf16(
    const State& state,
    const TokenExtV8* ext,
    std::uint16_t* out
) {
    token_wire_detail::encode_actor_tokens_impl(state, ext, out);
}

#if defined(__CUDACC__)
// Device-native bfloat16 variant.  Same values as the bit-pattern writer.
MAHCU_HD inline void encode_actor_tokens_bf16(const State& state, __nv_bfloat16* out) {
    token_wire_detail::encode_actor_tokens_impl(state, nullptr, out);
}

MAHCU_HD inline void encode_actor_tokens_v8_bf16(
    const State& state,
    const TokenExtV8* ext,
    __nv_bfloat16* out
) {
    token_wire_detail::encode_actor_tokens_impl(state, ext, out);
}
#endif

// Writes exactly 87*16 row-major int32 descriptors.  Illegal actions are
// entirely -1, matching mahjax_actions.py:363-379.
MAHCU_HD inline void encode_action_descriptors(const State& state, std::int32_t* out) {
    using namespace token_wire_detail;
    for (int index = 0; index < kActionDescriptorInts; ++index) {
        out[index] = -1;
    }

    const int actor = static_cast<int>(state.current_player);
    const i8* hand = state.players.hand_with_red[actor];
    const int target = static_cast<int>(state.round.target);
    const int last_player = static_cast<int>(state.round.last_player);
    const int last_draw = static_cast<int>(state.round.last_draw);
    const bool kan_declared = state.round.kan_declared != 0;
    const bool riichi_discard_phase = state.players.riichi_declared[actor] != 0;
    const int target_face = tile_face(target);
    const bool target_red = is_red_tile_id(target);

    // Offered discard of the source seat (mahjax_actions.py:162-175).
    int offered_drawn = 0;
    {
        const int source_seat = last_player < 0 ? 0 : (last_player > 3 ? 3 : last_player);
        const int discard_count = static_cast<int>(state.players.discard_counts[source_seat]);
        int river_index = discard_count - 1;
        if (river_index < 0) {
            river_index = 0;
        }
        if (river_index > kMaxRiverTiles - 1) {
            river_index = kMaxRiverTiles - 1;
        }
        const u16 discard = state.players.river[source_seat][river_index];
        const bool discard_valid = last_player >= 0 && discard_count > 0 && discard != kEmptyRiver;
        offered_drawn = (discard_valid && (discard & kRiverTsumogiriBit) != 0) ? 1 : 0;
    }

    for (int action = 0; action < kActionDescriptorCount; ++action) {
        if (!action_legal(state, action)) {
            continue;
        }
        std::int32_t* row = out + action * kActionDescriptorWidth;
        const bool hand_discard = action < kTileTypesWithRed;
        const bool tsumogiri = action == kActionTsumogiri;
        const bool self_kan = action >= kTileTypesWithRed && action < kActionTsumogiri;
        const int kan_face = action - kTileTypesWithRed;
        const bool riichi = action == kActionRiichi;
        const bool tsumo = action == kActionTsumo;
        const bool ron = action == kActionRon;
        const bool pon = action == kActionPon || action == kActionPonRed;
        const bool open_kan = action == kActionOpenKan;
        const bool chi = action >= kActionChiL && action <= kActionChiRRed;
        const bool pass = action == kActionPass;
        const bool kyuushu = action == kActionKyuushu;
        const bool claim = pon || open_kan || chi || ron;
        const bool discard_family = hand_discard || tsumogiri;

        const bool has_pon =
            kan_face >= 0 && kan_face < kTileTypes && state.players.pon[actor][kan_face] > 0;
        const int kan_kind = has_pon ? kKindKakan : kKindAnkan;
        int kind = kKindAcceptAbortiveDraw;
        if (kyuushu) {
            kind = kKindAbortNineTerminals;
        }
        if (pass) {
            kind = kKindPass;
        }
        if (chi) {
            kind = kKindChi;
        }
        if (open_kan) {
            kind = kKindDaiminkan;
        }
        if (pon) {
            kind = kKindPon;
        }
        if (ron) {
            kind = kKindRon;
        }
        if (tsumo) {
            kind = kKindTsumo;
        }
        if (riichi) {
            kind = kKindRiichiDiscard;
        }
        if (self_kan) {
            kind = kan_kind;
        }
        if (discard_family) {
            kind = riichi_discard_phase ? kKindRiichiDiscard
                                        : (tsumogiri ? kKindTsumogiri : kKindDiscard);
        }

        const int source = claim ? mod4(last_player - actor) : kAbsentSeat;

        const bool kakan = self_kan && kind == kKindKakan;
        const bool ankan = self_kan && kind == kKindAnkan;
        int primary = -1;
        if (hand_discard) {
            primary = action;
        }
        if (tsumogiri) {
            primary = last_draw;
        }
        if (kakan) {
            primary = kan_face;
        }
        if (claim) {
            primary = target;
        }
        if (tsumo) {
            primary = last_draw;
        }
        const int primary_face = tile_face(primary);

        const bool kakan_red = is_five_face(kan_face) && own_red_count(hand, kan_face) > 0 &&
            own_black_count(hand, kan_face) == 0;
        int primary_red = 0;
        if (hand_discard) {
            primary_red = is_red_tile_id(action) ? 1 : 0;
        }
        if (tsumogiri) {
            primary_red = is_red_tile_id(last_draw) ? 1 : 0;
        }
        if (kakan) {
            primary_red = kakan_red ? 1 : 0;
        }
        if (claim) {
            primary_red = target_red ? 1 : 0;
        }
        if (tsumo) {
            primary_red = is_red_tile_id(last_draw) ? 1 : 0;
        }

        const int chi_slot =
            action >= kActionChiL && action <= kActionChiRRed ? action - kActionChiL : 0;
        const bool chi_red_action =
            action == kActionChiLRed || action == kActionChiMRed || action == kActionChiRRed;
        const int chi_first = target_face + chi_first_offset(chi_slot);
        const int chi_second = target_face + chi_second_offset(chi_slot);
        const bool chi_red_first =
            chi_red_action && is_five_face(chi_first) && own_red_count(hand, chi_first) > 0;
        const bool chi_red_second =
            chi_red_action && is_five_face(chi_second) && own_red_count(hand, chi_second) > 0;
        const bool pon_red = action == kActionPonRed && is_five_face(target_face) &&
            own_red_count(hand, target_face) > 0;
        const bool open_kan_red =
            is_five_face(target_face) && !target_red && own_red_count(hand, target_face) > 0;
        const bool ankan_red = is_five_face(kan_face) && own_red_count(hand, kan_face) > 0;

        int removal0 = -1;
        int removal1 = -1;
        int removal2 = -1;
        int removal3 = -1;
        if (hand_discard) {
            removal0 = tile_face(action);
        }
        if (tsumogiri) {
            removal0 = tile_face(last_draw);
        }
        if (self_kan) {
            removal0 = kan_face;
        }
        if (chi) {
            removal0 = chi_first;
        }
        if (pon || open_kan) {
            removal0 = target_face;
        }
        if (ankan) {
            removal1 = kan_face;
        }
        if (chi) {
            removal1 = chi_second;
        }
        if (pon || open_kan) {
            removal1 = target_face;
        }
        if (ankan) {
            removal2 = kan_face;
        }
        if (open_kan) {
            removal2 = target_face;
        }
        if (ankan) {
            removal3 = kan_face;
        }

        int removal_red0 = 0;
        int removal_red1 = 0;
        if (hand_discard) {
            removal_red0 = is_red_tile_id(action) ? 1 : 0;
        }
        if (tsumogiri) {
            removal_red0 = is_red_tile_id(last_draw) ? 1 : 0;
        }
        if (kakan) {
            removal_red0 = kakan_red ? 1 : 0;
        }
        if (ankan) {
            removal_red0 = ankan_red ? 1 : 0;
        }
        if (chi) {
            removal_red0 = chi_red_first ? 1 : 0;
        }
        if (pon) {
            removal_red0 = pon_red ? 1 : 0;
        }
        if (open_kan) {
            removal_red0 = open_kan_red ? 1 : 0;
        }
        if (chi) {
            removal_red1 = chi_red_second ? 1 : 0;
        }

        int from_draw = 0;
        if (tsumogiri) {
            from_draw = 1;
        } else if (claim) {
            from_draw = (ron && kan_declared) ? 0 : offered_drawn;
        }

        row[kActionId] = action;
        row[kActionKind] = kind;
        row[kActionSource] = source;
        row[kActionPrimaryFace] = primary_face;
        row[kActionPrimaryRed] = primary_red;
        row[kActionDrawnDiscard] = from_draw;
        row[kActionDeclareRiichi] = kind == kKindRiichiDiscard ? 1 : 0;
        row[kActionRemovalFirst + 0] = removal0;
        row[kActionRemovalFirst + 1] = removal1;
        row[kActionRemovalFirst + 2] = removal2;
        row[kActionRemovalFirst + 3] = removal3;
        row[kActionRemovalRedFirst + 0] = removal_red0;
        row[kActionRemovalRedFirst + 1] = removal_red1;
        row[kActionRemovalRedFirst + 2] = 0;
        row[kActionRemovalRedFirst + 3] = 0;
        row[kActionClaimIntent] =
            (kind == kKindChi || kind == kKindPon || kind == kKindDaiminkan || kind == kKindRon)
            ? 1
            : 0;
    }
}

}  // namespace mahcu
