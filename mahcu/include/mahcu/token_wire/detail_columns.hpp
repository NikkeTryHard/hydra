
#pragma once

namespace mahcu {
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

}  // namespace token_wire_detail
}  // namespace mahcu
