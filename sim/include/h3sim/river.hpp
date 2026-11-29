// Packed river entries and their decode helpers.
//
// bit 8       tsumogiri
// bit 7       called away (the tile was claimed; grayed out on the table)
// bit 6       riichi discard
// bits 9-10   source seat distance for the caller
// bits 11-13  meld type: 1 pon, 2 open kan, 3-5 chi left/middle/right
// bits 0-5    tile face (0-36)
#pragma once

#include "h3sim/action.hpp"
#include "h3sim/common.hpp"

namespace h3sim {

inline constexpr u16 kEmptyRiver = 0xFFFF;
inline constexpr u16 kRiverTileMask = 0x3F;
inline constexpr u16 kRiverRiichiBit = 1U << 6;
inline constexpr u16 kRiverGrayBit = 1U << 7;
inline constexpr u16 kRiverTsumogiriBit = 1U << 8;
inline constexpr int kRiverSrcShift = 9;
inline constexpr int kRiverMeldTypeShift = 11;

H3SIM_HD inline u16 river_pack_discard(int tile, bool tsumogiri, bool riichi) {
    u16 packed = static_cast<u16>(static_cast<u16>(tile) & kRiverTileMask);
    packed = static_cast<u16>(packed | (tsumogiri ? kRiverTsumogiriBit : 0));
    packed = static_cast<u16>(packed | (riichi ? kRiverRiichiBit : 0));
    return packed;
}

H3SIM_HD inline int river_meld_type_from_action(int action) {
    if (action == kActionPon || action == kActionPonRed) {
        return 1;
    }
    if (action == kActionOpenKan) {
        return 2;
    }
    if (action == kActionChiL || action == kActionChiLRed) {
        return 3;
    }
    if (action == kActionChiM || action == kActionChiMRed) {
        return 4;
    }
    if (action == kActionChiR || action == kActionChiRRed) {
        return 5;
    }
    return 0;
}

// Marks the discard at (player, index) as claimed. Keeps the tile face and its
// riichi/tsumogiri bits; records the caller's distance and the call type.
H3SIM_HD inline u16 river_mark_claimed(u16 entry, int action, int src) {
    u16 packed = static_cast<u16>(entry & ~kRiverGrayBit);
    packed = static_cast<u16>(packed & ~(0x3U << kRiverSrcShift));
    packed = static_cast<u16>(packed & ~(0x7U << kRiverMeldTypeShift));
    packed = static_cast<u16>(packed | kRiverGrayBit);
    packed = static_cast<u16>(packed | (static_cast<u16>(src & 0x3) << kRiverSrcShift));
    packed = static_cast<u16>(packed | (static_cast<u16>(river_meld_type_from_action(action))
                                        << kRiverMeldTypeShift));
    return packed;
}

// -1 for an untouched slot.
H3SIM_HD inline int river_tile(u16 entry) {
    return entry == kEmptyRiver ? -1 : static_cast<int>(entry & kRiverTileMask);
}

H3SIM_HD inline int river_src(u16 entry) {
    return entry == kEmptyRiver ? 0 : static_cast<int>((entry >> kRiverSrcShift) & 0x3U);
}

H3SIM_HD inline bool river_is_called_away(u16 entry) {
    return entry != kEmptyRiver && (entry & kRiverGrayBit) != 0;
}

H3SIM_HD inline bool river_is_riichi(u16 entry) {
    return entry != kEmptyRiver && (entry & kRiverRiichiBit) != 0;
}

H3SIM_HD inline bool river_is_tsumogiri(u16 entry) {
    return entry != kEmptyRiver && (entry & kRiverTsumogiriBit) != 0;
}

} // namespace h3sim
