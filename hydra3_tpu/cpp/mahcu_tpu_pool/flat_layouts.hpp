#pragma once

namespace hydra3::tpu_host {

using namespace mahcu;

inline int validate_wire_version(int wire_version) {
    if (wire_version != kWireVersionV72 && wire_version != kWireVersionV73 &&
        wire_version != kTpuWireVersionV8) {
        throw std::invalid_argument(
            "wire_version must be 6 (v7.2), 7 (v7.3), or 8 (v6_ext16), got " +
            std::to_string(wire_version)
        );
    }
    return wire_version;
}

inline constexpr int max_events_for_wire(int wire_version) noexcept {
    return (wire_version == kWireVersionV73) ? kMaxEventsV73 : kMaxEventsV72;
}

inline constexpr int kTokMetaU32Words = kTokMetaU16Elems / 2;
static_assert(kTokMetaU32Words == 320, "tok_meta_u16 must span 320 uint32 words (1,280 B)");

inline void validate_packed_tok_pub(int wire_version, bool packed_tok_pub) {
    if (packed_tok_pub && wire_version != kWireVersionV72 && wire_version != kTpuWireVersionV8) {
        throw std::invalid_argument(
            "packed_tok_pub is only supported for wire_version 6 (v7.2) and 8 (v6_ext16), got " +
            std::to_string(wire_version)
        );
    }
}

struct SliceU32 {
    std::size_t start = 0;
    std::size_t end = 0;
};

struct FlatPartLayout {
    int b_maj = 0;
    int b_min = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;
    SliceU32 maj_tok_u16;
    SliceU32 min_tok_u16;
    SliceU32 maj_tok_meta_u16;
    SliceU32 min_tok_meta_u16;
    SliceU32 maj_tok_ext_u16;
    SliceU32 min_tok_ext_u16;
    SliceU32 maj_cand_feat_u16;
    SliceU32 min_cand_feat_u16;
    SliceU32 maj_tok_tile_u32;
    SliceU32 min_tok_tile_u32;
    SliceU32 maj_ev_u32;
    SliceU32 min_ev_u32;
    SliceU32 maj_desc_bk_i8;
    SliceU32 min_desc_bk_i8;
    SliceU32 meta_i32;
    std::size_t total_words = 0;

    [[nodiscard]] std::size_t split_tail_u32() const noexcept {
        return packed_tok_pub ? maj_tok_tile_u32.start : maj_ev_u32.start;
    }
};

inline FlatPartLayout compute_flat_part_layout(
    int b_maj,
    int b_min,
    int wire_version = kWireVersionV72,
    bool packed_tok_pub = false
) {
    if (b_maj < 0 || b_min < 0) {
        throw std::invalid_argument("flat_part_slices: b_maj and b_min must be non-negative");
    }
    const int wv = validate_wire_version(wire_version);
    validate_packed_tok_pub(wv, packed_tok_pub);
    const int max_ev = max_events_for_wire(wv);
    FlatPartLayout L{};
    L.b_maj = b_maj;
    L.b_min = b_min;
    L.wire_version = wv;
    L.max_events = max_ev;
    L.packed_tok_pub = packed_tok_pub;
    const std::size_t bm = static_cast<std::size_t>(b_maj);
    const std::size_t bn = static_cast<std::size_t>(b_min);
    const std::size_t evu = static_cast<std::size_t>(max_ev);
    std::size_t cur = 0;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    if (packed_tok_pub) {
        L.maj_tok_u16 = SliceU32{0, 0};
        L.min_tok_u16 = SliceU32{0, 0};
        L.maj_tok_meta_u16 = take(bm * static_cast<std::size_t>(kTokMetaU32Words));
        L.min_tok_meta_u16 = take(bn * static_cast<std::size_t>(kTokMetaU32Words));
    } else {
        L.maj_tok_u16 = take(bm * 39U * 64U);
        L.min_tok_u16 = take(bn * 39U * 64U);
        L.maj_tok_meta_u16 = SliceU32{0, 0};
        L.min_tok_meta_u16 = SliceU32{0, 0};
    }
    if (wire_has_tok_ext(wv)) {
        L.maj_tok_ext_u16 = take(bm * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
        L.min_tok_ext_u16 = take(bn * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
    } else {
        L.maj_tok_ext_u16 = SliceU32{cur, cur};
        L.min_tok_ext_u16 = SliceU32{cur, cur};
    }
    if (wire_has_cand_feat(wv)) {
        L.maj_cand_feat_u16 = take(bm * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2));
        L.min_cand_feat_u16 = take(bn * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2));
    } else {
        L.maj_cand_feat_u16 = SliceU32{cur, cur};
        L.min_cand_feat_u16 = SliceU32{cur, cur};
    }
    if (packed_tok_pub) {
        L.maj_tok_tile_u32 = take(bm * static_cast<std::size_t>(kTokTileU32Words));
        L.min_tok_tile_u32 = take(bn * static_cast<std::size_t>(kTokTileU32Words));
    } else {
        L.maj_tok_tile_u32 = SliceU32{cur, cur};
        L.min_tok_tile_u32 = SliceU32{cur, cur};
    }
    L.maj_ev_u32 = take(bm * evu);
    L.min_ev_u32 = take(bn * evu);
    L.maj_desc_bk_i8 = take(bm * 32U * 4U);
    L.min_desc_bk_i8 = take(bn * 32U * 4U);
    L.meta_i32 = take(2U * bm + 2U * bn);
    L.total_words = cur;
    return L;
}

struct FlatPart4Layout {
    int b[4] = {0, 0, 0, 0};
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;
    SliceU32 tok_u16[4];
    SliceU32 tok_meta_u16[4];
    SliceU32 tok_ext_u16[4];
    SliceU32 cand_feat_u16[4];
    SliceU32 tok_tile_u32[4];
    SliceU32 ev_u32[4];
    SliceU32 desc_bk_i8[4];
    SliceU32 meta_i32;
    std::size_t total_words = 0;

    [[nodiscard]] std::size_t split_tail_u32() const noexcept {
        return packed_tok_pub ? tok_tile_u32[0].start : ev_u32[0].start;
    }
};

inline FlatPart4Layout compute_flat_part4_layout(
    int b_h,
    int b_o0,
    int b_o1,
    int b_o2,
    int wire_version = kWireVersionV72,
    bool packed_tok_pub = false
) {
    if (b_h < 0 || b_o0 < 0 || b_o1 < 0 || b_o2 < 0) {
        throw std::invalid_argument("flat_part4_slices: bucket sizes must be non-negative");
    }
    const int wv = validate_wire_version(wire_version);
    validate_packed_tok_pub(wv, packed_tok_pub);
    const int max_ev = max_events_for_wire(wv);
    const std::size_t evu = static_cast<std::size_t>(max_ev);
    FlatPart4Layout L{};
    L.b[0] = b_h;
    L.b[1] = b_o0;
    L.b[2] = b_o1;
    L.b[3] = b_o2;
    L.wire_version = wv;
    L.max_events = max_ev;
    L.packed_tok_pub = packed_tok_pub;
    std::size_t cur = 0;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    std::size_t b_sum = 0;
    if (packed_tok_pub) {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.tok_u16[k] = SliceU32{0, 0};
            L.tok_meta_u16[k] = take(bk * static_cast<std::size_t>(kTokMetaU32Words));
            b_sum += bk;
        }
    } else {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.tok_u16[k] = take(bk * 39U * 64U);
            L.tok_meta_u16[k] = SliceU32{0, 0};
            b_sum += bk;
        }
    }
    if (wire_has_tok_ext(wv)) {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.tok_ext_u16[k] = take(bk * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
        }
    } else {
        for (int k = 0; k < 4; ++k) {
            L.tok_ext_u16[k] = SliceU32{cur, cur};
        }
    }
    if (wire_has_cand_feat(wv)) {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.cand_feat_u16[k] = take(bk * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2));
        }
    } else {
        for (int k = 0; k < 4; ++k) {
            L.cand_feat_u16[k] = SliceU32{cur, cur};
        }
    }
    if (packed_tok_pub) {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.tok_tile_u32[k] = take(bk * static_cast<std::size_t>(kTokTileU32Words));
        }
    } else {
        for (int k = 0; k < 4; ++k) {
            L.tok_tile_u32[k] = SliceU32{cur, cur};
        }
    }
    for (int k = 0; k < 4; ++k) {
        const auto bk = static_cast<std::size_t>(L.b[k]);
        L.ev_u32[k] = take(bk * evu);
    }
    for (int k = 0; k < 4; ++k) {
        const auto bk = static_cast<std::size_t>(L.b[k]);
        L.desc_bk_i8[k] = take(bk * 32U * 4U);
    }
    L.meta_i32 = take(2U * b_sum);
    L.total_words = cur;
    return L;
}

struct FlatRawKLayout {
    int k_steps = 0;
    int bc = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;
    SliceU32 tok_pub_pad128_u16;
    SliceU32 tok_meta_u16;
    SliceU32 priv_extra_u16;
    SliceU32 tok_ext_u16;
    SliceU32 cand_feat_u16;
    SliceU32 tok_tile_u32;
    SliceU32 events_u32;
    SliceU32 event_lens;
    SliceU32 desc_bk;
    SliceU32 legal_counts;
    SliceU32 b1_cd1_u8;
    SliceU32 b2_wait_u32;
    SliceU32 b2_danger_u32;
    SliceU32 actor_seat;
    std::size_t total_words = 0;

    [[nodiscard]] std::size_t split_tail_u32() const noexcept {
        return packed_tok_pub ? tok_tile_u32.start : events_u32.start;
    }

    [[nodiscard]] std::size_t lean_actor_seat_start() const noexcept {
        return b1_cd1_u8.start;
    }

    [[nodiscard]] std::size_t lean_total_words() const noexcept {
        return b1_cd1_u8.start + (actor_seat.end - actor_seat.start);
    }
};

inline FlatRawKLayout compute_flat_raw_k_layout(
    int k_steps,
    int bc,
    int wire_version = kWireVersionV72,
    bool packed_tok_pub = false
) {
    if (k_steps <= 0 || bc <= 0) {
        throw std::invalid_argument("flat_raw_k_slices: K and Bc must be positive");
    }
    const int wv = validate_wire_version(wire_version);
    validate_packed_tok_pub(wv, packed_tok_pub);
    const int max_ev = max_events_for_wire(wv);
    FlatRawKLayout L{};
    L.k_steps = k_steps;
    L.bc = bc;
    L.wire_version = wv;
    L.max_events = max_ev;
    L.packed_tok_pub = packed_tok_pub;
    const std::size_t M = static_cast<std::size_t>(k_steps) * static_cast<std::size_t>(bc);
    std::size_t cur = 0;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    // Split-BF16 prefix: tok_pub (or tok_meta_u16 when packed), priv_extra, tok_ext (v7/v8),
    // and cand_feat (v7) stay strictly BEFORE s_tail so host uploads all BF16 tensors in one
    // contiguous 1D DMA with zero width-changing bitcast.
    if (packed_tok_pub) {
        L.tok_pub_pad128_u16 = SliceU32{0, 0};
        L.tok_meta_u16 = take(M * static_cast<std::size_t>(kTokMetaU32Words));
    } else {
        L.tok_pub_pad128_u16 = take(M * 39U * 64U);
        L.tok_meta_u16 = SliceU32{0, 0};
    }
    L.priv_extra_u16 = take(M * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2));
    if (wire_has_tok_ext(wv)) {
        L.tok_ext_u16 = take(M * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
    } else {
        L.tok_ext_u16 = SliceU32{cur, cur};
    }
    if (wire_has_cand_feat(wv)) {
        L.cand_feat_u16 = take(M * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2));
    } else {
        L.cand_feat_u16 = SliceU32{cur, cur};
    }
    // u32 tail (starting at s_tail): tok_tile_u32 FIRST when packed, preserving exact trailing
    // b1/b2 -> actor_seat order so lean raw1_selfplay stripping works automatically.
    if (packed_tok_pub) {
        L.tok_tile_u32 = take(M * static_cast<std::size_t>(kTokTileU32Words));
    } else {
        L.tok_tile_u32 = SliceU32{cur, cur};
    }
    L.events_u32 = take(M * static_cast<std::size_t>(max_ev));
    L.event_lens = take(M);
    cur = (cur + 1023U) & ~std::size_t{1023U};
    L.desc_bk = take(M * 32U * 4U);
    L.legal_counts = take(M);
    L.b1_cd1_u8 = take(M * 37U);
    L.b2_wait_u32 = take(M * 6U);
    L.b2_danger_u32 = take(M * 6U);
    L.actor_seat = take(M);
    L.total_words = cur;
    return L;
}

}  // namespace hydra3::tpu_host
