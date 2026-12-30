#pragma once

#include "pool_latch.hpp"

namespace hydra3::tpu_host {

inline void BeliefSearchPool::clear_lane_pub_into(
    SearchSlotBank& bk,
    int orig_lane,
    const BeliefSearchPool::PubBufPtrs& pub,
    int pub_slot,
    bool zero_payload
) noexcept {
    const auto lu = static_cast<std::size_t>(orig_lane);
    const auto pu = static_cast<std::size_t>(pub_slot);
    if (zero_payload) {
        if (pub.packed_tok_pub) {
            std::memset(
                pub.tok_tile + pu * static_cast<std::size_t>(kTokTileU32Words),
                0,
                static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
            std::memset(
                pub.tok_meta + pu * static_cast<std::size_t>(kTokMetaU16Elems),
                0,
                static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
        } else {
            std::memset(pub.tok + pu * 39U * 128U, 0, 39U * 128U * sizeof(u16));
        }
        if (pub.has_ext) {
            std::memset(
                pub.ext + pu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                0,
                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (pub.has_cf) {
            std::memset(
                pub.cf + pu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                0,
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memset(pub.ev + pu * pub.evu, 0, pub.evu * sizeof(u32));
        std::memset(pub.db + pu * 32U * 16U, 0, 32U * 16U);
    }
    std::fill_n(bk.cand_action_id_bk.ptr + lu * 32U, 32U, -1);
    pub.el[pu] = 0;
    pub.lc[pu] = 1;
    bk.actor_seat.ptr[lu] = 0;
}

inline void BeliefSearchPool::clear_lane_pub(SearchSlotBank& bk, int lane) noexcept {
    clear_lane_pub_into(bk, lane, PubBufPtrs::from(bk.flat_pub), lane);
}

inline void BeliefSearchPool::encode_lane_pub_into(
    SearchSlotBank& bk,
    int orig_lane,
    const BeliefSearchPool::PubBufPtrs& pub,
    int pub_slot,
    bool encode_desc,
    bool encode_cand_feat
) const noexcept {
    const auto lu = static_cast<std::size_t>(orig_lane);
    const auto pu = static_cast<std::size_t>(pub_slot);
    const State& s = bk.states[lu];
    bk.actor_seat.ptr[lu] = s.current_player & 3;
    const bool is_v73 = (pub.wire_version == kWireVersionV73);
    const bool is_v8 = (pub.wire_version == kTpuWireVersionV8);
    ShantenOutV71 sh{};
    V72SharedForV73 v73_shared{};
    V72SharedForV73* v73_shared_ptr = is_v73 ? &v73_shared : nullptr;
    u16* v8_ext_dst = (is_v8 && pub.ext != nullptr)
        ? (pub.ext + pu * static_cast<std::size_t>(kTpuTokExtFloatsV8))
        : nullptr;
    if (pub.packed_tok_pub) {
        encode_actor_tokens_v72_packed(
            tables_,
            s,
            rules_,
            meta_,
            false,
            pub.tok_tile + pu * static_cast<std::size_t>(kTokTileU32Words),
            pub.tok_meta + pu * static_cast<std::size_t>(kTokMetaU16Elems),
            &sh,
            nullptr,
            v8_ext_dst
        );
    } else {
        encode_actor_tokens_v72_fast(
            tables_,
            s,
            rules_,
            meta_,
            false,
            pub.tok + pu * 39U * 128U,
            &sh,
            v73_shared_ptr,
            v8_ext_dst
        );
    }
    u32* ev_dst = pub.ev + pu * pub.evu;
    int el = 0;
    static_assert(sizeof(PublicEventV72) == sizeof(u32), "PublicEventV72 must be 4 bytes");
    if (is_v73) {
        PublicEventV72 ev_tmp[kMaxEventsV73];
        el = encode_public_events_v73(s, ev_tmp);
        if (el > 0) {
            std::memcpy(ev_dst, ev_tmp, static_cast<std::size_t>(el) * sizeof(u32));
        }
        if (el < kMaxEventsV73) {
            std::memset(ev_dst + el, 0, static_cast<std::size_t>(kMaxEventsV73 - el) * sizeof(u32));
        }
    } else {
        PublicEventV72 ev_tmp[kMaxEventsV72];
        el = encode_public_events_v72(s, ev_tmp);
        if (el > 0) {
            std::memcpy(ev_dst, ev_tmp, static_cast<std::size_t>(el) * sizeof(u32));
        }
        if (el < kMaxEventsV72) {
            std::memset(ev_dst + el, 0, static_cast<std::size_t>(kMaxEventsV72 - el) * sizeof(u32));
        }
    }
    pub.el[pu] = el;
    i8* bk_d = pub.db + pu * 32U * 16U;
    i32* aids = bk.cand_action_id_bk.ptr + lu * 32U;
    int lcc = 0;
    if (encode_desc) {
        i8 d_tmp[125 * 16];
        lcc = clamp_int(
            encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp),
            0,
            32
        );
        pub.lc[pu] = std::max(lcc, 1);
        if (lcc > 0) {
            std::memcpy(bk_d, d_tmp, static_cast<std::size_t>(lcc) * 16U);
        }
        if (lcc < 32) {
            std::memset(
                bk_d + static_cast<std::size_t>(lcc) * 16U,
                0,
                static_cast<std::size_t>(32 - lcc) * 16U
            );
        }
        for (int i = 0; i < lcc; ++i) {
            aids[i] = static_cast<i32>(static_cast<u8>(d_tmp[i * 16]));
        }
        for (int i = lcc; i < 32; ++i) {
            aids[i] = -1;
        }
    } else {
        pub.lc[pu] = 1;
        std::memset(bk_d, 0, 32U * 16U);
        std::fill_n(aids, 32U, -1);
    }
    if (is_v73) {
        encode_v73_ext_and_cand_feat(
            tables_,
            s,
            rules_,
            meta_,
            sh,
            encode_cand_feat ? bk_d : nullptr,
            encode_cand_feat ? lcc : 0,
            el,
            false,
            pub.ext + pu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            pub.cf + pu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            v73_shared_ptr
        );
    }
}

inline void BeliefSearchPool::copy_pub_lane(
    const BeliefSearchPool::PubBufPtrs& dst_pub,
    int dst_idx,
    const BeliefSearchPool::PubBufPtrs& src_pub,
    int src_idx
) noexcept {
    const auto du = static_cast<std::size_t>(dst_idx);
    const auto su = static_cast<std::size_t>(src_idx);
    if (dst_pub.packed_tok_pub) {
        copy_packed_row_256b<static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)>(
            dst_pub.tok_meta + du * static_cast<std::size_t>(kTokMetaU16Elems),
            src_pub.tok_meta + su * static_cast<std::size_t>(kTokMetaU16Elems)
        );
        copy_packed_row_256b<static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)>(
            dst_pub.tok_tile + du * static_cast<std::size_t>(kTokTileU32Words),
            src_pub.tok_tile + su * static_cast<std::size_t>(kTokTileU32Words)
        );
    } else {
        std::memcpy(
            dst_pub.tok + du * 39U * 128U,
            src_pub.tok + su * 39U * 128U,
            39U * 128U * sizeof(u16)
        );
    }
    if (dst_pub.has_ext) {
        std::memcpy(
            dst_pub.ext + du * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            src_pub.ext + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
        );
    }
    if (dst_pub.has_cf) {
        std::memcpy(
            dst_pub.cf + du * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            src_pub.cf + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
        );
    }
    std::memcpy(
        dst_pub.ev + du * dst_pub.evu,
        src_pub.ev + su * src_pub.evu,
        dst_pub.evu * sizeof(u32)
    );
    std::memcpy(dst_pub.db + du * 32U * 16U, src_pub.db + su * 32U * 16U, 32U * 16U);
    dst_pub.el[du] = src_pub.el[su];
    dst_pub.lc[du] = std::max(src_pub.lc[su], 1);
}

inline void BeliefSearchPool::copy_pub_span(
    const BeliefSearchPool::PubBufPtrs& dst_pub,
    int dst_lo,
    const BeliefSearchPool::PubBufPtrs& src_pub,
    int src_lo,
    int count
) noexcept {
    const auto du = static_cast<std::size_t>(dst_lo);
    const auto su = static_cast<std::size_t>(src_lo);
    const auto cnt = static_cast<std::size_t>(count);
    if (dst_pub.packed_tok_pub) {
        std::memcpy(
            dst_pub.tok_meta + du * static_cast<std::size_t>(kTokMetaU16Elems),
            src_pub.tok_meta + su * static_cast<std::size_t>(kTokMetaU16Elems),
            cnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
        );
        std::memcpy(
            dst_pub.tok_tile + du * static_cast<std::size_t>(kTokTileU32Words),
            src_pub.tok_tile + su * static_cast<std::size_t>(kTokTileU32Words),
            cnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
        );
    } else {
        std::memcpy(
            dst_pub.tok + du * 39U * 128U,
            src_pub.tok + su * 39U * 128U,
            cnt * 39U * 128U * sizeof(u16)
        );
    }
    if (dst_pub.has_ext) {
        std::memcpy(
            dst_pub.ext + du * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            src_pub.ext + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            cnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
        );
    }
    if (dst_pub.has_cf) {
        std::memcpy(
            dst_pub.cf + du * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            src_pub.cf + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            cnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
        );
    }
    std::memcpy(
        dst_pub.ev + du * dst_pub.evu,
        src_pub.ev + su * src_pub.evu,
        cnt * dst_pub.evu * sizeof(u32)
    );
    std::memcpy(dst_pub.db + du * 32U * 16U, src_pub.db + su * 32U * 16U, cnt * 32U * 16U);
    std::memcpy(dst_pub.el + du, src_pub.el + su, cnt * sizeof(i32));
    for (int i = 0; i < count; ++i) {
        dst_pub.lc[du + static_cast<std::size_t>(i)] =
            std::max(src_pub.lc[su + static_cast<std::size_t>(i)], 1);
    }
}

inline void BeliefSearchPool::zero_pub_lanes(
    const BeliefSearchPool::PubBufPtrs& dst_pub,
    int pad_lo,
    int pad_hi
) noexcept {
    const auto plo = static_cast<std::size_t>(pad_lo);
    const auto pcnt = static_cast<std::size_t>(pad_hi - pad_lo);
    if (dst_pub.packed_tok_pub) {
        std::memset(
            dst_pub.tok_meta + plo * static_cast<std::size_t>(kTokMetaU16Elems),
            0,
            pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
        );
        std::memset(
            dst_pub.tok_tile + plo * static_cast<std::size_t>(kTokTileU32Words),
            0,
            pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
        );
    } else {
        std::memset(dst_pub.tok + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
    }
    if (dst_pub.has_ext) {
        std::memset(
            dst_pub.ext + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            0,
            pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
        );
    }
    if (dst_pub.has_cf) {
        std::memset(
            dst_pub.cf + plo * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            0,
            pcnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
        );
    }
    std::memset(dst_pub.ev + plo * dst_pub.evu, 0, pcnt * dst_pub.evu * sizeof(u32));
    std::memset(dst_pub.db + plo * 32U * 16U, 0, pcnt * 32U * 16U);
    std::memset(dst_pub.el + plo, 0, pcnt * sizeof(i32));
    for (int i = pad_lo; i < pad_hi; ++i) {
        dst_pub.lc[static_cast<std::size_t>(i)] = 1;
    }
}

}  // namespace hydra3::tpu_host
