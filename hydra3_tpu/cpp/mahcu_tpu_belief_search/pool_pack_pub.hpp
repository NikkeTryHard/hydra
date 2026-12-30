#pragma once

#include "pool_step.hpp"

namespace hydra3::tpu_host {

inline FlatPartBuffer& BeliefSearchPool::pack_slot_flat_pub_u32(int slot, int bucket) {
    auto& bk = slot_bank(slot);
    if (bucket <= 0 || bucket > bk.capacity) {
        throw std::out_of_range("pack_slot_flat_pub_u32: bucket out of range");
    }
    if (bucket == bk.active_pub_bucket) {
        return *(bk.cur_pub_buf != nullptr ? bk.cur_pub_buf : &bk.flat_pub);
    }
    if (bk.compact_mode) {
        throw std::logic_error(
            "BeliefSearchPool::pack_slot_flat_pub_u32: "
            "incompatible with compacted slot; "
            "reload wave first"
        );
    }
    FlatPartBuffer& dst = bk.get_bucket_pub_buf(bucket);
    const auto& L = dst.layout;
    u32* base = dst.flat_u32.ptr;
    const auto bu = static_cast<std::size_t>(bucket);
    const auto evu = static_cast<std::size_t>(L.max_events);
    const bool has_ext = wire_has_tok_ext(L.wire_version);
    const bool has_cf = wire_has_cand_feat(L.wire_version);
    const bool is_packed = L.packed_tok_pub;
    auto* tok_d = is_packed ? nullptr : reinterpret_cast<u16*>(base + L.maj_tok_u16.start);
    auto* tok_meta_d =
        is_packed ? reinterpret_cast<u16*>(base + L.maj_tok_meta_u16.start) : nullptr;
    u32* tok_tile_d = is_packed ? (base + L.maj_tok_tile_u32.start) : nullptr;
    auto* ext_d = has_ext ? reinterpret_cast<u16*>(base + L.maj_tok_ext_u16.start) : nullptr;
    auto* cf_d = has_cf ? reinterpret_cast<u16*>(base + L.maj_cand_feat_u16.start) : nullptr;
    u32* ev_d = base + L.maj_ev_u32.start;
    auto* db_d = reinterpret_cast<i8*>(base + L.maj_desc_bk_i8.start);
    auto* el_d = reinterpret_cast<i32*>(base + L.meta_i32.start);
    auto* lc_d = reinterpret_cast<i32*>(base + L.meta_i32.start + bu);
    const int n_copy = std::min(bucket, bk.active_pub_bucket);
    auto copy_range = [&](int lo, int hi) {
        const int copy_hi = std::min(hi, n_copy);
        if (lo < copy_hi) {
            const auto lo_u = static_cast<std::size_t>(lo);
            const auto cnt = static_cast<std::size_t>(copy_hi - lo);
            if (is_packed) {
                std::memcpy(
                    tok_meta_d + lo_u * static_cast<std::size_t>(kTokMetaU16Elems),
                    bk.tok_meta_u16.ptr + lo_u * static_cast<std::size_t>(kTokMetaU16Elems),
                    cnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memcpy(
                    tok_tile_d + lo_u * static_cast<std::size_t>(kTokTileU32Words),
                    bk.tok_tile_u32.ptr + lo_u * static_cast<std::size_t>(kTokTileU32Words),
                    cnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memcpy(
                    tok_d + lo_u * 39U * 128U,
                    bk.tok_pub_u16.ptr + lo_u * 39U * 128U,
                    cnt * 39U * 128U * sizeof(u16)
                );
            }
            if (has_ext) {
                std::memcpy(
                    ext_d + lo_u * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    bk.tok_ext_u16.ptr + lo_u * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    cnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memcpy(
                    cf_d + lo_u * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    bk.cand_feat_u16.ptr + lo_u * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    cnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memcpy(ev_d + lo_u * evu, bk.events_u32.ptr + lo_u * evu, cnt * evu * sizeof(u32));
            std::memcpy(
                db_d + lo_u * 32U * 16U,
                bk.desc_bk.ptr + lo_u * 32U * 16U,
                cnt * 32U * 16U
            );
            std::memcpy(el_d + lo_u, bk.event_lens.ptr + lo_u, cnt * sizeof(i32));
            std::memcpy(lc_d + lo_u, bk.legal_counts.ptr + lo_u, cnt * sizeof(i32));
        }
        const int pad_lo = std::max(lo, n_copy);
        if (pad_lo < hi) {
            const auto plo = static_cast<std::size_t>(pad_lo);
            const auto pcnt = static_cast<std::size_t>(hi - pad_lo);
            if (is_packed) {
                std::memset(
                    tok_meta_d + plo * static_cast<std::size_t>(kTokMetaU16Elems),
                    0,
                    pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memset(
                    tok_tile_d + plo * static_cast<std::size_t>(kTokTileU32Words),
                    0,
                    pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memset(tok_d + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
            }
            if (has_ext) {
                std::memset(
                    ext_d + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    0,
                    pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memset(
                    cf_d + plo * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    0,
                    pcnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memset(ev_d + plo * evu, 0, pcnt * evu * sizeof(u32));
            std::memset(db_d + plo * 32U * 16U, 0, pcnt * 32U * 16U);
            std::memset(el_d + plo, 0, pcnt * sizeof(i32));
            for (int i = pad_lo; i < hi; ++i) {
                lc_d[static_cast<std::size_t>(i)] = 1;
            }
        }
    };
    const int work_hi = std::max(n_copy, dst.dirty_maj);
    if (work_hi > 0) {
        if (work_hi <= 128) {
            copy_range(0, work_hi);
        } else {
            const int max_chunk = (work_hi <= 1024) ? 16 : 32;
            const int raw_chunk =
                belief_detail::compute_chunk(work_hi, pool_.num_threads(), max_chunk);
            const int chunk = std::max(16, (raw_chunk / 16) * 16);
            pool_.parallel_for_dynamic(work_hi, chunk, copy_range);
        }
    }
    dst.dirty_maj = n_copy;
    return dst;
}

inline FlatPartBuffer& BeliefSearchPool::pack_slot_flat_pub_indexed_u32(
    int slot,
    const i32* lane_ids,
    int n_sel,
    int bucket
) {
    auto& bk = slot_bank(slot);
    if (bk.compact_mode) {
        throw std::logic_error(
            "BeliefSearchPool::pack_slot_flat_pub_indexed_u32: "
            "incompatible with compacted "
            "slot; reload wave first"
        );
    }
    if (bucket <= 0 || bucket > bk.capacity || n_sel < 0 || n_sel > bucket) {
        throw std::out_of_range("pack_slot_flat_pub_indexed_u32: invalid n_sel/bucket");
    }
    if (n_sel > 0 && lane_ids == nullptr) {
        throw std::invalid_argument("pack_slot_flat_pub_indexed_u32: null lane_ids");
    }
    for (int i = 0; i < n_sel; ++i) {
        const int src = lane_ids[i];
        if (src < 0 || src >= bk.active_pub_bucket) {
            throw std::out_of_range("pack_slot_flat_pub_indexed_u32: lane_id out of range");
        }
    }
    FlatPartBuffer& dst = bk.get_bucket_pub_buf(bucket);
    const auto& L = dst.layout;
    u32* base = dst.flat_u32.ptr;
    const auto bu = static_cast<std::size_t>(bucket);
    const auto evu = static_cast<std::size_t>(L.max_events);
    const bool has_ext = wire_has_tok_ext(L.wire_version);
    const bool has_cf = wire_has_cand_feat(L.wire_version);
    const bool is_packed = L.packed_tok_pub;
    auto* tok_d = is_packed ? nullptr : reinterpret_cast<u16*>(base + L.maj_tok_u16.start);
    auto* tok_meta_d =
        is_packed ? reinterpret_cast<u16*>(base + L.maj_tok_meta_u16.start) : nullptr;
    u32* tok_tile_d = is_packed ? (base + L.maj_tok_tile_u32.start) : nullptr;
    auto* ext_d = has_ext ? reinterpret_cast<u16*>(base + L.maj_tok_ext_u16.start) : nullptr;
    auto* cf_d = has_cf ? reinterpret_cast<u16*>(base + L.maj_cand_feat_u16.start) : nullptr;
    u32* ev_d = base + L.maj_ev_u32.start;
    auto* db_d = reinterpret_cast<i8*>(base + L.maj_desc_bk_i8.start);
    auto* el_d = reinterpret_cast<i32*>(base + L.meta_i32.start);
    auto* lc_d = reinterpret_cast<i32*>(base + L.meta_i32.start + bu);
    auto copy_range = [&](int lo, int hi) {
        const int copy_hi = std::min(hi, n_sel);
        for (int i = lo; i < copy_hi; ++i) {
            const int src = lane_ids[i];
            const auto iu = static_cast<std::size_t>(i);
            const auto su = static_cast<std::size_t>(src);
            if (is_packed) {
                std::memcpy(
                    tok_meta_d + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                    bk.tok_meta_u16.ptr + su * static_cast<std::size_t>(kTokMetaU16Elems),
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memcpy(
                    tok_tile_d + iu * static_cast<std::size_t>(kTokTileU32Words),
                    bk.tok_tile_u32.ptr + su * static_cast<std::size_t>(kTokTileU32Words),
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memcpy(
                    tok_d + iu * 39U * 128U,
                    bk.tok_pub_u16.ptr + su * 39U * 128U,
                    39U * 128U * sizeof(u16)
                );
            }
            if (has_ext) {
                std::memcpy(
                    ext_d + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    bk.tok_ext_u16.ptr + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memcpy(
                    cf_d + iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    bk.cand_feat_u16.ptr + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memcpy(ev_d + iu * evu, bk.events_u32.ptr + su * evu, evu * sizeof(u32));
            std::memcpy(db_d + iu * 32U * 16U, bk.desc_bk.ptr + su * 32U * 16U, 32U * 16U);
            el_d[iu] = bk.event_lens.ptr[su];
            lc_d[iu] = std::max(bk.legal_counts.ptr[su], 1);
        }
        const int pad_lo = std::max(lo, n_sel);
        if (pad_lo < hi) {
            const auto plo = static_cast<std::size_t>(pad_lo);
            const auto pcnt = static_cast<std::size_t>(hi - pad_lo);
            if (is_packed) {
                std::memset(
                    tok_meta_d + plo * static_cast<std::size_t>(kTokMetaU16Elems),
                    0,
                    pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memset(
                    tok_tile_d + plo * static_cast<std::size_t>(kTokTileU32Words),
                    0,
                    pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memset(tok_d + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
            }
            if (has_ext) {
                std::memset(
                    ext_d + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    0,
                    pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memset(
                    cf_d + plo * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    0,
                    pcnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memset(ev_d + plo * evu, 0, pcnt * evu * sizeof(u32));
            std::memset(db_d + plo * 32U * 16U, 0, pcnt * 32U * 16U);
            std::memset(el_d + plo, 0, pcnt * sizeof(i32));
            for (int i = pad_lo; i < hi; ++i) {
                lc_d[static_cast<std::size_t>(i)] = 1;
            }
        }
    };
    const int work_hi = std::max(n_sel, dst.dirty_maj);
    if (work_hi > 0) {
        if (work_hi <= 128) {
            copy_range(0, work_hi);
        } else {
            const int max_chunk = (work_hi <= 1024) ? 16 : 32;
            const int raw_chunk =
                belief_detail::compute_chunk(work_hi, pool_.num_threads(), max_chunk);
            const int chunk = std::max(16, (raw_chunk / 16) * 16);
            pool_.parallel_for_dynamic(work_hi, chunk, copy_range);
        }
    }
    dst.dirty_maj = n_sel;
    return dst;
}

}  // namespace hydra3::tpu_host
