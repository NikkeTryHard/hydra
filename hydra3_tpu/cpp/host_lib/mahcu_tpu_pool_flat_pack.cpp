#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

void MahCuTpuPool::pack_single_game_into_flat_maj(
    const CohortBuffers& bf,
    FlatPartBuffer& fb,
    std::size_t ju,
    std::size_t gu
) noexcept {
    const auto& L = fb.layout;
    u32* flat = fb.flat_u32.ptr;
    const std::size_t evu = static_cast<std::size_t>(L.max_events);
    const bool has_ext = wire_has_tok_ext(L.wire_version);
    const bool has_cf = wire_has_cand_feat(L.wire_version);
    if (L.packed_tok_pub) {
        std::memcpy(
            flat + L.maj_tok_meta_u16.start + ju * static_cast<std::size_t>(kTokMetaU32Words),
            bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
            static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
        );
        std::memcpy(
            flat + L.maj_tok_tile_u32.start + ju * static_cast<std::size_t>(kTokTileU32Words),
            bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
            static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
        );
    } else {
        std::memcpy(
            flat + L.maj_tok_u16.start + ju * 39U * 64U,
            bf.tok_pub_pad128.ptr + gu * 39U * 128U,
            39U * 128U * sizeof(u16)
        );
    }
    if (has_ext) {
        std::memcpy(
            flat + L.maj_tok_ext_u16.start +
                ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
            bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
        );
    }
    if (has_cf) {
        std::memcpy(
            flat + L.maj_cand_feat_u16.start +
                ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
            bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
        );
    }
    std::memcpy(
        flat + L.maj_ev_u32.start + ju * evu,
        bf.events_u32.ptr + gu * evu,
        evu * sizeof(u32)
    );
    std::memcpy(
        flat + L.maj_desc_bk_i8.start + ju * 32U * 4U,
        bf.desc_bk.ptr + gu * 32U * 16U,
        32U * 16U
    );
    u32* meta = flat + L.meta_i32.start;
    meta[ju] = static_cast<u32>(bf.event_lens.ptr[gu]);
    meta[static_cast<std::size_t>(L.b_maj) + ju] = static_cast<u32>(bf.legal_counts.ptr[gu]);
}

void MahCuTpuPool::finalize_direct_maj_flat_part(FlatPartBuffer& fb) noexcept {
    const auto& L = fb.layout;
    const int b_maj = L.b_maj;
    const std::size_t evu = static_cast<std::size_t>(L.max_events);
    const bool has_ext = wire_has_tok_ext(L.wire_version);
    const bool has_cf = wire_has_cand_feat(L.wire_version);
    for (int g = 0; g < batch_; ++g) {
        fb.maj_gids.ptr[g] = g;
    }
    for (int j = batch_; j < b_maj; ++j) {
        fb.maj_gids.ptr[j] = batch_;
    }
    u32* flat = fb.flat_u32.ptr;
    if (flat != nullptr) {
        const int work_maj = std::max(batch_, fb.dirty_maj);
        for (int j = batch_; j < work_maj; ++j) {
            const std::size_t ju = static_cast<std::size_t>(j);
            if (L.packed_tok_pub) {
                std::memset(
                    flat + L.maj_tok_meta_u16.start +
                        ju * static_cast<std::size_t>(kTokMetaU32Words),
                    0,
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memset(
                    flat + L.maj_tok_tile_u32.start +
                        ju * static_cast<std::size_t>(kTokTileU32Words),
                    0,
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memset(
                    flat + L.maj_tok_u16.start + ju * 39U * 64U,
                    0,
                    39U * 128U * sizeof(u16)
                );
            }
            if (has_ext) {
                std::memset(
                    flat + L.maj_tok_ext_u16.start +
                        ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    0,
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memset(
                    flat + L.maj_cand_feat_u16.start +
                        ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    0,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memset(flat + L.maj_ev_u32.start + ju * evu, 0, evu * sizeof(u32));
            std::memset(flat + L.maj_desc_bk_i8.start + ju * 32U * 4U, 0, 32U * 16U);
        }
        u32* meta = flat + L.meta_i32.start;
        u32* maj_el = meta;
        u32* maj_lc = meta + static_cast<std::size_t>(b_maj);
        for (int j = batch_; j < b_maj; ++j) {
            const std::size_t ju = static_cast<std::size_t>(j);
            maj_el[ju] = 0U;
            maj_lc[ju] = 1U;
        }
    }
    fb.dirty_maj = batch_;
    fb.dirty_min = 0;
    fb.last_n_maj = batch_;
    fb.last_n_min = 0;
    fb.last_n_alive = batch_;
    fb.last_overflow = false;
}

void MahCuTpuPool::stage_raw_tick_into(
    const CohortBuffers& bf,
    RawKFlatBuffer& rk,
    std::size_t tick_base_g,
    bool skip_belief_targets
) {
    const auto& L = rk.layout;
    u32* base = rk.flat_u32.ptr;
    const std::size_t evu = static_cast<std::size_t>(max_events_);
    const bool has_ext = wire_has_tok_ext(wire_version_);
    const bool has_cf = wire_has_cand_feat(wire_version_);

    pool_.parallel_for_dynamic(batch_, mem_copy_chunk(batch_), [&](int lo, int hi) {
        const std::size_t lo_u = static_cast<std::size_t>(lo);
        const std::size_t cnt = static_cast<std::size_t>(hi - lo);
        const std::size_t dst_g = tick_base_g + lo_u;

        if (L.packed_tok_pub) {
            std::memcpy(
                base + L.tok_meta_u16.start + dst_g * static_cast<std::size_t>(kTokMetaU32Words),
                bf.tok_meta_u16.ptr + lo_u * static_cast<std::size_t>(kTokMetaU16Elems),
                cnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
            std::memcpy(
                base + L.tok_tile_u32.start + dst_g * static_cast<std::size_t>(kTokTileU32Words),
                bf.tok_tile_u32.ptr + lo_u * static_cast<std::size_t>(kTokTileU32Words),
                cnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
        } else {
            std::memcpy(
                base + L.tok_pub_pad128_u16.start + dst_g * 39U * 64U,
                bf.tok_pub_pad128.ptr + lo_u * 39U * 128U,
                cnt * 39U * 128U * sizeof(u16)
            );
        }
        std::memcpy(
            base + L.priv_extra_u16.start +
                dst_g * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
            bf.priv_extra.ptr +
                lo_u * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            cnt * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
        );
        if (has_ext) {
            std::memcpy(
                base + L.tok_ext_u16.start +
                    dst_g * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                bf.tok_ext.ptr + lo_u * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                cnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (has_cf) {
            std::memcpy(
                base + L.cand_feat_u16.start +
                    dst_g * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                bf.cand_feat.ptr + lo_u * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                cnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memcpy(
            base + L.events_u32.start + dst_g * evu,
            bf.events_u32.ptr + lo_u * evu,
            cnt * evu * sizeof(u32)
        );
        std::memcpy(base + L.event_lens.start + dst_g, bf.event_lens.ptr + lo_u, cnt * sizeof(i32));
        std::memcpy(
            base + L.desc_bk.start + dst_g * 32U * 4U,
            bf.desc_bk.ptr + lo_u * 32U * 16U,
            cnt * 32U * 16U
        );
        std::memcpy(
            base + L.legal_counts.start + dst_g,
            bf.legal_counts.ptr + lo_u,
            cnt * sizeof(i32)
        );
        if (!skip_belief_targets) {
            std::memcpy(
                base + L.b1_cd1_u8.start + dst_g * 37U,
                bf.b1_cd1_u8.ptr + lo_u * 4U * 37U,
                cnt * 4U * 37U
            );
            std::memcpy(
                base + L.b2_wait_u32.start + dst_g * 6U,
                bf.b2_wait_u64.ptr + lo_u * 3U,
                cnt * 3U * sizeof(u64)
            );
            std::memcpy(
                base + L.b2_danger_u32.start + dst_g * 6U,
                bf.b2_danger_u64.ptr + lo_u * 3U,
                cnt * 3U * sizeof(u64)
            );
            std::memcpy(
                base + L.actor_seat.start + dst_g,
                bf.actor_seat.ptr + lo_u,
                cnt * sizeof(i32)
            );
        } else {
            std::memcpy(
                base + L.lean_actor_seat_start() + dst_g,
                bf.actor_seat.ptr + lo_u,
                cnt * sizeof(i32)
            );
        }
    });
}

void MahCuTpuPool::pack_flat_part_slot_range_no_stage(
    const CohortBuffers& bf,
    FlatPartBuffer& fb,
    int n_maj,
    int n_min,
    int work_maj,
    int lo,
    int hi
) noexcept {
    const auto& L = fb.layout;
    u32* flat = fb.flat_u32.ptr;
    const std::size_t evu = static_cast<std::size_t>(L.max_events);
    const bool has_ext = wire_has_tok_ext(L.wire_version);
    const bool has_cf = wire_has_cand_feat(L.wire_version);
    const int b_maj = L.b_maj;
    const int b_min = L.b_min;

    u32* meta = flat + L.meta_i32.start;
    u32* maj_el = meta;
    u32* maj_lc = meta + static_cast<std::size_t>(b_maj);
    u32* min_el = meta + static_cast<std::size_t>(2 * b_maj);
    u32* min_lc = meta + static_cast<std::size_t>(2 * b_maj + b_min);

    auto copy_lane = [&](std::size_t gu,
                         std::size_t ju,
                         std::size_t tok_start,
                         std::size_t tok_meta_start,
                         std::size_t tok_tile_start,
                         std::size_t ext_start,
                         std::size_t cf_start,
                         std::size_t ev_start,
                         std::size_t dbk_start,
                         u32* el_dst,
                         u32* lc_dst) noexcept {
        if (L.packed_tok_pub) {
            std::memcpy(
                flat + tok_meta_start + ju * static_cast<std::size_t>(kTokMetaU32Words),
                bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
            std::memcpy(
                flat + tok_tile_start + ju * static_cast<std::size_t>(kTokTileU32Words),
                bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
        } else {
            std::memcpy(
                flat + tok_start + ju * 39U * 64U,
                bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                39U * 128U * sizeof(u16)
            );
        }
        if (has_ext) {
            std::memcpy(
                flat + ext_start + ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (has_cf) {
            std::memcpy(
                flat + cf_start + ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memcpy(flat + ev_start + ju * evu, bf.events_u32.ptr + gu * evu, evu * sizeof(u32));
        std::memcpy(flat + dbk_start + ju * 32U * 4U, bf.desc_bk.ptr + gu * 32U * 16U, 32U * 16U);
        el_dst[ju] = static_cast<u32>(bf.event_lens.ptr[gu]);
        lc_dst[ju] = static_cast<u32>(bf.legal_counts.ptr[gu]);
    };

    auto zero_lane = [&](std::size_t ju,
                         std::size_t tok_start,
                         std::size_t tok_meta_start,
                         std::size_t tok_tile_start,
                         std::size_t ext_start,
                         std::size_t cf_start,
                         std::size_t ev_start,
                         std::size_t dbk_start) noexcept {
        if (L.packed_tok_pub) {
            std::memset(
                flat + tok_meta_start + ju * static_cast<std::size_t>(kTokMetaU32Words),
                0,
                static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
            std::memset(
                flat + tok_tile_start + ju * static_cast<std::size_t>(kTokTileU32Words),
                0,
                static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
        } else {
            std::memset(flat + tok_start + ju * 39U * 64U, 0, 39U * 128U * sizeof(u16));
        }
        if (has_ext) {
            std::memset(
                flat + ext_start + ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                0,
                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (has_cf) {
            std::memset(
                flat + cf_start + ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                0,
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memset(flat + ev_start + ju * evu, 0, evu * sizeof(u32));
        std::memset(flat + dbk_start + ju * 32U * 4U, 0, 32U * 16U);
    };

    for (int slot = lo; slot < hi; ++slot) {
        if (slot < work_maj) {
            const int j = slot;
            const std::size_t ju = static_cast<std::size_t>(j);
            if (j < n_maj) {
                const std::size_t gu = static_cast<std::size_t>(fb.maj_gids.ptr[j]);
                copy_lane(
                    gu,
                    ju,
                    L.maj_tok_u16.start,
                    L.maj_tok_meta_u16.start,
                    L.maj_tok_tile_u32.start,
                    L.maj_tok_ext_u16.start,
                    L.maj_cand_feat_u16.start,
                    L.maj_ev_u32.start,
                    L.maj_desc_bk_i8.start,
                    maj_el,
                    maj_lc
                );
            } else {
                zero_lane(
                    ju,
                    L.maj_tok_u16.start,
                    L.maj_tok_meta_u16.start,
                    L.maj_tok_tile_u32.start,
                    L.maj_tok_ext_u16.start,
                    L.maj_cand_feat_u16.start,
                    L.maj_ev_u32.start,
                    L.maj_desc_bk_i8.start
                );
            }
        } else {
            const int j = slot - work_maj;
            const std::size_t ju = static_cast<std::size_t>(j);
            if (j < n_min) {
                const std::size_t gu = static_cast<std::size_t>(fb.min_gids.ptr[j]);
                copy_lane(
                    gu,
                    ju,
                    L.min_tok_u16.start,
                    L.min_tok_meta_u16.start,
                    L.min_tok_tile_u32.start,
                    L.min_tok_ext_u16.start,
                    L.min_cand_feat_u16.start,
                    L.min_ev_u32.start,
                    L.min_desc_bk_i8.start,
                    min_el,
                    min_lc
                );
            } else {
                zero_lane(
                    ju,
                    L.min_tok_u16.start,
                    L.min_tok_meta_u16.start,
                    L.min_tok_tile_u32.start,
                    L.min_tok_ext_u16.start,
                    L.min_cand_feat_u16.start,
                    L.min_ev_u32.start,
                    L.min_desc_bk_i8.start
                );
            }
        }
    }
}

void MahCuTpuPool::pack_flat_part_payload(
    const CohortBuffers& bf,
    FlatPartBuffer& fb,
    int n_maj,
    int n_min
) {
    pack_flat_part_payload_impl<false>(bf, fb, n_maj, n_min, nullptr, 0U, false);
}

void MahCuTpuPool::pack_flat_part4_slot_range_no_stage(
    const CohortBuffers& bf,
    FlatPart4Buffer& fb,
    const int n[4],
    const int off[4],
    int lo,
    int hi
) noexcept {
    const auto& L = fb.layout;
    u32* flat = fb.flat_u32.ptr;
    const std::size_t evu = static_cast<std::size_t>(L.max_events);
    const bool has_ext = wire_has_tok_ext(L.wire_version);
    const bool has_cf = wire_has_cand_feat(L.wire_version);

    u32* meta = flat + L.meta_i32.start;
    u32* el_ptr[4] = {};
    u32* lc_ptr[4] = {};
    std::size_t moff = 0U;
    for (int k = 0; k < 4; ++k) {
        const auto bk = static_cast<std::size_t>(L.b[k]);
        el_ptr[k] = meta + moff;
        lc_ptr[k] = meta + moff + bk;
        moff += 2U * bk;
    }

    for (int slot = lo; slot < hi; ++slot) {
        int k = 0;
        while (k < 3 && slot >= off[k + 1]) {
            ++k;
        }
        const int j = slot - off[k];
        const std::size_t ju = static_cast<std::size_t>(j);
        if (j < n[k]) {
            const std::size_t gu = static_cast<std::size_t>(fb.gids[k].ptr[j]);
            if (L.packed_tok_pub) {
                std::memcpy(
                    flat + L.tok_meta_u16[k].start +
                        ju * static_cast<std::size_t>(kTokMetaU32Words),
                    bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memcpy(
                    flat + L.tok_tile_u32[k].start +
                        ju * static_cast<std::size_t>(kTokTileU32Words),
                    bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memcpy(
                    flat + L.tok_u16[k].start + ju * 39U * 64U,
                    bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                    39U * 128U * sizeof(u16)
                );
            }
            if (has_ext) {
                std::memcpy(
                    flat + L.tok_ext_u16[k].start +
                        ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memcpy(
                    flat + L.cand_feat_u16[k].start +
                        ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memcpy(
                flat + L.ev_u32[k].start + ju * evu,
                bf.events_u32.ptr + gu * evu,
                evu * sizeof(u32)
            );
            std::memcpy(
                flat + L.desc_bk_i8[k].start + ju * 32U * 4U,
                bf.desc_bk.ptr + gu * 32U * 16U,
                32U * 16U
            );
            el_ptr[k][ju] = static_cast<u32>(bf.event_lens.ptr[gu]);
            lc_ptr[k][ju] = static_cast<u32>(bf.legal_counts.ptr[gu]);
        } else {
            if (L.packed_tok_pub) {
                std::memset(
                    flat + L.tok_meta_u16[k].start +
                        ju * static_cast<std::size_t>(kTokMetaU32Words),
                    0,
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memset(
                    flat + L.tok_tile_u32[k].start +
                        ju * static_cast<std::size_t>(kTokTileU32Words),
                    0,
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memset(
                    flat + L.tok_u16[k].start + ju * 39U * 64U,
                    0,
                    39U * 128U * sizeof(u16)
                );
            }
            if (has_ext) {
                std::memset(
                    flat + L.tok_ext_u16[k].start +
                        ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    0,
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memset(
                    flat + L.cand_feat_u16[k].start +
                        ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    0,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memset(flat + L.ev_u32[k].start + ju * evu, 0, evu * sizeof(u32));
            std::memset(flat + L.desc_bk_i8[k].start + ju * 32U * 4U, 0, 32U * 16U);
        }
    }
}

}  // namespace hydra3::tpu_host
