#pragma once

namespace hydra3::tpu_host {

using namespace mahcu;

template <bool HasStage>
inline void MahCuTpuPool::pack_flat_part_payload_impl(
    const CohortBuffers& bf,
    FlatPartBuffer& fb,
    int n_maj,
    int n_min,
    RawKFlatBuffer* rk,
    std::size_t tick_base_g,
    bool skip_belief_targets
) {
    const auto& L = fb.layout;
    const int b_maj = L.b_maj;
    const int b_min = L.b_min;
    for (int j = n_maj; j < b_maj; ++j) {
        fb.maj_gids.ptr[j] = batch_;
    }
    for (int j = n_min; j < b_min; ++j) {
        fb.min_gids.ptr[j] = batch_;
    }

    u32* flat = fb.flat_u32.ptr;
    if (flat == nullptr) {
        fb.dirty_maj = 0;
        fb.dirty_min = 0;
        if constexpr (HasStage) {
            stage_raw_tick_into(bf, *rk, tick_base_g, skip_belief_targets);
        }
        return;
    }

    const int work_maj = std::max(n_maj, fb.dirty_maj);
    const int work_min = std::max(n_min, fb.dirty_min);
    const int total_work = work_maj + work_min;

    u32* meta = flat + L.meta_i32.start;
    u32* maj_el = meta;
    u32* maj_lc = meta + static_cast<std::size_t>(b_maj);
    u32* min_el = meta + static_cast<std::size_t>(2 * b_maj);
    u32* min_lc = meta + static_cast<std::size_t>(2 * b_maj + b_min);

    if constexpr (!HasStage) {
        (void)rk;
        (void)tick_base_g;
        (void)skip_belief_targets;
        if (total_work > 0) {
            pool_.parallel_for_dynamic(total_work, mem_copy_chunk(total_work), [&](int lo, int hi) {
                pack_flat_part_slot_range_no_stage(bf, fb, n_maj, n_min, work_maj, lo, hi);
            });
        }
    } else {
        const std::size_t evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool has_cf = wire_has_cand_feat(L.wire_version);
        u32* rk_base = rk->flat_u32.ptr;
        const FlatRawKLayout* RL = &rk->layout;

        auto copy_active_lane = [&](std::size_t gu,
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
            const std::size_t dst_g = tick_base_g + gu;
            if (L.packed_tok_pub) {
                const u16* src_meta =
                    bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems);
                const u32* src_tile =
                    bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words);
                std::memcpy(
                    flat + tok_meta_start + ju * static_cast<std::size_t>(kTokMetaU32Words),
                    src_meta,
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memcpy(
                    rk_base + RL->tok_meta_u16.start +
                        dst_g * static_cast<std::size_t>(kTokMetaU32Words),
                    src_meta,
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memcpy(
                    flat + tok_tile_start + ju * static_cast<std::size_t>(kTokTileU32Words),
                    src_tile,
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
                std::memcpy(
                    rk_base + RL->tok_tile_u32.start +
                        dst_g * static_cast<std::size_t>(kTokTileU32Words),
                    src_tile,
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                const u16* src_tok = bf.tok_pub_pad128.ptr + gu * 39U * 128U;
                std::memcpy(flat + tok_start + ju * 39U * 64U, src_tok, 39U * 128U * sizeof(u16));
                std::memcpy(
                    rk_base + RL->tok_pub_pad128_u16.start + dst_g * 39U * 64U,
                    src_tok,
                    39U * 128U * sizeof(u16)
                );
            }
            std::memcpy(
                rk_base + RL->priv_extra_u16.start +
                    dst_g * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
                bf.priv_extra.ptr +
                    gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
            );
            if (has_ext) {
                const u16* src_ext =
                    bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73);
                std::memcpy(
                    flat + ext_start + ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    src_ext,
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
                std::memcpy(
                    rk_base + RL->tok_ext_u16.start +
                        dst_g * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    src_ext,
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                const u16* src_cf =
                    bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73);
                std::memcpy(
                    flat + cf_start + ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    src_cf,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
                std::memcpy(
                    rk_base + RL->cand_feat_u16.start +
                        dst_g * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    src_cf,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            const u32* src_ev = bf.events_u32.ptr + gu * evu;
            std::memcpy(flat + ev_start + ju * evu, src_ev, evu * sizeof(u32));
            std::memcpy(rk_base + RL->events_u32.start + dst_g * evu, src_ev, evu * sizeof(u32));
            const i8* src_dbk = bf.desc_bk.ptr + gu * 32U * 16U;
            std::memcpy(flat + dbk_start + ju * 32U * 4U, src_dbk, 32U * 16U);
            std::memcpy(rk_base + RL->desc_bk.start + dst_g * 32U * 4U, src_dbk, 32U * 16U);
            const u32 el_val = static_cast<u32>(bf.event_lens.ptr[gu]);
            const u32 lc_val = static_cast<u32>(bf.legal_counts.ptr[gu]);
            el_dst[ju] = el_val;
            lc_dst[ju] = lc_val;
            rk_base[RL->event_lens.start + dst_g] = el_val;
            rk_base[RL->legal_counts.start + dst_g] = lc_val;
            if (!skip_belief_targets) {
                std::memcpy(
                    rk_base + RL->b1_cd1_u8.start + dst_g * 37U,
                    bf.b1_cd1_u8.ptr + gu * 4U * 37U,
                    4U * 37U
                );
                std::memcpy(
                    rk_base + RL->b2_wait_u32.start + dst_g * 6U,
                    bf.b2_wait_u64.ptr + gu * 3U,
                    3U * sizeof(u64)
                );
                std::memcpy(
                    rk_base + RL->b2_danger_u32.start + dst_g * 6U,
                    bf.b2_danger_u64.ptr + gu * 3U,
                    3U * sizeof(u64)
                );
                rk_base[RL->actor_seat.start + dst_g] = static_cast<u32>(bf.actor_seat.ptr[gu]);
            } else {
                rk_base[RL->lean_actor_seat_start() + dst_g] =
                    static_cast<u32>(bf.actor_seat.ptr[gu]);
            }
        };

        if (total_work > 0) {
            pool_.parallel_for_dynamic(total_work, mem_copy_chunk(total_work), [&](int lo, int hi) {
                for (int slot = lo; slot < hi; ++slot) {
                    if (slot < work_maj) {
                        const int j = slot;
                        const std::size_t ju = static_cast<std::size_t>(j);
                        if (j < n_maj) {
                            const std::size_t gu = static_cast<std::size_t>(fb.maj_gids.ptr[j]);
                            copy_active_lane(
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
                                        ju * 32U *
                                            static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                                    0,
                                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                                );
                            }
                            std::memset(flat + L.maj_ev_u32.start + ju * evu, 0, evu * sizeof(u32));
                            std::memset(
                                flat + L.maj_desc_bk_i8.start + ju * 32U * 4U,
                                0,
                                32U * 16U
                            );
                        }
                    } else {
                        const int j = slot - work_maj;
                        const std::size_t ju = static_cast<std::size_t>(j);
                        if (j < n_min) {
                            const std::size_t gu = static_cast<std::size_t>(fb.min_gids.ptr[j]);
                            copy_active_lane(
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
                            if (L.packed_tok_pub) {
                                std::memset(
                                    flat + L.min_tok_meta_u16.start +
                                        ju * static_cast<std::size_t>(kTokMetaU32Words),
                                    0,
                                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                                );
                                std::memset(
                                    flat + L.min_tok_tile_u32.start +
                                        ju * static_cast<std::size_t>(kTokTileU32Words),
                                    0,
                                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                                );
                            } else {
                                std::memset(
                                    flat + L.min_tok_u16.start + ju * 39U * 64U,
                                    0,
                                    39U * 128U * sizeof(u16)
                                );
                            }
                            if (has_ext) {
                                std::memset(
                                    flat + L.min_tok_ext_u16.start +
                                        ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                                    0,
                                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                                );
                            }
                            if (has_cf) {
                                std::memset(
                                    flat + L.min_cand_feat_u16.start +
                                        ju * 32U *
                                            static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                                    0,
                                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                                );
                            }
                            std::memset(flat + L.min_ev_u32.start + ju * evu, 0, evu * sizeof(u32));
                            std::memset(
                                flat + L.min_desc_bk_i8.start + ju * 32U * 4U,
                                0,
                                32U * 16U
                            );
                        }
                    }
                }
            });
        }
    }

    // Pad metadata on tail lanes [n_maj..b_maj) and [n_min..b_min) with el=0, lc=1 (zero NaN!)
    for (int j = n_maj; j < b_maj; ++j) {
        maj_el[static_cast<std::size_t>(j)] = 0U;
        maj_lc[static_cast<std::size_t>(j)] = 1U;
    }
    for (int j = n_min; j < b_min; ++j) {
        min_el[static_cast<std::size_t>(j)] = 0U;
        min_lc[static_cast<std::size_t>(j)] = 1U;
    }

    fb.dirty_maj = n_maj;
    fb.dirty_min = n_min;
}

}  // namespace hydra3::tpu_host
