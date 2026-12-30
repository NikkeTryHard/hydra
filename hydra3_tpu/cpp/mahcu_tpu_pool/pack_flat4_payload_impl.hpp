#pragma once

namespace hydra3::tpu_host {

using namespace mahcu;

template <bool HasStage>
inline void MahCuTpuPool::pack_flat_part4_payload_impl(
    const CohortBuffers& bf,
    FlatPart4Buffer& fb,
    const int n[4],
    const i32* skip_gids,
    int n_skip,
    RawKFlatBuffer* rk,
    std::size_t tick_base_g,
    bool skip_belief_targets
) {
    const auto& L = fb.layout;
    u32* flat = fb.flat_u32.ptr;
    if (flat == nullptr) {
        for (int k = 0; k < 4; ++k) {
            fb.dirty[k] = 0;
        }
        if constexpr (HasStage) {
            stage_raw_tick_into(bf, *rk, tick_base_g, skip_belief_targets);
        }
        return;
    }

    int work[4] = {};
    int off[4] = {};
    int total_pack = 0;
    for (int k = 0; k < 4; ++k) {
        work[k] = std::max(n[k], fb.dirty[k]);
        off[k] = total_pack;
        total_pack += work[k];
    }
    const int total_work = total_pack + (HasStage ? n_skip : 0);

    u32* meta = flat + L.meta_i32.start;
    u32* el_ptr[4] = {};
    u32* lc_ptr[4] = {};
    std::size_t moff = 0;
    for (int k = 0; k < 4; ++k) {
        const auto bk = static_cast<std::size_t>(L.b[k]);
        el_ptr[k] = meta + moff;
        lc_ptr[k] = meta + moff + bk;
        moff += 2U * bk;
    }

    const std::size_t evu = static_cast<std::size_t>(L.max_events);
    const bool has_ext = wire_has_tok_ext(L.wire_version);
    const bool has_cf = wire_has_cand_feat(L.wire_version);
    [[maybe_unused]] u32* rk_base = nullptr;
    [[maybe_unused]] const FlatRawKLayout* RL = nullptr;
    if constexpr (HasStage) {
        rk_base = rk->flat_u32.ptr;
        RL = &rk->layout;
    } else {
        (void)skip_gids;
        (void)rk;
        (void)tick_base_g;
        (void)skip_belief_targets;
    }

    if (total_work > 0) {
        pool_.parallel_for_dynamic(total_work, mem_copy_chunk(total_work), [&](int lo, int hi) {
            for (int slot = lo; slot < hi; ++slot) {
                if constexpr (HasStage) {
                    if (slot >= total_pack) {
                        const std::size_t gu =
                            static_cast<std::size_t>(skip_gids[slot - total_pack]);
                        stage_single_game_into_raw_k(
                            bf,
                            rk_base,
                            *RL,
                            tick_base_g + gu,
                            gu,
                            skip_belief_targets
                        );
                        continue;
                    }
                }
                int k = 0;
                while (k < 3 && slot >= off[k + 1]) {
                    ++k;
                }
                const int j = slot - off[k];
                const std::size_t ju = static_cast<std::size_t>(j);
                if (j < n[k]) {
                    const std::size_t gu = static_cast<std::size_t>(fb.gids[k].ptr[j]);
                    [[maybe_unused]] const std::size_t dst_g = HasStage ? (tick_base_g + gu) : 0U;
                    if (L.packed_tok_pub) {
                        const u16* src_meta =
                            bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems);
                        const u32* src_tile =
                            bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words);
                        std::memcpy(
                            flat + L.tok_meta_u16[k].start +
                                ju * static_cast<std::size_t>(kTokMetaU32Words),
                            src_meta,
                            static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                        );
                        std::memcpy(
                            flat + L.tok_tile_u32[k].start +
                                ju * static_cast<std::size_t>(kTokTileU32Words),
                            src_tile,
                            static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                        );
                        if constexpr (HasStage) {
                            std::memcpy(
                                rk_base + RL->tok_meta_u16.start +
                                    dst_g * static_cast<std::size_t>(kTokMetaU32Words),
                                src_meta,
                                static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                            );
                            std::memcpy(
                                rk_base + RL->tok_tile_u32.start +
                                    dst_g * static_cast<std::size_t>(kTokTileU32Words),
                                src_tile,
                                static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                            );
                        }
                    } else {
                        const u16* src_tok = bf.tok_pub_pad128.ptr + gu * 39U * 128U;
                        std::memcpy(
                            flat + L.tok_u16[k].start + ju * 39U * 64U,
                            src_tok,
                            39U * 128U * sizeof(u16)
                        );
                        if constexpr (HasStage) {
                            std::memcpy(
                                rk_base + RL->tok_pub_pad128_u16.start + dst_g * 39U * 64U,
                                src_tok,
                                39U * 128U * sizeof(u16)
                            );
                        }
                    }
                    if constexpr (HasStage) {
                        std::memcpy(
                            rk_base + RL->priv_extra_u16.start +
                                dst_g * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
                            bf.priv_extra.ptr +
                                gu *
                                    static_cast<std::size_t>(
                                        kTpuTokenCountV72 * kTpuPrivExtraColsV72
                                    ),
                            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                                sizeof(u16)
                        );
                    }
                    if (has_ext) {
                        const u16* src_ext =
                            bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73);
                        std::memcpy(
                            flat + L.tok_ext_u16[k].start +
                                ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                            src_ext,
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                        );
                        if constexpr (HasStage) {
                            std::memcpy(
                                rk_base + RL->tok_ext_u16.start +
                                    dst_g * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                                src_ext,
                                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                            );
                        }
                    }
                    if (has_cf) {
                        const u16* src_cf =
                            bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73);
                        std::memcpy(
                            flat + L.cand_feat_u16[k].start +
                                ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                            src_cf,
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                        );
                        if constexpr (HasStage) {
                            std::memcpy(
                                rk_base + RL->cand_feat_u16.start +
                                    dst_g * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                                src_cf,
                                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                            );
                        }
                    }
                    const u32* src_ev = bf.events_u32.ptr + gu * evu;
                    std::memcpy(flat + L.ev_u32[k].start + ju * evu, src_ev, evu * sizeof(u32));
                    if constexpr (HasStage) {
                        std::memcpy(
                            rk_base + RL->events_u32.start + dst_g * evu,
                            src_ev,
                            evu * sizeof(u32)
                        );
                    }
                    const i8* src_dbk = bf.desc_bk.ptr + gu * 32U * 16U;
                    std::memcpy(flat + L.desc_bk_i8[k].start + ju * 32U * 4U, src_dbk, 32U * 16U);
                    if constexpr (HasStage) {
                        std::memcpy(
                            rk_base + RL->desc_bk.start + dst_g * 32U * 4U,
                            src_dbk,
                            32U * 16U
                        );
                    }
                    const u32 el_val = static_cast<u32>(bf.event_lens.ptr[gu]);
                    const u32 lc_val = static_cast<u32>(bf.legal_counts.ptr[gu]);
                    el_ptr[k][ju] = el_val;
                    lc_ptr[k][ju] = lc_val;
                    if constexpr (HasStage) {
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
                            rk_base[RL->actor_seat.start + dst_g] =
                                static_cast<u32>(bf.actor_seat.ptr[gu]);
                        } else {
                            rk_base[RL->lean_actor_seat_start() + dst_g] =
                                static_cast<u32>(bf.actor_seat.ptr[gu]);
                        }
                    }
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
        });
    }

    for (int k = 0; k < 4; ++k) {
        for (int j = n[k]; j < L.b[k]; ++j) {
            const std::size_t ju = static_cast<std::size_t>(j);
            el_ptr[k][ju] = 0U;
            lc_ptr[k][ju] = 1U;
        }
        fb.dirty[k] = n[k];
    }
}

}  // namespace hydra3::tpu_host
