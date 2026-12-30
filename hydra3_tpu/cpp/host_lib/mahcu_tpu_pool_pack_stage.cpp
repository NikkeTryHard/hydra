#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

bool MahCuTpuPool::pack_partitioned_step(
    int cohort,
    const u8* use_minor,
    int b_maj,
    int b_min,
    bool include_tok96
) {
    (void)include_tok96;
    check_cohort(cohort);
    if (packed_tok_pub_) {
        throw std::logic_error(
            "pack_partitioned_step: unsupported with packed_tok_pub=true; use flat pack methods"
        );
    }
    if (use_minor == nullptr) {
        throw std::invalid_argument("pack_partitioned_step: use_minor must not be null");
    }
    auto& bf = bufs_[cohort];
    auto& pt = bf.part;
    pt.ensure(batch_, b_maj, b_min, wire_version_);

    int n_maj = 0;
    int n_min = 0;
    for (int g = 0; g < batch_; ++g) {
        const u8 is_min = (use_minor[g] != 0U) ? 1U : 0U;
        pt.use_minor_u8.ptr[g] = is_min;
        if (is_min == 0U) {
            const int j = n_maj++;
            if (j < b_maj) {
                pt.maj_idx.ptr[j] = g;
                pt.inv_slot.ptr[g] = j;
            } else {
                pt.inv_slot.ptr[g] = 0;
            }
        } else {
            const int j = n_min++;
            if (j < b_min) {
                pt.min_idx.ptr[j] = g;
                pt.inv_slot.ptr[g] = j;
            } else {
                pt.inv_slot.ptr[g] = 0;
            }
        }
    }
    for (int j = n_maj; j < b_maj; ++j) {
        pt.maj_idx.ptr[j] = batch_;
    }
    for (int j = n_min; j < b_min; ++j) {
        pt.min_idx.ptr[j] = batch_;
    }
    pt.n_maj = n_maj;
    pt.n_min = n_min;
    pt.fits = (n_maj <= b_maj) && (n_min <= b_min);

    const std::size_t evu = static_cast<std::size_t>(max_events_);
    const bool has_ext = wire_has_tok_ext(wire_version_);
    const bool has_cf = wire_has_cand_feat(wire_version_);
    const int total_slots = b_maj + b_min;
    pool_.parallel_for_dynamic(total_slots, 16, [&](int lo, int hi) {
        for (int slot = lo; slot < hi; ++slot) {
            if (slot < b_maj) {
                const int j = slot;
                const std::size_t ju = static_cast<std::size_t>(j);
                if (j < n_maj) {
                    const std::size_t gu = static_cast<std::size_t>(pt.maj_idx.ptr[j]);
                    std::memcpy(
                        pt.maj_tok_pad128_u16.ptr + ju * 39U * 128U,
                        bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                        39U * 128U * sizeof(u16)
                    );
                    if (has_ext) {
                        std::memcpy(
                            pt.maj_tok_ext_u16.ptr +
                                ju * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                        );
                    }
                    if (has_cf) {
                        std::memcpy(
                            pt.maj_cand_feat_u16.ptr +
                                ju * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                            bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                        );
                    }
                    std::memcpy(
                        pt.maj_events_u32.ptr + ju * evu,
                        bf.events_u32.ptr + gu * evu,
                        evu * sizeof(u32)
                    );
                    pt.maj_event_lens.ptr[j] = bf.event_lens.ptr[gu];
                    std::memcpy(
                        pt.maj_desc_bk.ptr + ju * 32U * 16U,
                        bf.desc_bk.ptr + gu * 32U * 16U,
                        32U * 16U
                    );
                    pt.maj_legal_counts.ptr[j] = bf.legal_counts.ptr[gu];
                    pt.maj_cand_offsets.ptr[j] = bf.cand_offsets.ptr[gu];
                } else {
                    std::memset(
                        pt.maj_tok_pad128_u16.ptr + ju * 39U * 128U,
                        0,
                        39U * 128U * sizeof(u16)
                    );
                    if (has_ext) {
                        std::memset(
                            pt.maj_tok_ext_u16.ptr +
                                ju * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            0,
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                        );
                    }
                    if (has_cf) {
                        std::memset(
                            pt.maj_cand_feat_u16.ptr +
                                ju * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                            0,
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                        );
                    }
                    std::memset(pt.maj_events_u32.ptr + ju * evu, 0, evu * sizeof(u32));
                    pt.maj_event_lens.ptr[j] = 0;
                    std::memset(pt.maj_desc_bk.ptr + ju * 32U * 16U, 0, 32U * 16U);
                    pt.maj_legal_counts.ptr[j] = 0;
                    pt.maj_cand_offsets.ptr[j] = 0;
                }
            } else {
                const int j = slot - b_maj;
                const std::size_t ju = static_cast<std::size_t>(j);
                if (j < n_min) {
                    const std::size_t gu = static_cast<std::size_t>(pt.min_idx.ptr[j]);
                    std::memcpy(
                        pt.min_tok_pad128_u16.ptr + ju * 39U * 128U,
                        bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                        39U * 128U * sizeof(u16)
                    );
                    if (has_ext) {
                        std::memcpy(
                            pt.min_tok_ext_u16.ptr +
                                ju * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                        );
                    }
                    if (has_cf) {
                        std::memcpy(
                            pt.min_cand_feat_u16.ptr +
                                ju * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                            bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                        );
                    }
                    std::memcpy(
                        pt.min_events_u32.ptr + ju * evu,
                        bf.events_u32.ptr + gu * evu,
                        evu * sizeof(u32)
                    );
                    pt.min_event_lens.ptr[j] = bf.event_lens.ptr[gu];
                    std::memcpy(
                        pt.min_desc_bk.ptr + ju * 32U * 16U,
                        bf.desc_bk.ptr + gu * 32U * 16U,
                        32U * 16U
                    );
                    pt.min_legal_counts.ptr[j] = bf.legal_counts.ptr[gu];
                    pt.min_cand_offsets.ptr[j] = bf.cand_offsets.ptr[gu];
                } else {
                    std::memset(
                        pt.min_tok_pad128_u16.ptr + ju * 39U * 128U,
                        0,
                        39U * 128U * sizeof(u16)
                    );
                    if (has_ext) {
                        std::memset(
                            pt.min_tok_ext_u16.ptr +
                                ju * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            0,
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                        );
                    }
                    if (has_cf) {
                        std::memset(
                            pt.min_cand_feat_u16.ptr +
                                ju * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                            0,
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                        );
                    }
                    std::memset(pt.min_events_u32.ptr + ju * evu, 0, evu * sizeof(u32));
                    pt.min_event_lens.ptr[j] = 0;
                    std::memset(pt.min_desc_bk.ptr + ju * 32U * 16U, 0, 32U * 16U);
                    pt.min_legal_counts.ptr[j] = 0;
                    pt.min_cand_offsets.ptr[j] = 0;
                }
            }
        }
    });
    return pt.fits;
}

// Wave-8.5C Method 1: Flat 1D uint32 zero-transpose H2D rollout partitioner.
// Packs cohort `c` directly into reusable per-(b_maj, b_min) 128-u32-aligned 1D uint32 buffer
// matching `flat_part_slices(b_maj, b_min)` with zero maj_tok_u16 copy and el=0, lc=1 on pad lanes.
FlatPartBuffer& MahCuTpuPool::pack_rollout_step_flat_u32(
    int cohort,
    const u8* use_minor,
    int b_maj,
    int b_min
) {
    check_cohort(cohort);
    auto& bf = bufs_[cohort];
    auto& fb = bf.get_flat_part_buf(b_maj, b_min);

    int n_maj = 0;
    int n_min = 0;
    for (int g = 0; g < batch_; ++g) {
        if (use_minor[g] == 0U) {
            const int j = n_maj++;
            if (j < b_maj) {
                fb.maj_gids.ptr[j] = g;
            }
        } else {
            const int j = n_min++;
            if (j < b_min) {
                fb.min_gids.ptr[j] = g;
            }
        }
    }
    const bool overflow = (n_maj > b_maj) || (n_min > b_min);
    fb.last_n_maj = n_maj;
    fb.last_n_min = n_min;
    fb.last_n_alive = batch_;
    fb.last_overflow = overflow;
    if (overflow) {
        return fb;
    }
    pack_flat_part_payload(bf, fb, n_maj, n_min);
    return fb;
}

// 4-bucket flat 1D uint32 zero-transpose H2D rollout packer for [Bc, 4] mixed-opponent tables.
// bucket_id_u8[g] in {0=hero, 1=o0, 2=o1, 3=o2, 255=skip/straggler}; padded gids are -1.
FlatPart4Buffer& MahCuTpuPool::pack_rollout_step_flat_3opp_u32(
    int cohort,
    const u8* bucket_id_u8,
    int b_h,
    int b_o0,
    int b_o1,
    int b_o2
) {
    check_cohort(cohort);
    auto& bf = bufs_[cohort];
    auto& fb = bf.get_flat_part4_buf(b_h, b_o0, b_o1, b_o2);

    int n[4] = {0, 0, 0, 0};
    int n_alive = 0;
    for (int g = 0; g < batch_; ++g) {
        const u8 bid = bucket_id_u8[g];
        if (bid == 255U) {
            continue;
        }
        if (bid >= 4U) {
            throw std::invalid_argument(
                "pack_rollout_step_flat_3opp_u32: bucket_id_u8 must be in {0, 1, 2, 3, 255}"
            );
        }
        ++n_alive;
        const int k = static_cast<int>(bid);
        const int j = n[k]++;
        if (j < fb.layout.b[k]) {
            fb.gids[k].ptr[j] = g;
        }
    }
    const bool overflow = (n[0] > b_h) || (n[1] > b_o0) || (n[2] > b_o1) || (n[3] > b_o2);
    for (int k = 0; k < 4; ++k) {
        fb.last_counts[k] = n[k];
        fb.counts.ptr[k] = static_cast<i32>(n[k]);
        const int fill_from = std::min(n[k], fb.layout.b[k]);
        for (int j = fill_from; j < fb.layout.b[k]; ++j) {
            fb.gids[k].ptr[j] = -1;
        }
    }
    fb.last_n_alive = n_alive;
    fb.last_overflow = overflow;
    if (overflow) {
        return fb;
    }
    pack_flat_part4_payload(bf, fb, n);
    return fb;
}

// Wave-52 Seam 1: Single-barrier fused 2-bucket flat packer + L1d-hot raw-K tick stager.
// Packs fb.flat_u32 and simultaneously stages all batch_ games into raw_k_bufs_[stage.buf_slot]
// in ONE WorkPool pass (eliminating Python _stage_worker + 8-12 np.copyto calls per tick).
// Even on pack overflow, stages raw_k cleanly so staging stays 100% consistent.
FlatPartBuffer& MahCuTpuPool::pack_and_stage_flat_u32(
    int cohort,
    const u8* use_minor,
    int b_maj,
    int b_min,
    const RawKStageSpec& stage,
    i32* comb_out
) {
    check_cohort(cohort);
    if (use_minor == nullptr) {
        throw std::invalid_argument("pack_and_stage_flat_u32: use_minor must not be null");
    }
    auto& bf = bufs_[cohort];
    auto& fb = bf.get_flat_part_buf(b_maj, b_min);
    RawKFlatBuffer* rk = (stage.buf_slot >= 0) ? prepare_raw_k_slot(stage) : nullptr;
    const std::size_t tick_base_g = (rk != nullptr)
        ? static_cast<std::size_t>(stage.tick_in_k) * static_cast<std::size_t>(batch_)
        : 0U;

    int n_maj = 0;
    int n_min = 0;
    for (int g = 0; g < batch_; ++g) {
        if (use_minor[g] == 0U) {
            const int j = n_maj++;
            if (j < b_maj) {
                fb.maj_gids.ptr[j] = g;
            }
        } else {
            const int j = n_min++;
            if (j < b_min) {
                fb.min_gids.ptr[j] = g;
            }
        }
    }
    const bool overflow = (n_maj > b_maj) || (n_min > b_min);
    fb.last_n_maj = n_maj;
    fb.last_n_min = n_min;
    fb.last_n_alive = batch_;
    fb.last_overflow = overflow;
    if (overflow) {
        if (rk != nullptr) {
            stage_raw_tick_into(bf, *rk, tick_base_g, stage.skip_belief_targets);
        }
        return fb;
    }
    if (comb_out != nullptr) {
        for (int j = 0; j < n_maj; ++j) {
            comb_out[fb.maj_gids.ptr[j]] = static_cast<i32>(j);
        }
        for (int j = 0; j < n_min; ++j) {
            comb_out[fb.min_gids.ptr[j]] = static_cast<i32>(b_maj + j);
        }
    }
    if (rk != nullptr) {
        pack_flat_part_payload_impl<true>(
            bf,
            fb,
            n_maj,
            n_min,
            rk,
            tick_base_g,
            stage.skip_belief_targets
        );
    } else {
        pack_flat_part_payload_impl<false>(bf, fb, n_maj, n_min, nullptr, 0U, false);
    }
    return fb;
}

FlatPartSplitView MahCuTpuPool::pack_and_stage_flat_split(
    int cohort,
    const u8* use_minor,
    int b_maj,
    int b_min,
    const RawKStageSpec& stage,
    i32* comb_out
) {
    FlatPartBuffer& fb = pack_and_stage_flat_u32(cohort, use_minor, b_maj, b_min, stage, comb_out);
    return make_flat_part_split_view(&fb);
}

// Wave-52 Seam 1 (4-bucket 3-opp): Single-barrier fused 4-bucket flat packer + raw-K stager.
// Stages ALL batch_ games (including any bucket_id_u8[g]==255 stragglers) in the same pass.
FlatPart4Buffer& MahCuTpuPool::pack_and_stage_flat_3opp_u32(
    int cohort,
    const u8* bucket_id_u8,
    int b_h,
    int b_o0,
    int b_o1,
    int b_o2,
    const RawKStageSpec& stage,
    i32* comb_out
) {
    check_cohort(cohort);
    if (bucket_id_u8 == nullptr) {
        throw std::invalid_argument("pack_and_stage_flat_3opp_u32: bucket_id_u8 must not be null");
    }
    auto& bf = bufs_[cohort];
    auto& fb = bf.get_flat_part4_buf(b_h, b_o0, b_o1, b_o2);
    RawKFlatBuffer* rk = (stage.buf_slot >= 0) ? prepare_raw_k_slot(stage) : nullptr;
    const std::size_t tick_base_g = (rk != nullptr)
        ? static_cast<std::size_t>(stage.tick_in_k) * static_cast<std::size_t>(batch_)
        : 0U;

    int n[4] = {0, 0, 0, 0};
    int n_alive = 0;
    int n_skip = 0;
    i32* skip_gids = bf.work_gids.ptr;
    for (int g = 0; g < batch_; ++g) {
        const u8 bid = bucket_id_u8[g];
        if (bid == 255U) {
            skip_gids[n_skip++] = static_cast<i32>(g);
            continue;
        }
        if (bid >= 4U) {
            throw std::invalid_argument(
                "pack_and_stage_flat_3opp_u32: bucket_id_u8 must be in {0, 1, 2, 3, 255}"
            );
        }
        ++n_alive;
        const int k = static_cast<int>(bid);
        const int j = n[k]++;
        if (j < fb.layout.b[k]) {
            fb.gids[k].ptr[j] = g;
        }
    }
    const bool overflow = (n[0] > b_h) || (n[1] > b_o0) || (n[2] > b_o1) || (n[3] > b_o2);
    for (int k = 0; k < 4; ++k) {
        fb.last_counts[k] = n[k];
        fb.counts.ptr[k] = static_cast<i32>(n[k]);
        const int fill_from = std::min(n[k], fb.layout.b[k]);
        for (int j = fill_from; j < fb.layout.b[k]; ++j) {
            fb.gids[k].ptr[j] = -1;
        }
    }
    fb.last_n_alive = n_alive;
    fb.last_overflow = overflow;
    if (overflow) {
        if (rk != nullptr) {
            stage_raw_tick_into(bf, *rk, tick_base_g, stage.skip_belief_targets);
        }
        return fb;
    }
    if (comb_out != nullptr) {
        std::fill_n(comb_out, static_cast<std::size_t>(batch_), static_cast<i32>(0));
        const int base_off[4] = {0, b_h, b_h + b_o0, b_h + b_o0 + b_o1};
        for (int k = 0; k < 4; ++k) {
            for (int j = 0; j < n[k]; ++j) {
                comb_out[fb.gids[k].ptr[j]] = static_cast<i32>(base_off[k] + j);
            }
        }
    }
    if (rk != nullptr) {
        pack_flat_part4_payload_impl<
            true>(bf, fb, n, skip_gids, n_skip, rk, tick_base_g, stage.skip_belief_targets);
    } else {
        pack_flat_part4_payload_impl<false>(bf, fb, n, nullptr, 0, nullptr, 0U, false);
    }
    return fb;
}

FlatPart4SplitView MahCuTpuPool::pack_and_stage_flat_3opp_split(
    int cohort,
    const u8* bucket_id_u8,
    int b_h,
    int b_o0,
    int b_o1,
    int b_o2,
    const RawKStageSpec& stage,
    i32* comb_out
) {
    FlatPart4Buffer& fb =
        pack_and_stage_flat_3opp_u32(cohort, bucket_id_u8, b_h, b_o0, b_o1, b_o2, stage, comb_out);
    return make_flat_part4_split_view(&fb);
}

}  // namespace hydra3::tpu_host
