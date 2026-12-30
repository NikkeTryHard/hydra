#pragma once
#ifdef HYDRA3_HAS_BC_RUST

#include "prefetcher_stream.hpp"

namespace hydra3::tpu_host {

inline int BcTpuPrefetcher::encode_events_row(
    const mahcu::State& st,
    std::uint32_t* ev_dst,
    std::int32_t& ev_len_out
) const noexcept {
    int raw_ev_len = 0;
    if (wire_version_ == mahcu::kWireVersionV73) {
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV73];
        raw_ev_len = mahcu::encode_public_events_v73(st, ev_tmp);
        const int start = (raw_ev_len > max_events_) ? (raw_ev_len - max_events_) : 0;
        const int keep = raw_ev_len - start;
        for (int i = 0; i < keep; ++i) {
            std::uint32_t bits = 0U;
            std::memcpy(&bits, &ev_tmp[start + i], sizeof(std::uint32_t));
            ev_dst[i] = bits;
        }
        if (keep < max_events_) {
            std::memset(
                ev_dst + keep,
                0,
                static_cast<std::size_t>(max_events_ - keep) * sizeof(std::uint32_t)
            );
        }
        ev_len_out = static_cast<std::int32_t>(keep);
    } else {
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV72];
        raw_ev_len = mahcu::encode_public_events_v72(st, ev_tmp);
        const int start = (raw_ev_len > max_events_) ? (raw_ev_len - max_events_) : 0;
        const int keep = raw_ev_len - start;
        for (int i = 0; i < keep; ++i) {
            std::uint32_t bits = 0U;
            std::memcpy(&bits, &ev_tmp[start + i], sizeof(std::uint32_t));
            ev_dst[i] = bits;
        }
        if (keep < max_events_) {
            std::memset(
                ev_dst + keep,
                0,
                static_cast<std::size_t>(max_events_ - keep) * sizeof(std::uint32_t)
            );
        }
        ev_len_out = static_cast<std::int32_t>(keep);
    }
    return raw_ev_len;
}

inline int BcTpuPrefetcher::encode_cands_and_v73_row(
    const mahcu::State& st,
    const mahcu::ShantenOutV71& sh,
    int raw_ev_len,
    const V72SharedForV73* v73_shared_ptr,
    mahcu::i8* d_tmp,
    std::int8_t* desc_dst,
    std::uint8_t* mask_dst,
    mahcu::u16* ext_dst,
    mahcu::u16* cf_dst,
    bool& cand_overflow_out
) const noexcept {
    const int lc = mahcu::encode_action_descriptors_v71(st, sh.riichi_tenpai_mask, nullptr, d_tmp);
    cand_overflow_out = (lc > max_cands_);
    const int lc_copy = std::min(std::max(lc, 0), max_cands_);
    const auto kcu = static_cast<std::size_t>(max_cands_);
    if (lc_copy > 0) {
        std::memcpy(desc_dst, d_tmp, static_cast<std::size_t>(lc_copy) * 16U);
    }
    if (lc_copy < max_cands_) {
        std::memset(
            desc_dst + static_cast<std::size_t>(lc_copy) * 16U,
            0,
            static_cast<std::size_t>(max_cands_ - lc_copy) * 16U
        );
    }

    if (lc_copy > 0) {
        std::memset(mask_dst, 1, static_cast<std::size_t>(lc_copy));
        if (lc_copy < max_cands_) {
            std::memset(mask_dst + lc_copy, 0, static_cast<std::size_t>(max_cands_ - lc_copy));
        }
    } else {
        std::memset(mask_dst, 0, kcu);
        mask_dst[0] = 1U;
    }

    if (wire_version_ == mahcu::kWireVersionV73) {
        if (max_cands_ == 32) {
            encode_v73_ext_and_cand_feat(
                tables_,
                st,
                rules_,
                meta_,
                sh,
                desc_dst,
                lc_copy,
                raw_ev_len,
                false,
                ext_dst,
                cf_dst,
                v73_shared_ptr
            );
        } else {
            mahcu::u16 cf_tmp[32 * kTpuCandFeatColsV73];
            const int lc_v73 = std::min(lc_copy, 32);
            encode_v73_ext_and_cand_feat(
                tables_,
                st,
                rules_,
                meta_,
                sh,
                desc_dst,
                lc_v73,
                raw_ev_len,
                false,
                ext_dst,
                cf_tmp,
                v73_shared_ptr
            );
            if (lc_v73 > 0) {
                std::memcpy(
                    cf_dst,
                    cf_tmp,
                    static_cast<std::size_t>(lc_v73) *
                        static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(mahcu::u16)
                );
            }
            if (lc_v73 < max_cands_) {
                std::memset(
                    cf_dst +
                        static_cast<std::size_t>(lc_v73) *
                            static_cast<std::size_t>(kTpuCandFeatColsV73),
                    0,
                    static_cast<std::size_t>(max_cands_ - lc_v73) *
                        static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(mahcu::u16)
                );
            }
        }
    }
    return lc_copy;
}

inline bool BcTpuPrefetcher::encode_chosen_and_rank4_row(
    const H3BcV72RawDecision& raw,
    const std::int8_t* desc_dst,
    int lc_copy,
    std::int32_t& chosen_idx_out,
    std::uint8_t* rk_dst
) noexcept {
    const int want_aid = static_cast<int>(raw.chosen_action_id);
    int found = -1;
    if (want_aid < mahcu::kActionDescriptorCountV71) {
        for (int k = 0; k < lc_copy; ++k) {
            if (static_cast<int>(static_cast<std::uint8_t>(desc_dst[k * 16])) == want_aid) {
                found = k;
                break;
            }
        }
    }
    const bool mismatched = (found < 0);
    chosen_idx_out = mismatched ? 0 : static_cast<std::int32_t>(found);

    const int hero = static_cast<int>(raw.pub.seat) & 3;
    for (int rel = 0; rel < 4; ++rel) {
        const int abs_s = (hero + rel) & 3;
        const std::uint8_t rk = raw.term_ranks4[abs_s];
        rk_dst[rel] = (rk < 4U) ? rk : static_cast<std::uint8_t>(rel);
    }
    return mismatched;
}

inline std::uint64_t BcTpuPrefetcher::encode_single_row(
    const H3BcV72RawDecision& raw,
    BcTpuSlotBuffers& sl,
    int row,
    mahcu::State& st,
    mahcu::i8* d_tmp,
    std::uint64_t& cand_overflow_out
) const noexcept {
    const auto ru = static_cast<std::size_t>(row);
    hydra3::v72::v72_bc_raw_to_mahcu_state(raw, st, &tables_, rules_);

    mahcu::ShantenOutV71 sh{};
    V72SharedForV73 v73_shared{};
    V72SharedForV73* v73_shared_ptr =
        (wire_version_ == mahcu::kWireVersionV73) ? &v73_shared : nullptr;
    mahcu::u16* ext_dst = wire_has_tok_ext(wire_version_)
        ? (sl.tok_ext_u16.ptr + ru * static_cast<std::size_t>(kTpuTokExtFloatsV73))
        : nullptr;
    mahcu::u16* v8_ext_dst = (wire_version_ == kTpuWireVersionV8) ? ext_dst : nullptr;

    mahcu::u16* pub_dst = sl.tok_pub_u16.ptr + ru * static_cast<std::size_t>(kTpuTokenFloatsV72);
    encode_actor_tokens_v72_fast(
        tables_,
        st,
        rules_,
        meta_,
        false,
        pub_dst,
        &sh,
        v73_shared_ptr,
        v8_ext_dst
    );

    // Always compute B1 [4, 37] and B2 wait/danger [3, 34] belief targets for
    // Actor slots. In compacted PrivQ mode (priv_extra_u16.ptr == nullptr), write
    // priv_extra into an L1-resident 1.2 KiB stack scratch buffer so Actor slots
    // keep 100% bit-exact B1/B2 targets while still eliminating the 10.2 MB/step
    // priv_extra_u16 slab and H2D transfer.
    mahcu::u16 priv_scratch[kTpuTokenCountV72 * kTpuPrivExtraColsV72];
    mahcu::u16* priv_dst = (sl.priv_extra_u16.ptr != nullptr)
        ? (sl.priv_extra_u16.ptr +
           ru * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72))
        : priv_scratch;
    mahcu::u64 b2_wait3[3] = {};
    mahcu::u64 b2_danger3[3] = {};
    encode_priv_extra_v72(
        tables_,
        st,
        priv_dst,
        sl.b1_target_u8.ptr + ru * 4U * 37U,
        b2_wait3,
        b2_danger3,
        &rules_,
        meta_.privq_factorization_a
    );

    std::uint8_t* bw_dst = sl.b2_wait_u8.ptr + ru * 3U * 34U;
    std::uint8_t* bd_dst = sl.b2_danger_u8.ptr + ru * 3U * 34U;
    for (int o = 0; o < 3; ++o) {
        const mahcu::u64 wm = b2_wait3[o];
        const mahcu::u64 dm = b2_danger3[o];
        std::uint8_t* wrow = bw_dst + static_cast<std::size_t>(o) * 34U;
        std::uint8_t* drow = bd_dst + static_cast<std::size_t>(o) * 34U;
        if (wm == 0ULL) {
            std::memset(wrow, 0, 34U);
        } else {
            for (int f = 0; f < 34; ++f) {
                wrow[f] = static_cast<std::uint8_t>((wm >> static_cast<unsigned>(f)) & 1ULL);
            }
        }
        if (dm == 0ULL) {
            std::memset(drow, 0, 34U);
        } else {
            for (int f = 0; f < 34; ++f) {
                drow[f] = static_cast<std::uint8_t>((dm >> static_cast<unsigned>(f)) & 1ULL);
            }
        }
    }

    const auto evu = static_cast<std::size_t>(max_events_);
    const int raw_ev_len =
        encode_events_row(st, sl.events_u32.ptr + ru * evu, sl.event_lens_i32.ptr[ru]);

    const auto kcu = static_cast<std::size_t>(max_cands_);
    std::int8_t* desc_dst = sl.cand_desc_i8.ptr + ru * kcu * 16U;
    std::uint8_t* mask_dst = sl.cand_mask_u8.ptr + ru * kcu;
    mahcu::u16* cf_dst = wire_has_cand_feat(wire_version_)
        ? (sl.cand_feat_u16.ptr + ru * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73))
        : nullptr;

    bool cand_overflow = false;
    const int lc_copy = encode_cands_and_v73_row(
        st,
        sh,
        raw_ev_len,
        v73_shared_ptr,
        d_tmp,
        desc_dst,
        mask_dst,
        ext_dst,
        cf_dst,
        cand_overflow
    );
    cand_overflow_out += cand_overflow ? 1ULL : 0ULL;

    const bool mismatched = encode_chosen_and_rank4_row(
        raw,
        desc_dst,
        lc_copy,
        sl.chosen_idx_i32.ptr[ru],
        sl.final_rank4_u8.ptr + ru * 4U
    );

    const bool is_forced = (raw.forced != 0U) || (lc_copy <= 1);
    sl.forced_u8.ptr[ru] = is_forced ? 1U : 0U;

    float aw = 0.0F;
    if (!mismatched && !is_forced) {
        if (cfg_.is_val) {
            aw = 1.0F;
        } else if (std::isfinite(raw.actor_weight) && raw.actor_weight > 0.0F) {
            aw = std::clamp(raw.actor_weight, 0.0F, 16.0F);
        }
    }
    sl.actor_weight_f32.ptr[ru] = aw;

    sl.kyoku_dpts_f32.ptr[ru] = static_cast<float>(raw.kyoku_delta_pts);
    const bool keep_critic = (!mismatched) && (lc_copy > 0) && (raw.critic_keep != 0U);
    sl.critic_mask_f32.ptr[ru] = keep_critic ? 1.0F : 0.0F;

    return mismatched ? 1ULL : 0ULL;
}

inline std::uint64_t BcTpuPrefetcher::encode_single_privq_row(
    const H3BcV72RawDecision& raw,
    BcTpuPrivqSlotBuffers& sl,
    int row,
    mahcu::State& st,
    mahcu::i8* d_tmp,
    std::uint64_t& cand_overflow_out
) const noexcept {
    const auto ru = static_cast<std::size_t>(row);
    hydra3::v72::v72_bc_raw_to_mahcu_state(raw, st, &tables_, rules_);

    mahcu::ShantenOutV71 sh{};
    V72SharedForV73 v73_shared{};
    V72SharedForV73* v73_shared_ptr =
        (wire_version_ == mahcu::kWireVersionV73) ? &v73_shared : nullptr;
    mahcu::u16* ext_dst = wire_has_tok_ext(wire_version_)
        ? (sl.tok_ext_u16.ptr + ru * static_cast<std::size_t>(kTpuTokExtFloatsV73))
        : nullptr;
    mahcu::u16* v8_ext_dst = (wire_version_ == kTpuWireVersionV8) ? ext_dst : nullptr;

    mahcu::u16* pub_dst = sl.tok_pub_u16.ptr + ru * static_cast<std::size_t>(kTpuTokenFloatsV72);
    encode_actor_tokens_v72_fast(
        tables_,
        st,
        rules_,
        meta_,
        false,
        pub_dst,
        &sh,
        v73_shared_ptr,
        v8_ext_dst
    );

    // PrivQ does not use B1 or B2 auxiliary targets: pass nullptr to skip them.
    encode_priv_extra_v72(
        tables_,
        st,
        sl.priv_extra_u16.ptr +
            ru * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
        nullptr,
        nullptr,
        nullptr,
        &rules_,
        meta_.privq_factorization_a
    );

    const auto evu = static_cast<std::size_t>(max_events_);
    const int raw_ev_len =
        encode_events_row(st, sl.events_u32.ptr + ru * evu, sl.event_lens_i32.ptr[ru]);

    const auto kcu = static_cast<std::size_t>(max_cands_);
    std::int8_t* desc_dst = sl.cand_desc_i8.ptr + ru * kcu * 16U;
    std::uint8_t* mask_dst = sl.cand_mask_u8.ptr + ru * kcu;
    mahcu::u16* cf_dst = wire_has_cand_feat(wire_version_)
        ? (sl.cand_feat_u16.ptr + ru * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73))
        : nullptr;

    bool cand_overflow = false;
    const int lc_copy = encode_cands_and_v73_row(
        st,
        sh,
        raw_ev_len,
        v73_shared_ptr,
        d_tmp,
        desc_dst,
        mask_dst,
        ext_dst,
        cf_dst,
        cand_overflow
    );
    cand_overflow_out += cand_overflow ? 1ULL : 0ULL;

    const bool mismatched = encode_chosen_and_rank4_row(
        raw,
        desc_dst,
        lc_copy,
        sl.chosen_idx_i32.ptr[ru],
        sl.final_rank4_u8.ptr + ru * 4U
    );

    sl.kyoku_dpts_f32.ptr[ru] = static_cast<float>(raw.kyoku_delta_pts);
    sl.critic_mask_f32.ptr[ru] = (!mismatched && lc_copy > 0) ? 1.0F : 0.0F;

    return mismatched ? 1ULL : 0ULL;
}

inline BcTpuPrefetcher::SliceEncodeStats BcTpuPrefetcher::encode_slice_parallel(
    const H3BcV72RawDecision* src,
    int count,
    BcTpuSlotBuffers& sl,
    int row_offset
) {
    if (count <= 0) {
        return {};
    }
    std::atomic<std::uint64_t> mismatches{0ULL};
    std::atomic<std::uint64_t> cand_overflows{0ULL};
    encode_pool_.parallel_for_dynamic(count, 64, [&](int lo, int hi) {
        std::uint64_t local_mm = 0ULL;
        std::uint64_t local_ovf = 0ULL;
        mahcu::State st{};
        mahcu::i8 d_tmp[mahcu::kActionDescriptorCountV71 * mahcu::kActionWidthV71];
        for (int idx = lo; idx < hi; ++idx) {
            local_mm += encode_single_row(src[idx], sl, row_offset + idx, st, d_tmp, local_ovf);
        }
        if (local_mm != 0ULL) {
            mismatches.fetch_add(local_mm, std::memory_order_relaxed);
        }
        if (local_ovf != 0ULL) {
            cand_overflows.fetch_add(local_ovf, std::memory_order_relaxed);
        }
    });
    return SliceEncodeStats{
        mismatches.load(std::memory_order_relaxed),
        cand_overflows.load(std::memory_order_relaxed),
    };
}

inline BcTpuPrefetcher::SliceEncodeStats BcTpuPrefetcher::encode_privq_slice_parallel(
    const H3BcV72RawDecision* src,
    int count,
    BcTpuPrivqSlotBuffers& sl
) {
    if (count <= 0) {
        return {};
    }
    std::atomic<std::uint64_t> mismatches{0ULL};
    std::atomic<std::uint64_t> cand_overflows{0ULL};
    encode_pool_.parallel_for_dynamic(count, 64, [&](int lo, int hi) {
        std::uint64_t local_mm = 0ULL;
        std::uint64_t local_ovf = 0ULL;
        mahcu::State st{};
        mahcu::i8 d_tmp[mahcu::kActionDescriptorCountV71 * mahcu::kActionWidthV71];
        for (int idx = lo; idx < hi; ++idx) {
            local_mm += encode_single_privq_row(src[idx], sl, idx, st, d_tmp, local_ovf);
        }
        if (local_mm != 0ULL) {
            mismatches.fetch_add(local_mm, std::memory_order_relaxed);
        }
        if (local_ovf != 0ULL) {
            cand_overflows.fetch_add(local_ovf, std::memory_order_relaxed);
        }
    });
    return SliceEncodeStats{
        mismatches.load(std::memory_order_relaxed),
        cand_overflows.load(std::memory_order_relaxed),
    };
}

}  // namespace hydra3::tpu_host
#endif  // HYDRA3_HAS_BC_RUST
