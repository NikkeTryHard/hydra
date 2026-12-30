#pragma once
#ifdef HYDRA3_HAS_BC_RUST

#include "prefetcher_encode.hpp"

namespace hydra3::tpu_host {

inline void BcTpuPrefetcher::pad_tail_rows(BcTpuSlotBuffers& sl, int valid_count) const noexcept {
    if (valid_count >= batch_size_) {
        return;
    }
    const auto v = static_cast<std::size_t>(valid_count);
    const auto tail = static_cast<std::size_t>(batch_size_ - valid_count);
    const auto evu = static_cast<std::size_t>(max_events_);
    const auto kcu = static_cast<std::size_t>(max_cands_);

    std::memset(
        sl.tok_pub_u16.ptr + v * static_cast<std::size_t>(kTpuTokenFloatsV72),
        0,
        tail * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(std::uint16_t)
    );
    if (sl.priv_extra_u16.ptr != nullptr) {
        std::memset(
            sl.priv_extra_u16.ptr +
                v * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            0,
            tail * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                sizeof(std::uint16_t)
        );
    }
    if (wire_has_tok_ext(wire_version_)) {
        std::memset(
            sl.tok_ext_u16.ptr + v * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            0,
            tail * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(std::uint16_t)
        );
    }
    if (wire_has_cand_feat(wire_version_)) {
        std::memset(
            sl.cand_feat_u16.ptr + v * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73),
            0,
            tail * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(std::uint16_t)
        );
    }
    std::memset(sl.events_u32.ptr + v * evu, 0, tail * evu * sizeof(std::uint32_t));
    std::memset(sl.event_lens_i32.ptr + v, 0, tail * sizeof(std::int32_t));
    std::memset(sl.cand_desc_i8.ptr + v * kcu * 16U, 0, tail * kcu * 16U);
    std::memset(sl.cand_mask_u8.ptr + v * kcu, 0, tail * kcu);
    std::memset(sl.chosen_idx_i32.ptr + v, 0, tail * sizeof(std::int32_t));
    std::memset(sl.actor_weight_f32.ptr + v, 0, tail * sizeof(float));
    std::memset(sl.forced_u8.ptr + v, 1, tail);
    std::memset(sl.kyoku_dpts_f32.ptr + v, 0, tail * sizeof(float));
    std::memset(sl.critic_mask_f32.ptr + v, 0, tail * sizeof(float));
    std::memset(sl.b1_target_u8.ptr + v * 4U * 37U, 0, tail * 4U * 37U);
    std::memset(sl.b2_wait_u8.ptr + v * 3U * 34U, 0, tail * 3U * 34U);
    std::memset(sl.b2_danger_u8.ptr + v * 3U * 34U, 0, tail * 3U * 34U);

    for (int i = valid_count; i < batch_size_; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        sl.cand_mask_u8.ptr[iu * kcu] = 1U;
        std::uint8_t* rk = sl.final_rank4_u8.ptr + iu * 4U;
        rk[0] = 0U;
        rk[1] = 1U;
        rk[2] = 2U;
        rk[3] = 3U;
    }
}

inline void BcTpuPrefetcher::pad_privq_tail_rows(
    BcTpuPrivqSlotBuffers& sl,
    int valid_count
) const noexcept {
    if (valid_count >= privq_batch_size_) {
        return;
    }
    const auto v = static_cast<std::size_t>(valid_count);
    const auto tail = static_cast<std::size_t>(privq_batch_size_ - valid_count);
    const auto evu = static_cast<std::size_t>(max_events_);
    const auto kcu = static_cast<std::size_t>(max_cands_);

    std::memset(
        sl.tok_pub_u16.ptr + v * static_cast<std::size_t>(kTpuTokenFloatsV72),
        0,
        tail * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(std::uint16_t)
    );
    std::memset(
        sl.priv_extra_u16.ptr +
            v * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
        0,
        tail * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
            sizeof(std::uint16_t)
    );
    if (wire_has_tok_ext(wire_version_)) {
        std::memset(
            sl.tok_ext_u16.ptr + v * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            0,
            tail * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(std::uint16_t)
        );
    }
    if (wire_has_cand_feat(wire_version_)) {
        std::memset(
            sl.cand_feat_u16.ptr + v * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73),
            0,
            tail * kcu * static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(std::uint16_t)
        );
    }
    std::memset(sl.events_u32.ptr + v * evu, 0, tail * evu * sizeof(std::uint32_t));
    std::memset(sl.event_lens_i32.ptr + v, 0, tail * sizeof(std::int32_t));
    std::memset(sl.cand_desc_i8.ptr + v * kcu * 16U, 0, tail * kcu * 16U);
    std::memset(sl.cand_mask_u8.ptr + v * kcu, 0, tail * kcu);
    std::memset(sl.chosen_idx_i32.ptr + v, 0, tail * sizeof(std::int32_t));
    std::memset(sl.final_rank4_u8.ptr + v * 4U, 255, tail * 4U);
    std::memset(sl.kyoku_dpts_f32.ptr + v, 0, tail * sizeof(float));
    std::memset(sl.critic_mask_f32.ptr + v, 0, tail * sizeof(float));
}

}  // namespace hydra3::tpu_host
#endif  // HYDRA3_HAS_BC_RUST
