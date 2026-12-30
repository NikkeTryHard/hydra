#pragma once
#ifdef HYDRA3_HAS_BC_RUST

#include "common.hpp"

namespace hydra3::tpu_host {

struct BcTpuPrefetcherConfig {
    std::string tables_dir;
    std::vector<std::string> train_dirs;
    std::vector<std::string> val_dirs;
    std::string manifest_cache;
    int batch_size = 8192;
    int wire_version = mahcu::kWireVersionV72;
    int max_events = mahcu::kMaxEventsV72;
    int max_cands = 32;
    std::size_t reservoir_decisions = 2097152U;
    std::size_t chunk_decisions = 65536U;
    int rust_workers = 14;
    int encode_workers = 16;
    std::uint64_t seed = 742026ULL;
    bool tenhou_00a9_only = true;
    bool privq_factorization_a = true;
    bool critic_subsample_kyoku = true;
    bool is_val = false;
    int epochs = 1;
    bool drop_forced = false;
    int privq_batch_size = 0;
    // 0=Off, 1=MpOnly (2x), 2=RyuuiisouGuardedS3 (6x).
    int augment_mode = 0;
};

struct BcTpuManifestSummary {
    std::size_t train_games = 0U;
    std::size_t val_games = 0U;
};

struct BcTpuSlotBuffers {
    AlignedSlab<std::uint16_t> tok_pub_u16;
    AlignedSlab<std::uint16_t> priv_extra_u16;
    AlignedSlab<std::uint16_t> tok_ext_u16;
    AlignedSlab<std::uint16_t> cand_feat_u16;
    AlignedSlab<std::uint32_t> events_u32;
    AlignedSlab<std::int32_t> event_lens_i32;
    AlignedSlab<std::int8_t> cand_desc_i8;
    AlignedSlab<std::uint8_t> cand_mask_u8;
    AlignedSlab<std::int32_t> chosen_idx_i32;
    AlignedSlab<float> actor_weight_f32;
    AlignedSlab<std::uint8_t> forced_u8;
    AlignedSlab<std::uint8_t> final_rank4_u8;
    AlignedSlab<float> kyoku_dpts_f32;
    AlignedSlab<float> critic_mask_f32;
    AlignedSlab<std::uint8_t> b1_target_u8;
    AlignedSlab<std::uint8_t> b2_wait_u8;
    AlignedSlab<std::uint8_t> b2_danger_u8;

    int valid_count = 0;
    std::uint64_t mismatches = 0ULL;
    std::uint64_t dropped_forced = 0ULL;
    double rust_ms = 0.0;
    double encode_ms = 0.0;

    void allocate(
        int batch_size,
        int wire_version,
        int max_events,
        int max_cands,
        bool alloc_priv_extra = true
    ) {
        const auto b = static_cast<std::size_t>(batch_size);
        const auto ev = static_cast<std::size_t>(max_events);
        const auto kc = static_cast<std::size_t>(max_cands);

        tok_pub_u16.allocate(b * static_cast<std::size_t>(kTpuTokenFloatsV72));
        if (alloc_priv_extra) {
            priv_extra_u16.allocate(
                b * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72)
            );
        } else {
            priv_extra_u16.reset();
        }
        if (wire_has_tok_ext(wire_version)) {
            tok_ext_u16.allocate(b * static_cast<std::size_t>(kTpuTokExtFloatsV73));
        } else {
            tok_ext_u16.reset();
        }
        if (wire_has_cand_feat(wire_version)) {
            cand_feat_u16.allocate(b * kc * static_cast<std::size_t>(kTpuCandFeatColsV73));
        } else {
            cand_feat_u16.reset();
        }
        events_u32.allocate(b * ev);
        event_lens_i32.allocate(b);
        cand_desc_i8.allocate(b * kc * 16U);
        cand_mask_u8.allocate(b * kc);
        chosen_idx_i32.allocate(b);
        actor_weight_f32.allocate(b);
        forced_u8.allocate(b);
        final_rank4_u8.allocate(b * 4U);
        kyoku_dpts_f32.allocate(b);
        critic_mask_f32.allocate(b);
        b1_target_u8.allocate(b * 4U * 37U);
        b2_wait_u8.allocate(b * 3U * 34U);
        b2_danger_u8.allocate(b * 3U * 34U);

        valid_count = 0;
        mismatches = 0ULL;
        dropped_forced = 0ULL;
        rust_ms = 0.0;
        encode_ms = 0.0;
    }
};

struct BcTpuPrivqSlotBuffers {
    AlignedSlab<std::uint16_t> tok_pub_u16;
    AlignedSlab<std::uint16_t> priv_extra_u16;
    AlignedSlab<std::uint16_t> tok_ext_u16;
    AlignedSlab<std::uint16_t> cand_feat_u16;
    AlignedSlab<std::uint32_t> events_u32;
    AlignedSlab<std::int32_t> event_lens_i32;
    AlignedSlab<std::int8_t> cand_desc_i8;
    AlignedSlab<std::uint8_t> cand_mask_u8;
    AlignedSlab<std::int32_t> chosen_idx_i32;
    AlignedSlab<std::uint8_t> final_rank4_u8;
    AlignedSlab<float> kyoku_dpts_f32;
    AlignedSlab<float> critic_mask_f32;

    int valid_count = 0;
    std::uint64_t mismatches = 0ULL;
    double encode_ms = 0.0;

    void allocate(int batch_size, int wire_version, int max_events, int max_cands) {
        const auto b = static_cast<std::size_t>(batch_size);
        const auto ev = static_cast<std::size_t>(max_events);
        const auto kc = static_cast<std::size_t>(max_cands);

        tok_pub_u16.allocate(b * static_cast<std::size_t>(kTpuTokenFloatsV72));
        priv_extra_u16.allocate(
            b * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72)
        );
        if (wire_has_tok_ext(wire_version)) {
            tok_ext_u16.allocate(b * static_cast<std::size_t>(kTpuTokExtFloatsV73));
        } else {
            tok_ext_u16.reset();
        }
        if (wire_has_cand_feat(wire_version)) {
            cand_feat_u16.allocate(b * kc * static_cast<std::size_t>(kTpuCandFeatColsV73));
        } else {
            cand_feat_u16.reset();
        }
        events_u32.allocate(b * ev);
        event_lens_i32.allocate(b);
        cand_desc_i8.allocate(b * kc * 16U);
        cand_mask_u8.allocate(b * kc);
        chosen_idx_i32.allocate(b);
        final_rank4_u8.allocate(b * 4U);
        kyoku_dpts_f32.allocate(b);
        critic_mask_f32.allocate(b);

        valid_count = 0;
        mismatches = 0ULL;
        encode_ms = 0.0;
    }
};

}  // namespace hydra3::tpu_host
#endif  // HYDRA3_HAS_BC_RUST
