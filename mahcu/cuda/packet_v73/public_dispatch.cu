// Public v7.3 wire dispatch entry points.
#include "common_detail.cuh"
#include "launch_detail.hpp"

namespace mahcu::cuda_detail {
namespace {

template <bool kFromFast>
void launch_packet_v73_public_impl(
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
) {
    if (cfg.games <= 0) {
        return;
    }
    auto* const s = static_cast<cudaStream_t>(stream);
    const unsigned int light_blocks =
        (static_cast<unsigned int>(cfg.games) + static_cast<unsigned int>(kV73LightWarps) - 1U) /
        static_cast<unsigned int>(kV73LightWarps);
    const unsigned int heavy_blocks =
        (static_cast<unsigned int>(cfg.games) + static_cast<unsigned int>(kV73HeavyWarps) - 1U) /
        static_cast<unsigned int>(kV73HeavyWarps);

    if (views.out_tok_ext_bf16 != nullptr) {
        launch_v73_tok_ext_public_impl(
            kFromFast,
            batch,
            states,
            cfg,
            views,
            event_lens_opt,
            light_blocks,
            s
        );
        launch_v73_tok_ext_priv_impl(
            kFromFast,
            batch,
            states,
            cfg,
            views,
            shanten_opt,
            heavy_blocks,
            s
        );
    }
    if (views.out_cand_feat_bf16 != nullptr ||
        (views.out_tok_ext_bf16 != nullptr && views.desc_i8 != nullptr)) {
        const bool has_precomputed = shanten_opt != nullptr && views.out_tok_ext_bf16 != nullptr;
        launch_v73_cand_feat_impl(
            kFromFast,
            has_precomputed,
            batch,
            states,
            cfg,
            views,
            shanten_opt,
            heavy_blocks,
            s
        );
    }
    if (cfg.emit_reading_targets &&
        (views.out_reading_opp_f32 != nullptr || views.out_reading_tile_f32 != nullptr)) {
        const bool fact_a =
            cfg.meta.privq_factorization_a || get_packet_v72_priv_factorization_a_tls();
        launch_v73_reading_targets_impl(
            kFromFast,
            batch,
            states,
            cfg,
            views,
            fact_a,
            light_blocks,
            s
        );
    }
    if (cfg.enable_s3_equiv && views.tok_v72_pub_bf16 != nullptr) {
        launch_packet_v73_sanitize_s3(cfg.games, views.tok_v72_pub_bf16, stream);
    }
}

}  // namespace

void launch_packet_v73_public_fast_ex(
    const fast::DeviceBatch& batch,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
) {
    launch_packet_v73_public_impl<true>(
        batch,
        nullptr,
        cfg,
        views,
        shanten_opt,
        event_lens_opt,
        stream
    );
}

void launch_packet_v73_public_state_ex(
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
) {
    launch_packet_v73_public_impl<false>(
        fast::DeviceBatch{},
        states,
        cfg,
        views,
        shanten_opt,
        event_lens_opt,
        stream
    );
}

void launch_packet_v73_public_fast(
    const fast::DeviceBatch& batch,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    void* stream
) {
    launch_packet_v73_public_impl<true>(batch, nullptr, cfg, views, nullptr, nullptr, stream);
}

void launch_packet_v73_public_state(
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    void* stream
) {
    launch_packet_v73_public_impl<false>(
        fast::DeviceBatch{},
        states,
        cfg,
        views,
        nullptr,
        nullptr,
        stream
    );
}

}  // namespace mahcu::cuda_detail
