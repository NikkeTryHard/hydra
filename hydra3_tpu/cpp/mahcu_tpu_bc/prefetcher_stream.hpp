#pragma once
#ifdef HYDRA3_HAS_BC_RUST

#include "prefetcher_slots.hpp"

namespace hydra3::tpu_host {

inline bool BcTpuPrefetcher::open_epoch_stream(int epoch) {
    H3BcV72StreamOpts opts{};
    opts.use_val = cfg_.is_val ? 1 : 0;
    opts.chunk_decisions = eff_chunk_dec_;
    opts.num_workers = (cfg_.rust_workers > 0) ? static_cast<std::size_t>(cfg_.rust_workers) : 0U;
    opts.start_game = 0U;
    opts.start_decision = 0U;
    opts.player_weights_path_or_null = nullptr;
    if (cfg_.is_val) {
        opts.has_shuffle_seed = 0;
        opts.shuffle_seed = 0ULL;
        opts.reservoir_decisions = 0U;
        opts.actor_weight_min = 1.0F;
        opts.actor_weight_max = 1.0F;
        opts.critic_subsample_kyoku = 0;
        opts.augment_mode = 0;
    } else {
        opts.has_shuffle_seed = 1;
        opts.shuffle_seed = cfg_.seed + static_cast<std::uint64_t>(epoch) * kEpochSeedStep;
        const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        const std::size_t res_cap = (summary_.train_games <= (max_sz / 512U))
            ? (summary_.train_games * 512U)
            : cfg_.reservoir_decisions;
        opts.reservoir_decisions = std::min<std::size_t>(cfg_.reservoir_decisions, res_cap);
        opts.actor_weight_min = 0.25F;
        opts.actor_weight_max = 4.0F;
        opts.critic_subsample_kyoku = cfg_.critic_subsample_kyoku ? 1 : 0;
        opts.augment_mode = static_cast<std::int32_t>(cfg_.augment_mode);
    }

    H3BcV72Stream* s = h3_bc_v72_stream_open(manifest_.get(), &opts);
    if (s == nullptr) {
        throw std::runtime_error(
            std::string("BcTpuPrefetcher: h3_bc_v72_stream_open failed: ") + h3_bc_last_error()
        );
    }
    bool stopped_now = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        std::lock_guard<std::mutex> slk(stream_mu_);
        if (stop_) {
            stopped_now = true;
        } else {
            active_stream_ = s;
        }
    }
    if (stopped_now) {
        h3_bc_v72_stream_cancel(s);
        h3_bc_v72_stream_close(s);
        return false;
    }
    prod_stream_ = s;
    return true;
}

inline void BcTpuPrefetcher::close_epoch_stream() noexcept {
    H3BcV72Stream* to_close = nullptr;
    {
        std::lock_guard<std::mutex> slk(stream_mu_);
        to_close = active_stream_;
        active_stream_ = nullptr;
    }
    prod_stream_ = nullptr;
    if (to_close != nullptr) {
        h3_bc_v72_stream_close(to_close);
    }
}

}  // namespace hydra3::tpu_host
#endif  // HYDRA3_HAS_BC_RUST
