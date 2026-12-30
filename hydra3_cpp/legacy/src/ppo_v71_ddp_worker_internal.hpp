#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "hydra3/arena.hpp"
#include "ppo_v71_ddp_state.hpp"

namespace hydra3::v71::ppo_detail {

inline void cp_ddp_s(void* d, const void* src, std::size_t n, cudaMemcpyKind k, cudaStream_t s) {
    if (n > 0U) {
        cuda_check(cudaMemcpyAsync(d, src, n, k, s), "ppo ddp memcpy");
    }
}

[[nodiscard]] inline int select_ddp_cand_bucket(int b, int tc, int ccap) noexcept {
    const auto b64 = static_cast<std::int64_t>(b);
    const auto cap64 = static_cast<std::int64_t>(ccap);
    const std::array<int, 3U> kBuckets{
        static_cast<int>(std::min<std::int64_t>(b64 * 10, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 12, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 16, cap64)),
    };
    for (const int c : kBuckets) {
        if (c >= tc && c > 0) {
            return c;
        }
    }
    return ccap;
}

void enqueue_actor_allreduce(PpoDdpShared& sh, std::size_t slot, bool use_split);

void rank_phase_rollout_and_ref_kl(PpoDdpShared& sh, std::size_t r_idx);
void rank_phase_actor_epochs(PpoDdpShared& sh, std::size_t r_idx);
void rank_phase_critic_fifo(PpoDdpShared& sh, std::size_t r_idx);
void rank_phase_vrpo_train(PpoDdpShared& sh, std::size_t r_idx);

}  // namespace hydra3::v71::ppo_detail
