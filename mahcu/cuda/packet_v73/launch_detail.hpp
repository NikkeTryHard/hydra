// Internal cross-TU launch helpers for the split v7.3 wire kernels.
#pragma once

#include <cuda_runtime.h>

#include "../fast_state.hpp"
#include "mahcu/packet_v73.hpp"

namespace mahcu::cuda_detail {

void launch_v73_tok_ext_public_impl(
    bool from_fast,
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const i32* event_lens_opt,
    unsigned int blocks,
    cudaStream_t stream
);

void launch_v73_tok_ext_priv_impl(
    bool from_fast,
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    unsigned int blocks,
    cudaStream_t stream
);

void launch_v73_cand_feat_impl(
    bool from_fast,
    bool has_precomputed,
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    unsigned int blocks,
    cudaStream_t stream
);

void launch_v73_reading_targets_impl(
    bool from_fast,
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    bool fact_a,
    unsigned int blocks,
    cudaStream_t stream
);

}  // namespace mahcu::cuda_detail
