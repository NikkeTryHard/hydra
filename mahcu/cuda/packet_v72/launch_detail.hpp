// Internal cross-TU launch helpers for the split v7.2 wire kernels.
#pragma once

#include <cuda_runtime.h>

#include "../fast_state.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables.hpp"

namespace mahcu::cuda_detail {

void launch_v72_wire_extend_public_state(
    const State* states,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    unsigned int blocks,
    cudaStream_t stream
);

void launch_v72_wire_extend_public_fast(
    const fast::DeviceBatch& batch,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    unsigned int blocks,
    cudaStream_t stream
);

void launch_v72_tenpai_dama_yaku_state(
    const State* states,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    unsigned int blocks,
    cudaStream_t stream
);

void launch_v72_tenpai_dama_yaku_fast(
    const fast::DeviceBatch& batch,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    unsigned int blocks,
    cudaStream_t stream
);

void launch_v72_wire_extend_priv_impl(
    bool from_fast,
    const fast::DeviceBatch& batch,
    const State* states,
    Tables tables,
    const PacketV72Config& cfg,
    const PacketV72PrivViews& views,
    unsigned int blocks,
    cudaStream_t stream
);

}  // namespace mahcu::cuda_detail
