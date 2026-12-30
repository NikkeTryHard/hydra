#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "batch_detail.cuh"
#include "batch_impl.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu {

CudaBatch::Impl::Impl(
    const Tables& host_tables,
    EngineConfig engine_config,
    int lane_count,
    u64 seed,
    bool warp
)
    : config(engine_config), games(lane_count), base_seed(seed), warp_layout(warp) {
    check(cudaStreamCreate(&stream), "cudaStreamCreate");
    check(
        cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags aux_stream"
    );
    check(
        cudaStreamCreateWithFlags(&aux2_stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags aux2_stream"
    );
    check(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "ev_fork create");
    check(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming), "ev_join create");
    check(cudaEventCreateWithFlags(&ev_join2, cudaEventDisableTiming), "ev_join2 create");
    // The rule kernel keeps its state in local memory and reads random
    // table rows; give it the largest L1 carveout (no shared memory).
    configure_self_play_kernel_cache();
    const std::size_t hand_bytes = 61036 * sizeof(u32);
    const std::size_t yaku_bytes = kSuitCodeCount * 3 * sizeof(u32);
    const std::size_t shanten_bytes = kShantenRowCount * sizeof(u32);
    check(cudaMalloc(&device_hand, hand_bytes), "cudaMalloc hand");
    check(cudaMalloc(&device_yaku, yaku_bytes), "cudaMalloc yaku");
    check(cudaMalloc(&device_shanten, shanten_bytes), "cudaMalloc shanten");
    check(cudaMalloc(&device_flags, kSuitFlagsBytes * sizeof(u8)), "cudaMalloc flags");
    check(
        cudaMemcpyAsync(
            device_hand,
            host_tables.hand_bits,
            hand_bytes,
            cudaMemcpyHostToDevice,
            stream
        ),
        "copy hand"
    );
    check(
        cudaMemcpyAsync(device_yaku, host_tables.yaku, yaku_bytes, cudaMemcpyHostToDevice, stream),
        "copy yaku"
    );
    check(
        cudaMemcpyAsync(
            device_shanten,
            host_tables.shanten,
            shanten_bytes,
            cudaMemcpyHostToDevice,
            stream
        ),
        "copy shanten"
    );
    check(
        cudaMemcpyAsync(
            device_flags,
            host_tables.suit_flags,
            kSuitFlagsBytes * sizeof(u8),
            cudaMemcpyHostToDevice,
            stream
        ),
        "copy flags"
    );
    check(cudaStreamSynchronize(stream), "table upload");

    // Only reserve L2 for the 23.4 MB yaku table on the legacy path; the
    // fast self-play path guards yaku lookups by can_win (<0.2% hit rate)
    // and benefits from the full 48 MiB L2 for AoSoA game state.
    if (!fast_eligible()) {
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 24U << 20);
        cudaStreamAttrValue access{};
        access.accessPolicyWindow.base_ptr = device_yaku;
        access.accessPolicyWindow.num_bytes = yaku_bytes;
        access.accessPolicyWindow.hitRatio = 1.0F;
        access.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        access.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &access) !=
            cudaSuccess) {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0U);
    }

    tables.hand_bits = device_hand;
    tables.yaku = device_yaku;
    tables.shanten = device_shanten;
    tables.suit_flags = device_flags;

    check(
        cudaMalloc(&device_actions, static_cast<std::size_t>(games) * sizeof(i32)),
        "cudaMalloc actions"
    );
    if (!fast_eligible()) {
        ensure_states();
    }
}

CudaBatch::Impl::~Impl() {
    if (stream != nullptr) {
        cudaStreamSynchronize(stream);
    }
    if (aux_stream != nullptr) {
        cudaStreamSynchronize(aux_stream);
    }
    if (aux2_stream != nullptr) {
        cudaStreamSynchronize(aux2_stream);
    }
    for (int i = 0; i < 4; ++i) {
        if (per_dec_graphs[i] != nullptr) {
            cudaGraphExecDestroy(per_dec_graphs[i]);
        }
    }
    if (ev_fork != nullptr) {
        cudaEventDestroy(ev_fork);
    }
    if (ev_join != nullptr) {
        cudaEventDestroy(ev_join);
    }
    if (ev_join2 != nullptr) {
        cudaEventDestroy(ev_join2);
    }
    if (fast_allocated) {
        cudaFree(fast_batch.hot);
        cudaFree(fast_batch.pmask);
        cudaFree(fast_batch.deck);
        cudaFree(fast_batch.river);
        cudaFree(fast_batch.history);
        cudaFree(fast_batch.melds);
        cudaFree(fast_batch.cold);
        cudaFree(fast_batch.cold_queue);
        cudaFree(fast_batch.kan_queue);
        cudaFree(fast_batch.reset_queue);
        cudaFree(fast_batch.yaku_queue);
        cudaFree(fast_counters);
        cudaFreeHost(h_unfinished);
    }
    if (device_lane_seeds != nullptr) {
        cudaFree(device_lane_seeds);
    }
    if (token_bits != nullptr) {
        cudaFree(token_bits);
    }
    if (device_legal_masks != nullptr) {
        cudaFree(device_legal_masks);
    }
    if (device_current_players != nullptr) {
        cudaFree(device_current_players);
    }
    if (device_terminated != nullptr) {
        cudaFree(device_terminated);
    }
    if (descriptors != nullptr) {
        cudaFree(descriptors);
    }
    if (device_shanten_v71 != nullptr) {
        cudaFree(device_shanten_v71);
    }
    if (states != nullptr) {
        cudaFree(states);
    }
    if (deals != nullptr) {
        cudaFree(deals);
    }
    if (observations != nullptr) {
        cudaFree(observations);
    }
    if (device_actions != nullptr) {
        cudaFree(device_actions);
    }
    if (device_ids != nullptr) {
        cudaFree(device_ids);
    }
    if (device_hand != nullptr) {
        cudaFree(device_hand);
    }
    if (device_yaku != nullptr) {
        cudaFree(device_yaku);
    }
    if (device_shanten != nullptr) {
        cudaFree(device_shanten);
    }
    if (device_flags != nullptr) {
        cudaFree(device_flags);
    }
    if (aux2_stream != nullptr) {
        cudaStreamDestroy(aux2_stream);
    }
    if (aux_stream != nullptr) {
        cudaStreamDestroy(aux_stream);
    }
    if (stream != nullptr) {
        cudaStreamDestroy(stream);
    }
}

CudaBatch::CudaBatch(
    const Tables& tables,
    EngineConfig config,
    int games,
    u64 base_seed,
    bool warp_layout
)
    : impl_(std::make_unique<Impl>(tables, config, games, base_seed, warp_layout)) {}

CudaBatch::~CudaBatch() = default;
CudaBatch::CudaBatch(CudaBatch&&) noexcept = default;
CudaBatch& CudaBatch::operator=(CudaBatch&&) noexcept = default;

int CudaBatch::games() const {
    return impl_->games;
}

}  // namespace mahcu
