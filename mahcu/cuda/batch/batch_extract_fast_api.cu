// Fast-view metadata extraction kernels and CudaBatch download entry points.
#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {
namespace {

// One warp covers 32 consecutive games. The three mask words are one coalesced
// load per lane; the unpacked 87-byte rows are flushed back as u32 words so the
// host-side `download_legal_masks` buffer is written at full bandwidth.
static_assert((32 * kMaxActions) % 4 == 0, "warp mask flush must be u32-aligned");

__global__ void extract_fast_legal_masks_kernel(fast::DeviceBatch batch, u8* MAHCU_RESTRICT out) {
    __shared__ __align__(16) u8 sh_mask[32][kMaxActions];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_base = static_cast<int>(blockIdx.x) * 32;
    const int g = g_base + lane;
    if (g < batch.games) {
        const u32 m0 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask0)];
        const u32 m1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask1)];
        const u32 m2 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
#pragma unroll
        for (int bit = 0; bit < kMaxActions; ++bit) {
            const u32 word = bit < 32 ? m0 : (bit < 64 ? m1 : m2);
            sh_mask[lane][bit] = static_cast<u8>((word >> static_cast<u32>(bit & 31)) & 1U);
        }
    }
    __syncwarp();
    const int remaining = (batch.games - g_base) * kMaxActions;
    if (remaining <= 0) {
        return;
    }
    constexpr int kFlushWords = (32 * kMaxActions) / 4;
    u8* dst = out + static_cast<std::size_t>(g_base) * static_cast<std::size_t>(kMaxActions);
    const u8* src = &sh_mask[0][0];
    if (remaining >= 32 * kMaxActions) {
        u32* dst32 = reinterpret_cast<u32*>(dst);
        const u32* src32 = reinterpret_cast<const u32*>(src);
        for (int i = lane; i < kFlushWords; i += 32) {
            dst32[i] = src32[i];
        }
    } else {
        // Partial tail warp: only whole games exist in the output buffer.
        for (int i = lane; i < remaining; i += 32) {
            dst[i] = src[i];
        }
    }
}

__global__ void extract_fast_current_players_kernel(
    fast::DeviceBatch batch,
    i8* MAHCU_RESTRICT out
) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= batch.games) {
        return;
    }
    const u32 flags1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    out[g] = static_cast<i8>((flags1 >> 8U) & 3U);
}

__global__ void extract_fast_terminated_kernel(fast::DeviceBatch batch, u8* MAHCU_RESTRICT out) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= batch.games) {
        return;
    }
    const u32 rpack = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    out[g] = static_cast<u8>((rpack >> 28U) & 1U);
}

// Compute settled points (score * 100) and wind-tiebroken placement ranks (1..4)
// directly from ColdMeta without unpacking legacy AoS State.
__global__ void extract_fast_outcomes_kernel(
    fast::DeviceBatch batch,
    i32* MAHCU_RESTRICT out_scores4,
    u8* MAHCU_RESTRICT out_ranks4
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    const fast::ColdMeta& cm = batch.cold[lane];
    int order[kPlayers] = {0, 1, 2, 3};
    for (int i = 0; i < kPlayers; ++i) {
        for (int j = i + 1; j < kPlayers; ++j) {
            const int a = order[i];
            const int b = order[j];
            if (cm.score[b] > cm.score[a] ||
                (cm.score[b] == cm.score[a] && cm.init_wind[b] < cm.init_wind[a])) {
                order[i] = b;
                order[j] = a;
            }
        }
    }
    const std::size_t base = static_cast<std::size_t>(lane) * static_cast<std::size_t>(kPlayers);
    if (out_scores4 != nullptr) {
        for (int p = 0; p < kPlayers; ++p) {
            out_scores4[base + static_cast<std::size_t>(p)] = cm.score[p] * 100;
        }
    }
    if (out_ranks4 != nullptr) {
        for (int r = 0; r < kPlayers; ++r) {
            out_ranks4[base + static_cast<std::size_t>(order[r])] = static_cast<u8>(r + 1);
        }
    }
}

}  // namespace

void CudaBatch::extract_outcomes_async(i32* d_scores4, u8* d_ranks4, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "extract_outcomes_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    extract_fast_outcomes_kernel<<<impl.extract_blocks(), 256, 0, s>>>(
        impl.fast_batch,
        d_scores4,
        d_ranks4
    );
    check(cudaGetLastError(), "extract_fast_outcomes_kernel");
}

void CudaBatch::download_outcomes(i32* h_scores4, u8* h_ranks4) {
    Impl& impl = *impl_;

    struct OutcomesGuard {
        i32* d_scores = nullptr;
        u8* d_ranks = nullptr;

        OutcomesGuard() = default;
        OutcomesGuard(const OutcomesGuard&) = delete;
        OutcomesGuard& operator=(const OutcomesGuard&) = delete;

        ~OutcomesGuard() {
            if (d_scores != nullptr) {
                (void)cudaFree(d_scores);
            }
            if (d_ranks != nullptr) {
                (void)cudaFree(d_ranks);
            }
        }
    } guard{};

    const std::size_t score_bytes =
        static_cast<std::size_t>(impl.games) * static_cast<std::size_t>(kPlayers) * sizeof(i32);
    const std::size_t rank_bytes =
        static_cast<std::size_t>(impl.games) * static_cast<std::size_t>(kPlayers) * sizeof(u8);
    if (h_scores4 != nullptr) {
        check(cudaMalloc(&guard.d_scores, score_bytes), "cudaMalloc outcome scores");
    }
    if (h_ranks4 != nullptr) {
        check(cudaMalloc(&guard.d_ranks, rank_bytes), "cudaMalloc outcome ranks");
    }
    extract_outcomes_async(guard.d_scores, guard.d_ranks, impl.stream);
    if (h_scores4 != nullptr) {
        check(
            cudaMemcpyAsync(
                h_scores4,
                guard.d_scores,
                score_bytes,
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy outcome scores"
        );
    }
    if (h_ranks4 != nullptr) {
        check(
            cudaMemcpyAsync(
                h_ranks4,
                guard.d_ranks,
                rank_bytes,
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy outcome ranks"
        );
    }
    check(cudaStreamSynchronize(impl.stream), "outcomes sync");
}

void CudaBatch::download_legal_masks(u8* out) {
    Impl& impl = *impl_;
    if (impl.fast_valid) {
        impl.ensure_fast_meta();
        extract_fast_legal_masks_kernel<<<impl.mask_blocks(), 32, 0, impl.stream>>>(
            impl.fast_batch,
            impl.device_legal_masks
        );
        check(cudaGetLastError(), "extract_legal_masks_kernel");
        check(
            cudaMemcpyAsync(
                out,
                impl.device_legal_masks,
                static_cast<std::size_t>(impl.games) * static_cast<std::size_t>(kMaxActions),
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy legal masks"
        );
        check(cudaStreamSynchronize(impl.stream), "mask sync");
        return;
    }
    impl.ensure_states_synced();
    check(
        cudaMemcpy2DAsync(
            out,
            kMaxActions,
            reinterpret_cast<const char*>(impl.states) + offsetof(State, legal_action_mask),
            sizeof(State),
            kMaxActions,
            static_cast<std::size_t>(impl.games),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy legal masks"
    );
    check(cudaStreamSynchronize(impl.stream), "mask sync");
}

void CudaBatch::download_current_players(i8* out) {
    Impl& impl = *impl_;
    if (impl.fast_valid) {
        impl.ensure_fast_meta();
        extract_fast_current_players_kernel<<<impl.extract_blocks(), 256, 0, impl.stream>>>(
            impl.fast_batch,
            impl.device_current_players
        );
        check(cudaGetLastError(), "extract_current_players_kernel");
        check(
            cudaMemcpyAsync(
                out,
                impl.device_current_players,
                static_cast<std::size_t>(impl.games) * sizeof(i8),
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy current players"
        );
        check(cudaStreamSynchronize(impl.stream), "player sync");
        return;
    }
    impl.ensure_states_synced();
    check(
        cudaMemcpy2DAsync(
            out,
            sizeof(i8),
            reinterpret_cast<const char*>(impl.states) + offsetof(State, current_player),
            sizeof(State),
            sizeof(i8),
            static_cast<std::size_t>(impl.games),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy current players"
    );
    check(cudaStreamSynchronize(impl.stream), "player sync");
}

void CudaBatch::download_terminated(u8* out) {
    Impl& impl = *impl_;
    if (impl.fast_valid) {
        impl.ensure_fast_meta();
        extract_fast_terminated_kernel<<<impl.extract_blocks(), 256, 0, impl.stream>>>(
            impl.fast_batch,
            impl.device_terminated
        );
        check(cudaGetLastError(), "extract_terminated_kernel");
        check(
            cudaMemcpyAsync(
                out,
                impl.device_terminated,
                static_cast<std::size_t>(impl.games) * sizeof(u8),
                cudaMemcpyDeviceToHost,
                impl.stream
            ),
            "copy terminated"
        );
        check(cudaStreamSynchronize(impl.stream), "terminated sync");
        return;
    }
    impl.ensure_states_synced();
    check(
        cudaMemcpy2DAsync(
            out,
            sizeof(u8),
            reinterpret_cast<const char*>(impl.states) + offsetof(State, terminated),
            sizeof(State),
            sizeof(u8),
            static_cast<std::size_t>(impl.games),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy terminated"
    );
    check(cudaStreamSynchronize(impl.stream), "terminated sync");
}

}  // namespace mahcu
