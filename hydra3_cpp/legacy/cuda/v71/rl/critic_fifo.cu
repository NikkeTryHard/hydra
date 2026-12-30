#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/token_pack_v71.cuh"
#include "hydra3/v71/rl.hpp"

namespace hydra3::v71::kernels {

namespace {

namespace pk = hydra3::kernels::detail;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using sz = std::size_t;

constexpr int kFifoThr = 128;
constexpr sz kTokE = pk::kUnpackedTokenElemsV71;
constexpr sz kTokU4 = pk::kPackedTokenUint4sV71;
constexpr sz kPrivF4 = static_cast<sz>(kPrivFeatDim) / 4U;

static_assert(kTokE == 2496U && (kTokE % 4U) == 0U);
static_assert(kTokU4 == 130U);
static_assert(static_cast<sz>(kPrivFeatDim) == 160U && kPrivF4 == 40U);

}  // namespace

__global__ void __launch_bounds__(kFifoThr, 4) v71_critic_fifo_pack_kernel(
    V71CriticFifoPackViews v,
    int count
) {
    const int i = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (i >= count) {
        return;
    }
    const u32 sd = v.active_idx[i];
    const auto iu = static_cast<u64>(i);
    const auto su = static_cast<u64>(sd);

    const auto* src_pt = reinterpret_cast<const uint4*>(v.src_packed_tok + su * 2080ULL);
    auto* dst_pt = reinterpret_cast<uint4*>(v.dst_packed_tok + iu * 2080ULL);
    for (int k = tid; k < static_cast<int>(kTokU4); k += kFifoThr) {
        dst_pt[k] = src_pt[k];
    }

    auto* dst_priv4 = reinterpret_cast<float4*>(v.dst_priv_f32 + iu * 160ULL);
    if (v.src_priv_f32 != nullptr) {
        const auto* src_priv4 = reinterpret_cast<const float4*>(v.src_priv_f32 + su * 160ULL);
        if (tid < static_cast<int>(kPrivF4)) {
            dst_priv4[tid] = src_priv4[tid];
        }
    } else if (tid < static_cast<int>(kPrivF4)) {
        dst_priv4[tid] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }

    if (tid == 0) {
        const float* sr = v.src_ret_v4 + su * 4ULL;
        float* dr = v.dst_ret_v4 + iu * 4ULL;
        dr[0] = sr[0];
        dr[1] = sr[1];
        dr[2] = sr[2];
        dr[3] = sr[3];

        float q0 = 0.25F;
        float q1 = 0.25F;
        float q2 = 0.25F;
        float q3 = 0.25F;
        if (v.src_kyoku_start_p4 != nullptr) {
            const float* q = v.src_kyoku_start_p4 + su * 4ULL;
            const float qs = q[0] + q[1] + q[2] + q[3];
            if (isfinite(qs) && qs > 0.5F) {
                q0 = q[0];
                q1 = q[1];
                q2 = q[2];
                q3 = q[3];
            }
        }
        float* dq = v.dst_kyoku_start_p4 + iu * 4ULL;
        dq[0] = q0;
        dq[1] = q1;
        dq[2] = q2;
        dq[3] = q3;

        float sd_out = 0.0F;
        if (v.src_score_delta != nullptr) {
            const float r = v.src_score_delta[su];
            const float rf = isfinite(r) ? r : 0.0F;
            const float scaled = (fabsf(rf) > 10.0F) ? (rf / 24000.0F) : rf;
            sd_out = fminf(fmaxf(scaled, -1.0F), 1.0F);
        }
        v.dst_score_delta[iu] = sd_out;
        v.dst_weight[iu] = v.active_weight[iu];
    }
}

__global__ void __launch_bounds__(kFifoThr, 4) v71_critic_fifo_gather_kernel(
    V71CriticFifoSliceTable slices,
    V71CriticFifoGatherViews dst,
    int batch
) {
    __shared__ alignas(16) u16 s_bf16[kTokE];
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= batch) {
        return;
    }
    const u32 key = dst.sample_keys[b];
    const u32 sl = key >> 29U;
    const u64 row = static_cast<u64>(key & 0x1FFFFFFFU);
    const auto bu = static_cast<u64>(b);

    pk::unpack_token_block_v71_bf16(slices.packed_tok[sl] + row * 2080ULL, s_bf16);
    __syncthreads();

    auto* dst_tok4 = reinterpret_cast<float4*>(dst.dst_tok_f32 + bu * kTokE);
    for (int k = tid; k < static_cast<int>(kTokE / 4U); k += kFifoThr) {
        const int base = k * 4;
        dst_tok4[k] = make_float4(
            __bfloat162float(__ushort_as_bfloat16(s_bf16[base])),
            __bfloat162float(__ushort_as_bfloat16(s_bf16[base + 1])),
            __bfloat162float(__ushort_as_bfloat16(s_bf16[base + 2])),
            __bfloat162float(__ushort_as_bfloat16(s_bf16[base + 3]))
        );
    }

    if (tid < static_cast<int>(kPrivF4)) {
        const auto* src_p4 = reinterpret_cast<const float4*>(slices.priv_f32[sl] + row * 160ULL);
        auto* dst_p4 = reinterpret_cast<float4*>(dst.dst_priv_f32 + bu * 160ULL);
        dst_p4[tid] = src_p4[tid];
    }

    if (tid == 0) {
        const float* sr = slices.ret_v4[sl] + row * 4ULL;
        const float* sq = slices.kyoku_start_p4[sl] + row * 4ULL;
        float* dr = dst.dst_ret_v4 + bu * 4ULL;
        float* dq = dst.dst_kyoku_start_p4 + bu * 4ULL;
        dr[0] = sr[0];
        dr[1] = sr[1];
        dr[2] = sr[2];
        dr[3] = sr[3];
        dq[0] = sq[0];
        dq[1] = sq[1];
        dq[2] = sq[2];
        dq[3] = sq[3];
        dst.dst_score_delta[bu] = slices.score_delta[sl][row];
        dst.dst_weight[bu] = slices.weight[sl][row];
    }
}

void launch_v71_critic_fifo_pack(
    const V71CriticFifoPackViews& views,
    int count,
    cudaStream_t stream
) {
    if (count <= 0) {
        return;
    }
    v71_critic_fifo_pack_kernel<<<static_cast<unsigned int>(count), kFifoThr, 0U, stream>>>(
        views,
        count
    );
    cuda_check(cudaGetLastError(), "v71_critic_fifo_pack_kernel");
}

void launch_v71_critic_fifo_gather(
    const V71CriticFifoSliceTable& slices,
    const V71CriticFifoGatherViews& dst,
    int batch,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    v71_critic_fifo_gather_kernel<<<static_cast<unsigned int>(batch), kFifoThr, 0U, stream>>>(
        slices,
        dst,
        batch
    );
    cuda_check(cudaGetLastError(), "v71_critic_fifo_gather_kernel");
}

}  // namespace hydra3::v71::kernels
