#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/shared/smolgen_bias.cuh"
#include "shared/attn_math_common.cuh"

namespace hydra3::kernels::v8 {

namespace {

using namespace detail;

constexpr int kSmolgenThreads = 128;
constexpr int kSmolgenWarps = 4;
constexpr int kSmolgenMaxGen = kV8SmolgenGenSize;
constexpr int kSmolgenPairs = kAttnSeqLen * kAttnSeqLen;  // 1,521
constexpr int kSmolgenOutPad = 1536;  // 128B aligned >= 1,521

template <int kNumEdges>
__device__ __forceinline__ int smolgen_edge_type(int i, int j) noexcept {
    if constexpr (kNumEdges == kAttnGraphEdgeTypesDirected) {
        return static_cast<int>(graph_edge_type_39x39_directed24(i, j));
    }
    return static_cast<int>(graph_edge_type_39x39(i, j));
}

// Dual-arch portable Tile-Smolgen + static 16-edge or directed 24-edge Mahjong graph bias forward.
// Computes:
//   b_shared_out[b, h, i, j] = (gen_out[b, h] . w_b_shared[i*39+j]) + b_graph[h, edge(i, j)]
// When gen_out == nullptr (or w_b_shared == nullptr), executes the B_graph-only
// Gate G1b ablation cleanly without touching Smolgen buffers.
// SMEM: <= 3,424 B (<= 4,096 B), <= 48 regs, STACK: 0 on both sm_90a and sm_120a.
template <int kNumEdges>
__global__ void __launch_bounds__(kSmolgenThreads, 10) v8_smolgen_bias_fwd_kernel(
    const __nv_bfloat16* __restrict__ gen_out,
    const __nv_bfloat16* __restrict__ w_b_shared,
    const __nv_bfloat16* __restrict__ b_graph,
    __nv_bfloat16* __restrict__ b_shared_out,
    int kv_heads,
    int gen_size
) {
    struct alignas(128) SmolgenFwdSmem {
        float s_gen[kSmolgenMaxGen];  // 256 B
        float s_bgraph[static_cast<std::size_t>(kNumEdges)];  // 64 B (16) or 96 B (24)
        __nv_bfloat16 s_out[kSmolgenOutPad];  // 3,072 B
    };

    static_assert(sizeof(SmolgenFwdSmem) <= 4096U, "smolgen fwd SMEM exceeds 4 KiB budget");

    __shared__ SmolgenFwdSmem smem;

    v8_pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bh = static_cast<int>(blockIdx.x);
    const int h = bh % kv_heads;
    const bool has_smolgen = (gen_out != nullptr && w_b_shared != nullptr && gen_size > 0);

    if (tid < kNumEdges) {
        smem.s_bgraph[tid] = (b_graph != nullptr)
            ? __bfloat162float(b_graph[static_cast<std::size_t>(h * kNumEdges + tid)])
            : 0.0f;
    }
    if (has_smolgen && tid < gen_size) {
        const std::size_t gen_base =
            static_cast<std::size_t>(bh) * static_cast<std::size_t>(gen_size);
        smem.s_gen[tid] = __bfloat162float(gen_out[gen_base + static_cast<std::size_t>(tid)]);
    }
    __syncthreads();

    const std::size_t out_base =
        static_cast<std::size_t>(bh) * static_cast<std::size_t>(kSmolgenPairs);

    if (!has_smolgen) {
        for (int ij = tid; ij < kSmolgenPairs; ij += kSmolgenThreads) {
            const int i = ij / kAttnSeqLen;
            const int j = ij - i * kAttnSeqLen;
            const int edge = smolgen_edge_type<kNumEdges>(i, j);
            b_shared_out[out_base + static_cast<std::size_t>(ij)] =
                __float2bfloat16_rn(smem.s_bgraph[edge]);
        }
        v8_pdl_launch_dependents();
        return;
    }

    // Full Smolgen + B_graph fusion: each warp owns rows ij = warp + 4*k, reading
    // w_b_shared[ij, 0..gen_size-1] with 100% coalesced cache-line transactions.
    for (int ij = warp; ij < kSmolgenPairs; ij += kSmolgenWarps) {
        const std::size_t w_row = static_cast<std::size_t>(ij) * static_cast<std::size_t>(gen_size);
        float acc = 0.0f;
        for (int g = lane; g < gen_size; g += 32) {
            acc = fmaf(
                smem.s_gen[g],
                __bfloat162float(w_b_shared[w_row + static_cast<std::size_t>(g)]),
                acc
            );
        }
        acc = v8_warp_sum_f32(acc);
        if (lane == 0) {
            const int i = ij / kAttnSeqLen;
            const int j = ij - i * kAttnSeqLen;
            const int edge = smolgen_edge_type<kNumEdges>(i, j);
            smem.s_out[ij] = __float2bfloat16_rn(acc + smem.s_bgraph[edge]);
        }
    }
    __syncthreads();

    // Coalesced global write-back of b_shared_out[bh, 0..1520].
    for (int ij = tid; ij < kSmolgenPairs; ij += kSmolgenThreads) {
        b_shared_out[out_base + static_cast<std::size_t>(ij)] = smem.s_out[ij];
    }
    v8_pdl_launch_dependents();
}

// Dual-arch portable Tile-Smolgen + static 16-edge or directed 24-edge Mahjong graph bias backward.
// Accumulates:
//   d_b_graph_f32[h, edge(i,j)] += sum_b d_b_shared[b, h, i, j]
//   d_gen_out[b, h, g]          =  sum_{ij} d_b_shared[b, h, ij] * w_b_shared[ij, g]
//   d_w_b_shared_f32[ij, g]     += sum_{b,h} d_b_shared[b, h, ij] * gen_out[b, h, g]
// When gen_out == nullptr (or w_b_shared == nullptr), skips Smolgen gradients
// and reduces d_b_graph_f32 only.
// SMEM: <= 1,664 B (<= 4,096 B), <= 48 regs, STACK: 0 on both sm_90a and sm_120a.
template <int kNumEdges>
__global__ void __launch_bounds__(kSmolgenThreads, 10) v8_smolgen_bias_bwd_kernel(
    const float* __restrict__ d_b_shared,
    const __nv_bfloat16* __restrict__ gen_out,
    const __nv_bfloat16* __restrict__ w_b_shared,
    __nv_bfloat16* __restrict__ d_gen_out,
    float* __restrict__ d_w_b_shared_f32,
    float* __restrict__ d_b_graph_f32,
    int kv_heads,
    int gen_size
) {
    struct alignas(128) SmolgenBwdSmem {
        float s_gen[kSmolgenMaxGen];  // 256 B
        float s_dgen[kSmolgenWarps][kSmolgenMaxGen];  // 1,024 B
        float s_dbgraph[kSmolgenWarps]
                       [static_cast<std::size_t>(kNumEdges)];  // 256 B (16) or 384 B (24)
    };

    static_assert(sizeof(SmolgenBwdSmem) <= 4096U, "smolgen bwd SMEM exceeds 4 KiB budget");

    __shared__ SmolgenBwdSmem smem;

    v8_pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bh = static_cast<int>(blockIdx.x);
    const int h = bh % kv_heads;
    const bool has_smolgen = (gen_out != nullptr && w_b_shared != nullptr && gen_size > 0);
    const bool want_dgen = has_smolgen && (d_gen_out != nullptr);
    const bool want_dw = has_smolgen && (d_w_b_shared_f32 != nullptr);

    if (lane < kNumEdges) {
        smem.s_dbgraph[warp][lane] = 0.0f;
    }
    if (has_smolgen && tid < gen_size) {
        const std::size_t gen_base =
            static_cast<std::size_t>(bh) * static_cast<std::size_t>(gen_size);
        smem.s_gen[tid] = __bfloat162float(gen_out[gen_base + static_cast<std::size_t>(tid)]);
    }
    __syncthreads();

    const std::size_t db_base =
        static_cast<std::size_t>(bh) * static_cast<std::size_t>(kSmolgenPairs);

    if (!has_smolgen) {
        if (d_b_graph_f32 != nullptr) {
            for (int ij = tid; ij < kSmolgenPairs; ij += kSmolgenThreads) {
                const int i = ij / kAttnSeqLen;
                const int j = ij - i * kAttnSeqLen;
                const int edge = smolgen_edge_type<kNumEdges>(i, j);
                const float db = d_b_shared[db_base + static_cast<std::size_t>(ij)];
                atomicAdd(&smem.s_dbgraph[warp][edge], db);
            }
            __syncthreads();
            if (tid < kNumEdges) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < kSmolgenWarps; ++w) {
                    tot += smem.s_dbgraph[w][tid];
                }
                atomicAdd(&d_b_graph_f32[static_cast<std::size_t>(h * kNumEdges + tid)], tot);
            }
        }
        v8_pdl_launch_dependents();
        return;
    }

    // Keep d_gen accumulators in registers (2 floats per lane for gen_size <= 64).
    float dgen0 = 0.0f;
    float dgen1 = 0.0f;
    const int g0 = lane;
    const int g1 = lane + 32;
    const float gen_val0 = (g0 < gen_size) ? smem.s_gen[g0] : 0.0f;
    const float gen_val1 = (g1 < gen_size) ? smem.s_gen[g1] : 0.0f;

    for (int ij = warp; ij < kSmolgenPairs; ij += kSmolgenWarps) {
        const float db = d_b_shared[db_base + static_cast<std::size_t>(ij)];
        if (lane == 0 && d_b_graph_f32 != nullptr) {
            const int i = ij / kAttnSeqLen;
            const int j = ij - i * kAttnSeqLen;
            const int edge = smolgen_edge_type<kNumEdges>(i, j);
            smem.s_dbgraph[warp][edge] += db;
        }
        const std::size_t w_row = static_cast<std::size_t>(ij) * static_cast<std::size_t>(gen_size);
        if (g0 < gen_size) {
            if (want_dgen) {
                dgen0 = fmaf(
                    db,
                    __bfloat162float(w_b_shared[w_row + static_cast<std::size_t>(g0)]),
                    dgen0
                );
            }
            if (want_dw) {
                atomicAdd(&d_w_b_shared_f32[w_row + static_cast<std::size_t>(g0)], db * gen_val0);
            }
        }
        if (g1 < gen_size) {
            if (want_dgen) {
                dgen1 = fmaf(
                    db,
                    __bfloat162float(w_b_shared[w_row + static_cast<std::size_t>(g1)]),
                    dgen1
                );
            }
            if (want_dw) {
                atomicAdd(&d_w_b_shared_f32[w_row + static_cast<std::size_t>(g1)], db * gen_val1);
            }
        }
    }

    if (want_dgen) {
        if (g0 < gen_size) {
            smem.s_dgen[warp][g0] = dgen0;
        }
        if (g1 < gen_size) {
            smem.s_dgen[warp][g1] = dgen1;
        }
    }
    __syncthreads();

    if (want_dgen && tid < gen_size) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kSmolgenWarps; ++w) {
            tot += smem.s_dgen[w][tid];
        }
        const std::size_t gen_base =
            static_cast<std::size_t>(bh) * static_cast<std::size_t>(gen_size);
        d_gen_out[gen_base + static_cast<std::size_t>(tid)] = __float2bfloat16_rn(tot);
    }

    if (d_b_graph_f32 != nullptr && tid < kNumEdges) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kSmolgenWarps; ++w) {
            tot += smem.s_dbgraph[w][tid];
        }
        atomicAdd(&d_b_graph_f32[static_cast<std::size_t>(h * kNumEdges + tid)], tot);
    }
    v8_pdl_launch_dependents();
}

}  // namespace

void launch_v8_smolgen_bias_fwd(
    const SmolgenBiasConfig& cfg,
    const SmolgenBiasFwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.kv_heads <= 0 || v.b_shared_out == nullptr) {
        return;
    }
    if (cfg.seq_len != kV8SeqLen) {
        throw std::invalid_argument(
            "v8_smolgen_bias_fwd requires seq_len=39 (got " + std::to_string(cfg.seq_len) + ")"
        );
    }
    if (v.gen_out != nullptr && (cfg.gen_size <= 0 || cfg.gen_size > kV8SmolgenGenSize)) {
        throw std::invalid_argument(
            "v8_smolgen_bias_fwd requires 1 <= gen_size <= 64 (got " +
            std::to_string(cfg.gen_size) + ")"
        );
    }
    const int ne = (cfg.num_edges > 0) ? cfg.num_edges : kV8GraphEdgeTypes;
    if (ne != kV8GraphEdgeTypes && ne != kV8GraphEdgeTypesDirected) {
        throw std::invalid_argument(
            "v8_smolgen_bias_fwd requires num_edges in {16, 24} (got " + std::to_string(ne) + ")"
        );
    }
    const unsigned int grid = static_cast<unsigned int>(cfg.batch * cfg.kv_heads);
    if (ne == kV8GraphEdgeTypesDirected) {
        v8_smolgen_bias_fwd_kernel<kAttnGraphEdgeTypesDirected>
            <<<grid, kSmolgenThreads, 0, stream>>>(
                v.gen_out,
                v.w_b_shared,
                v.b_graph,
                v.b_shared_out,
                cfg.kv_heads,
                cfg.gen_size
            );
    } else {
        v8_smolgen_bias_fwd_kernel<kAttnGraphEdgeTypes><<<grid, kSmolgenThreads, 0, stream>>>(
            v.gen_out,
            v.w_b_shared,
            v.b_graph,
            v.b_shared_out,
            cfg.kv_heads,
            cfg.gen_size
        );
    }
}

void launch_v8_smolgen_bias_bwd(
    const SmolgenBiasConfig& cfg,
    const SmolgenBiasBwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.kv_heads <= 0 || v.d_b_shared == nullptr) {
        return;
    }
    if (cfg.seq_len != kV8SeqLen) {
        throw std::invalid_argument(
            "v8_smolgen_bias_bwd requires seq_len=39 (got " + std::to_string(cfg.seq_len) + ")"
        );
    }
    if (v.gen_out != nullptr && (cfg.gen_size <= 0 || cfg.gen_size > kV8SmolgenGenSize)) {
        throw std::invalid_argument(
            "v8_smolgen_bias_bwd requires 1 <= gen_size <= 64 (got " +
            std::to_string(cfg.gen_size) + ")"
        );
    }
    const int ne = (cfg.num_edges > 0) ? cfg.num_edges : kV8GraphEdgeTypes;
    if (ne != kV8GraphEdgeTypes && ne != kV8GraphEdgeTypesDirected) {
        throw std::invalid_argument(
            "v8_smolgen_bias_bwd requires num_edges in {16, 24} (got " + std::to_string(ne) + ")"
        );
    }
    const unsigned int grid = static_cast<unsigned int>(cfg.batch * cfg.kv_heads);
    if (ne == kV8GraphEdgeTypesDirected) {
        v8_smolgen_bias_bwd_kernel<kAttnGraphEdgeTypesDirected>
            <<<grid, kSmolgenThreads, 0, stream>>>(
                v.d_b_shared,
                v.gen_out,
                v.w_b_shared,
                v.d_gen_out,
                v.d_w_b_shared_f32,
                v.d_b_graph_f32,
                cfg.kv_heads,
                cfg.gen_size
            );
    } else {
        v8_smolgen_bias_bwd_kernel<kAttnGraphEdgeTypes><<<grid, kSmolgenThreads, 0, stream>>>(
            v.d_b_shared,
            v.gen_out,
            v.w_b_shared,
            v.d_gen_out,
            v.d_w_b_shared_f32,
            v.d_b_graph_f32,
            cfg.kv_heads,
            cfg.gen_size
        );
    }
}

}  // namespace hydra3::kernels::v8
