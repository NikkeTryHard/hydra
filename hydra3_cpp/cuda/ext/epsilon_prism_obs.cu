// Clean-room 100% GPU Epsilon-Prism v760 compact-active and relational-bias kernels.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "epsilon_obs_common.cuh"
#include "ext/epsilon_prism_common.cuh"
#include "ext/mortal_v4_common.cuh"
#include "mahcu/action.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"

namespace hydra3::ext::epsilon_detail {
namespace {

__global__ void __launch_bounds__(256, 4) eps_compact_active_kernel(CompactArgs a) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= a.batch.games)
        return;
    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    if (((rp >> 28U) & 1U) != 0U)
        return;
    if (a.lane_mask != nullptr && a.lane_mask[g] == 0U)
        return;
    const u32 slot = atomicAdd(a.active_count, 1U);
    a.active_lanes[slot] = g;
}

__device__ __forceinline__ int eps_tile_rel_23(int q, int k) noexcept {
    if (q == k)
        return 0;
    if (q < 27 && k < 27) {
        if (q / 9 == k / 9) {
            const int d = k - q;
            return (d < 0) ? (d + 9) : (d + 8);
        }
        return (q % 9 == k % 9) ? 17 : 18;
    }
    if (q < 27 || k < 27)
        return 22;
    if (q < 31 && k < 31)
        return 19;
    if (q >= 31 && k >= 31)
        return 20;
    return 21;
}

struct RelBuildArgs {
    const i32* rel_attr;  // [B, kMaxSeq, 9]
    const i32* ev_cnt;  // [B]
    i16* rel_codes;  // [B, kMaxSeq, kMaxSeq, 2]
    int B;
    int S;
};

// Grid: (B * S), Block: 160 -> 1 thread per key k in [0..S-1] for each (b, q)!
__global__ void __launch_bounds__(160, 4) eps_build_relations_kernel(RelBuildArgs a) {
    const int bq = static_cast<int>(blockIdx.x);
    if (bq >= a.B * a.S)
        return;
    const int b = bq / a.S;
    const int q = bq - b * a.S;
    const int k = static_cast<int>(threadIdx.x);
    if (k >= a.S)
        return;

    const i32* base = a.rel_attr + static_cast<std::size_t>(b) * kMaxSeq * 9U;
    const i32* aq = base + static_cast<std::size_t>(q) * 9U;
    const i32* ak = base + static_cast<std::size_t>(k) * 9U;

    const int tq = (q == 0) ? 0 : ((q < 5) ? 1 : ((q < kFixed) ? 2 : 3));
    const int tk = (k == 0) ? 0 : ((k < 5) ? 1 : ((k < kFixed) ? 2 : 3));

    const int s0 = 4 * tq + tk;
    int s1 = 0, s2 = 0;
    if (aq[0] > 0 && ak[0] > 0) {
        const int r = eps_tile_rel_23(aq[0] - 1, ak[0] - 1);
        if (r < 15)
            s1 = r + 1;
        else
            s2 = r - 14;
    }
    const int oq = aq[1], ok = ak[1];
    int s3 = 0;
    if (oq > 0 && ok > 0)
        s3 = 1 + ((ok - oq + 4) & 3);
    else if (oq == 0 && ok > 0)
        s3 = 4 + ok;
    else if (oq > 0 && ok == 0)
        s3 = 8 + oq;

    auto phase = [](int ev, int rk) -> int {
        return (rk > 0) ? (1 + ((ev >= rk) ? 1 : 0) + ((ev > rk) ? 1 : 0)) : 0;
    };
    int s4 = 0;
    if (tk == 3) {
        const int after_last = (aq[4] > 0 && ak[2] > aq[4]) ? 1 : 0;
        s4 = 1 + phase(ak[2], ak[3]) + 4 * after_last;
    } else if (tq == 3 && tk == 1) {
        s4 = 9 + phase(aq[2], ak[3]);
    }

    int s5 = 0;
    if (tq == 3 && tk == 3) {
        const int d = ak[2] - aq[2];
        const int mag = (d < 0) ? -d : d;
        const int stp = ((mag >= 1) ? 1 : 0) + ((mag >= 2) ? 1 : 0) + ((mag >= 4) ? 1 : 0) +
            ((mag >= 8) ? 1 : 0);
        const int sgn = (d > 0) ? 1 : ((d < 0) ? -1 : 0);
        s5 = 5 + sgn * stp;
    } else if (tq != 3 && tk == 3) {
        const int age = base[2] - ak[2];
        s5 = 10 + ((age >= 5) ? 1 : 0) + ((age >= 9) ? 1 : 0) + ((age >= 17) ? 1 : 0);
    }

    int s6 = 0;
    if (tq == 3 && tk == 3) {
        const bool fwd = (aq[5] > 0 && aq[5] == ak[2]);
        const bool bwd = (!fwd && ak[5] > 0 && ak[5] == aq[2]);
        s6 = (fwd ? 1 : 0) + (bwd ? 2 : 0);
    } else if (tq == 1 && tk == 2 && oq >= 2) {
        s6 = 3 + ak[6 + (oq - 2)];
    } else if (tq == 2 && tk == 1 && ok >= 2) {
        s6 = 7 + aq[6 + (ok - 2)];
    }

    const u16 w0 =
        static_cast<u16>((s0 & 0xF) | ((s1 & 0xF) << 4) | ((s2 & 0xF) << 8) | ((s3 & 0xF) << 12));
    const u16 w1 = static_cast<u16>((s4 & 0xF) | ((s5 & 0xF) << 4) | ((s6 & 0xF) << 8));
    const std::size_t off =
        ((static_cast<std::size_t>(b) * kMaxSeq + static_cast<std::size_t>(q)) * kMaxSeq +
         static_cast<std::size_t>(k)) *
        2U;
    a.rel_codes[off + 0U] = static_cast<i16>(w0);
    a.rel_codes[off + 1U] = static_cast<i16>(w1);
}

}  // namespace

void launch_epsilon_compact_active(
    const mahcu::fast::DeviceBatch& batch,
    const std::uint8_t* d_lane_mask,
    int* d_active_lanes,
    mahcu::u32* d_active_count,
    cudaStream_t stream
) {
    const unsigned int blks = (static_cast<unsigned int>(batch.games) + 255U) / 256U;
    if (blks == 0U)
        return;
    eps_compact_active_kernel<<<blks, 256U, 0U, stream>>>(
        {batch, d_lane_mask, d_active_lanes, d_active_count}
    );
    ck(cudaGetLastError(), "eps compact_active launch");
}

void launch_epsilon_build_relations(
    const EpsilonBatchDeviceBuf& buf,
    int active_b,
    int max_ev,
    cudaStream_t stream
) {
    if (active_b <= 0)
        return;
    const int S = kFixed + max_ev;
    eps_build_relations_kernel<<<static_cast<unsigned int>(active_b * S), 160U, 0U, stream>>>(
        {buf.relation_attr, buf.event_count, buf.rel_codes, active_b, S}
    );
    ck(cudaGetLastError(), "eps build_relations launch");
}

}  // namespace hydra3::ext::epsilon_detail
