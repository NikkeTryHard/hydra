#include "rl_internal.cuh"

namespace hydra3::v72::rl {

__global__ void __launch_bounds__(128, 6) v72_rl_compact_desc_kernel(CompactDescArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games) {
        return;
    }

    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * 16U
    );
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;

    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        const bool ok = (act < kMaxActV71) &&
            (a.dense_desc[(static_cast<Sz>(g) * kMaxActV71 + act) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    const U32 lc = c[0] + c[1] + c[2] + c[3];

    U32 base = 0U;
    if (lane == 0) {
        if (a.event_lens != nullptr) {
            const int ev = a.event_lens[g];
            if (ev > 0) {
                atomicMax(a.d_tc2 + 1, static_cast<U32>(ev));
            }
        }
        base = (lc > 0U) ? atomicAdd(a.d_tc2, lc) : 0U;
        if (base + lc > a.cap_cands) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        } else {
            a.offsets_out[g] = base;
            a.lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFullMask, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }

    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    const bool copy_cf = (a.dense_cand_feat != nullptr && a.compact_cand_feat != nullptr);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
            if (copy_cf) {
                const auto* src_cf = reinterpret_cast<const uint4*>(
                    a.dense_cand_feat +
                    (static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) + static_cast<Sz>(act)) *
                        static_cast<Sz>(kV73CandFeatCols)
                );
                auto* dst_cf = reinterpret_cast<uint4*>(
                    a.compact_cand_feat + static_cast<Sz>(idx) * static_cast<Sz>(kV73CandFeatCols)
                );
                dst_cf[0] = src_cf[0];
                dst_cf[1] = src_cf[1];
            }
        }
        prefix += c[p];
    }
}

void launch_v72_rl_compact_desc(const CompactDescArgs& a, cudaStream_t stream) {
    v72_rl_compact_desc_kernel<<<static_cast<unsigned int>((a.games + 3) / 4), 128U, 0U, stream>>>(
        a
    );
}

}  // namespace hydra3::v72::rl
