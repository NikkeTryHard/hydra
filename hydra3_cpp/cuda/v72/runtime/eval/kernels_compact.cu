#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

// Deterministic 1-CTA ascending-order lane compaction (Fix 0.1, <1.5 us for B<=4096, STACK: 0).
__global__ void __launch_bounds__(256, 1) v72_eval_compact_active_lanes_kernel(
    EvalCompactActiveArgs a
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    __shared__ U32 s_cw[8];
    __shared__ U32 s_ow[8];
    __shared__ U32 s_cbase;
    __shared__ U32 s_obase;
    if (tid == 0) {
        s_cbase = 0U;
        s_obase = 0U;
    }
    __syncthreads();

    for (int base = 0; base < a.games; base += 256) {
        const int g = base + tid;
        bool c_ok = false;
        bool o_ok = false;
        if (g < a.games) {
            const bool cm = (a.cand_lane_mask[g] != 0U);
            const bool om = (a.opp_lane_mask[g] != 0U);
            if (a.fuse_mirror != 0) {
                c_ok = cm || om;
            } else {
                c_ok = cm;
                o_ok = om;
            }
        }
        const U32 mc = __ballot_sync(kFullMask, c_ok);
        const U32 mo = __ballot_sync(kFullMask, o_ok);
        if (lane == 0) {
            s_cw[warp] = static_cast<U32>(__popc(mc));
            s_ow[warp] = static_cast<U32>(__popc(mo));
        }
        __syncthreads();
        if (tid == 0) {
            U32 rc = s_cbase;
            U32 ro = s_obase;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const U32 cc = s_cw[w];
                const U32 oo = s_ow[w];
                s_cw[w] = rc;
                s_ow[w] = ro;
                rc += cc;
                ro += oo;
            }
            s_cbase = rc;
            s_obase = ro;
        }
        __syncthreads();
        if (c_ok && a.cand_active_lanes != nullptr) {
            const U32 slot = s_cw[warp] + static_cast<U32>(__popc(mc & lt_mask));
            a.cand_active_lanes[slot] = g;
        }
        if (o_ok && a.opp_active_lanes != nullptr) {
            const U32 slot = s_ow[warp] + static_cast<U32>(__popc(mo & lt_mask));
            a.opp_active_lanes[slot] = g;
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (a.d_cand_active_cnt != nullptr) {
            *a.d_cand_active_cnt = s_cbase;
        }
        if (a.d_opp_active_cnt != nullptr) {
            *a.d_opp_active_cnt = s_obase;
        }
    }
}

// Stage 1: per-slot legal-action bitmask & count (zero atomics, deterministic!).
__global__ void __launch_bounds__(128, 6) v72_eval_count_desc_kernel(EvalCompactArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_lim = (a.d_active_count != nullptr) ? static_cast<int>(*a.d_active_count) : a.games;
    if (slot >= n_lim) {
        return;
    }
    const int g = (a.active_lanes != nullptr) ? a.active_lanes[slot] : slot;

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
    if (lane == 0) {
        const U32 lc = c[0] + c[1] + c[2] + c[3];
        a.slot_masks[slot] = make_uint4(m[0], m[1], m[2], m[3]);
        a.lc_out[slot] = static_cast<std::uint8_t>(lc);
        if (a.lc_full_out != nullptr) {
            a.lc_full_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
}

// Stage 2: deterministic 1-CTA ascending exclusive prefix scan of lc_out -> offsets_out,
// and zeroes padded tail slots [n_lim .. pad_slots) for bucketed Hopper forward!
__global__ void __launch_bounds__(256, 1) v72_eval_scan_offsets_kernel(EvalCompactArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_lim = (a.d_active_count != nullptr) ? static_cast<int>(*a.d_active_count) : a.games;
    __shared__ U32 s_wsum[8];
    __shared__ U32 s_base;
    if (tid == 0) {
        s_base = 0U;
    }
    __syncthreads();

    for (int base = 0; base < n_lim; base += 256) {
        const int slot = base + tid;
        const U32 lc = (slot < n_lim) ? static_cast<U32>(a.lc_out[slot]) : 0U;
        U32 incl = lc;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const U32 up = __shfl_up_sync(kFullMask, incl, off);
            if (lane >= off) {
                incl += up;
            }
        }
        if (lane == 31) {
            s_wsum[warp] = incl;
        }
        __syncthreads();
        if (tid == 0) {
            U32 run = s_base;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const U32 s = s_wsum[w];
                s_wsum[w] = run;
                run += s;
            }
            s_base = run;
        }
        __syncthreads();
        if (slot < n_lim) {
            const U32 off = s_wsum[warp] + (incl - lc);
            if (off + lc > a.cap_cands) {
                a.lc_out[slot] = 0U;
                a.offsets_out[slot] = 0U;
                if (a.lc_full_out != nullptr) {
                    const int g = (a.active_lanes != nullptr) ? a.active_lanes[slot] : slot;
                    a.lc_full_out[g] = 0U;
                }
            } else {
                a.offsets_out[slot] = off;
            }
        }
        __syncthreads();
    }
    for (int slot = n_lim + tid; slot < a.pad_slots; slot += 256) {
        a.lc_out[slot] = 0U;
        a.offsets_out[slot] = 0U;
    }
    if (tid == 0 && a.d_total_cands != nullptr) {
        *a.d_total_cands = (s_base <= a.cap_cands) ? s_base : a.cap_cands;
    }
}

// Stage 3: compact legal descriptors in exact ascending (slot, act) order!
__global__ void __launch_bounds__(128, 6) v72_eval_compact_desc_kernel(EvalCompactArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_lim = (a.d_active_count != nullptr) ? static_cast<int>(*a.d_active_count) : a.games;
    if (slot >= n_lim) {
        return;
    }
    const U32 lc = static_cast<U32>(a.lc_out[slot]);
    if (lc == 0U) {
        return;
    }
    const U32 base = a.offsets_out[slot];
    const uint4 mv = a.slot_masks[slot];
    const U32 m[4] = {mv.x, mv.y, mv.z, mv.w};
    const int g = (a.active_lanes != nullptr) ? a.active_lanes[slot] : slot;
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * 16U
    );
    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    const bool copy_cf = (a.dense_cand_feat != nullptr && a.compact_cand_feat != nullptr);
    const auto* src_cf4 = copy_cf
        ? reinterpret_cast<const uint4*>(
              a.dense_cand_feat +
              static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * static_cast<Sz>(kV73CandFeatCols)
          )
        : nullptr;
    auto* dst_cf4 = copy_cf ? reinterpret_cast<uint4*>(a.compact_cand_feat) : nullptr;
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
            if (copy_cf) {
                dst_cf4[static_cast<Sz>(idx) * 2U + 0U] = src_cf4[static_cast<Sz>(act) * 2U + 0U];
                dst_cf4[static_cast<Sz>(idx) * 2U + 1U] = src_cf4[static_cast<Sz>(act) * 2U + 1U];
            }
        }
        prefix += static_cast<U32>(__popc(m[p]));
    }
}

}  // namespace hydra3::v72
