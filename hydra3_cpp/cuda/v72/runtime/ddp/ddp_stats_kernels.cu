#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

__device__ __forceinline__ double ddp_warp_sum_f64_early(double v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(256, 4) v72_ddp_cstar_opp_stats_kernel(DdpCstarOppArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    double sx = 0.0;
    double sz = 0.0;
    double sxz = 0.0;
    double sz2 = 0.0;
    double cnt = 0.0;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < a.n; i += stride) {
        if ((a.valid_opt != nullptr && a.valid_opt[i] == 0U) ||
            (a.hero_mask_opt != nullptr && a.hero_mask_opt[i] == 0U)) {
            continue;
        }
        const double x = static_cast<double>(a.adv_raw[i]);
        const double z = static_cast<double>(a.opp_cv_unit[i]);
        sx += x;
        sz += z;
        sxz += x * z;
        sz2 += z * z;
        cnt += 1.0;
    }
    sx = ddp_warp_sum_f64_early(sx);
    sz = ddp_warp_sum_f64_early(sz);
    sxz = ddp_warp_sum_f64_early(sxz);
    sz2 = ddp_warp_sum_f64_early(sz2);
    cnt = ddp_warp_sum_f64_early(cnt);
    __shared__ double sh[5][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sh[0][w] = sx;
        sh[1][w] = sz;
        sh[2][w] = sxz;
        sh[3][w] = sz2;
        sh[4][w] = cnt;
    }
    __syncthreads();
    if (tid < 5) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(a.stats5_out + tid, tot);
        }
    }
}

__device__ __forceinline__ double ddp_warp_sum_f64(double v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(256, 4) v72_ddp_stage_critic_ev_kernel(DdpStageCriticEvArgs a) {
    const int phase = static_cast<int>(blockIdx.y);
    if (phase < 0 || phase >= 3) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    double sy = 0.0;
    double sy2 = 0.0;
    double se = 0.0;
    double se2 = 0.0;
    double cnt = 0.0;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < a.n; i += stride) {
        if ((a.valid_opt != nullptr && a.valid_opt[i] == 0U) ||
            (a.hero_mask_opt != nullptr && a.hero_mask_opt[i] == 0U)) {
            continue;
        }
        const int rid = static_cast<int>(a.round_id[i]);
        const int st = (rid < 4) ? 0 : ((rid < 7) ? 1 : 2);
        if (st != phase) {
            continue;
        }
        const double y = static_cast<double>(a.target_ret[i]);
        const double e = static_cast<double>(a.pred_v[i]) - y;
        sy += y;
        sy2 += y * y;
        se += e;
        se2 += e * e;
        cnt += 1.0;
    }
    sy = ddp_warp_sum_f64(sy);
    sy2 = ddp_warp_sum_f64(sy2);
    se = ddp_warp_sum_f64(se);
    se2 = ddp_warp_sum_f64(se2);
    cnt = ddp_warp_sum_f64(cnt);
    __shared__ double sh[5][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sh[0][w] = sy;
        sh[1][w] = sy2;
        sh[2][w] = se;
        sh[3][w] = se2;
        sh[4][w] = cnt;
    }
    __syncthreads();
    if (tid < 5) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(a.stats15_out + static_cast<Sz>(phase) * 5U + static_cast<Sz>(tid), tot);
        }
    }
}

__global__ void __launch_bounds__(128, 6) v72_ddp_cat_entropy_kernel(DdpCatEntArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_tb = a.horizon * a.games;
    if (idx >= n_tb) {
        return;
    }
    if ((a.valid_step != nullptr && a.valid_step[idx] == 0U) ||
        (a.hero_mask != nullptr && a.hero_mask[idx] == 0U)) {
        return;
    }
    const int lc = static_cast<int>(a.lc[idx]);
    if (lc <= 1) {
        return;
    }
    const int t = idx / a.games;
    const Sz lp_base =
        static_cast<Sz>(t) * static_cast<Sz>(a.cap_cands) + static_cast<Sz>(a.offsets[idx]);
    float ent = 0.0F;
    for (int k = lane; k < lc; k += 32) {
        const float lp = a.old_logp[lp_base + static_cast<Sz>(k)];
        const float p = expf(lp);
        if (p > 0.0F) {
            ent -= p * lp;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ent += __shfl_xor_sync(kFullMask, ent, off);
    }
    if (lane == 0) {
        const int cat = static_cast<int>(a.cat_win[idx] & 3U);
        atomicAdd(a.out8 + cat, static_cast<double>(ent));
        atomicAdd(a.out8 + 4 + cat, 1.0);
    }
}

__global__ void __launch_bounds__(256, 4) v72_ddp_event_gru_norm_kernel(DdpEventGruNormArgs a) {
    const Sz tid = static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;
    const Sz start = static_cast<Sz>(blockIdx.x) * 256U + tid;
    double s_dw = 0.0;
    double s_wx = 0.0;
    double s_wh = 0.0;
    for (Sz i = start; i < a.dw_numel; i += stride) {
        const double d1 = static_cast<double>(a.dw1_w[i]);
        const double d2 = static_cast<double>(a.dw2_w[i]);
        s_dw += d1 * d1 + d2 * d2;
    }
    for (Sz i = start; i < a.gru_numel; i += stride) {
        const double wx = static_cast<double>(a.gru_wx[i]);
        const double wh = static_cast<double>(a.gru_wh[i]);
        s_wx += wx * wx;
        s_wh += wh * wh;
    }
    s_dw = ddp_warp_sum_f64(s_dw);
    s_wx = ddp_warp_sum_f64(s_wx);
    s_wh = ddp_warp_sum_f64(s_wh);
    __shared__ double sh[3][8];
    if ((tid & 31U) == 0U) {
        const Sz w = tid >> 5U;
        sh[0][w] = s_dw;
        sh[1][w] = s_wx;
        sh[2][w] = s_wh;
    }
    __syncthreads();
    if (tid < 3U) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(a.out3 + tid, tot);
        }
    }
}

cudaError_t launch_v72_ddp_cstar_opp_stats(
    const DdpCstarOppArgs& a,
    unsigned int blocks,
    cudaStream_t stream
) {
    v72_ddp_cstar_opp_stats_kernel<<<blocks, 256U, 0U, stream>>>(a);
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_stage_critic_ev(
    const DdpStageCriticEvArgs& a,
    unsigned int blocks,
    cudaStream_t stream
) {
    v72_ddp_stage_critic_ev_kernel<<<dim3(blocks, 3U, 1U), 256U, 0U, stream>>>(a);
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_cat_entropy(
    const DdpCatEntArgs& a,
    unsigned int blocks,
    cudaStream_t stream
) {
    v72_ddp_cat_entropy_kernel<<<blocks, 128U, 0U, stream>>>(a);
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_event_gru_norm(
    const DdpEventGruNormArgs& a,
    unsigned int blocks,
    cudaStream_t stream
) {
    v72_ddp_event_gru_norm_kernel<<<blocks, 256U, 0U, stream>>>(a);
    return cudaGetLastError();
}

}  // namespace hydra3::v72::ddp
