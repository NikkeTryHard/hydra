#include "bwd_kernel_decls.cuh"

namespace hydra3::v72 {

// M4c CandTarget loss backward: exact rl_loss.py:2345-2360 parity:
//   ch 0..2 = BCE(logits, target), ch 3 = Huber(delta=1.0), per-row mean 0.25*(bce0+bce1+bce2+huber3).

__global__ void __launch_bounds__(256, 4) v72_cand_target_weight_sum_kernel(
    const float* __restrict__ mask,
    int total_cands,
    float* __restrict__ w_sum_out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    float loc_w = 0.0F;
    for (int c = static_cast<int>(blockIdx.x) * 256 + tid; c < total_cands; c += stride) {
        const float m = mask[c];
        if (m > 0.0F) {
            loc_w += m;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_w += __shfl_down_sync(0xFFFFFFFFU, loc_w, off);
    }
    __shared__ float s_w[8];
    if ((tid & 31) == 0) {
        s_w[tid >> 5] = loc_w;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        if (tot > 0.0F) {
            atomicAdd(w_sum_out, tot);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_cand_target_loss_bwd_kernel(CandTargetLossBwdArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    float w_sum = 0.0F;
    if (a.mask_opt == nullptr) {
        w_sum = static_cast<float>(a.total_cands);
    } else if (a.w_sum_dev != nullptr) {
        w_sum = *a.w_sum_dev;
    } else {
        float loc_w = 0.0F;
        for (int c = tid; c < a.total_cands; c += 256) {
            const float m = a.mask_opt[c];
            if (m > 0.0F) {
                loc_w += m;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_w += __shfl_down_sync(0xFFFFFFFFU, loc_w, off);
        }
        __shared__ float s_w[8];
        if ((tid & 31) == 0) {
            s_w[tid >> 5] = loc_w;
        }
        __syncthreads();
        if (tid == 0) {
            s_w[0] = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        }
        __syncthreads();
        w_sum = s_w[0];
    }
    const float base_scale = (w_sum > 0.0F) ? (0.25F * a.weight / fmaxf(w_sum, 1.0e-30F)) : 0.0F;

    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int c = static_cast<int>(blockIdx.x) * 256 + tid; c < a.total_cands; c += stride) {
        const float m = (a.mask_opt != nullptr) ? a.mask_opt[c] : 1.0F;
        float* dst = a.d_logits_out + static_cast<Sz>(c) * 4U;
        if (!(m > 0.0F) || base_scale <= 0.0F) {
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
            continue;
        }
        const float sc = base_scale * m;
        const float* x = a.logits + static_cast<Sz>(c) * 4U;
        const float* y = a.targets + static_cast<Sz>(c) * 4U;
        const float p0 = 1.0F / (1.0F + expf(-x[0]));
        const float p1 = 1.0F / (1.0F + expf(-x[1]));
        const float p2 = 1.0F / (1.0F + expf(-x[2]));
        dst[0] = sc * (p0 - y[0]);
        dst[1] = sc * (p1 - y[1]);
        dst[2] = sc * (p2 - y[2]);
        const float diff3 = x[3] - y[3];
        const float g3 = (fabsf(diff3) > 1.0F) ? copysignf(1.0F, diff3) : diff3;
        dst[3] = sc * g3;
    }
}

// Multi-CTA exact active-row counter for ReadingTarget opp [B*3, 8] and tile [B*34, 3] heads.
__global__ void __launch_bounds__(256, 4) v72_reading_count_active_kernel(
    const float* __restrict__ opp_targets,
    int opp_rows,
    const float* __restrict__ tile_targets,
    int tile_rows,
    int* __restrict__ out2
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    const int idx0 = static_cast<int>(blockIdx.x) * 256 + tid;
    int loc_opp = 0;
    if (opp_targets != nullptr) {
        for (int r = idx0; r < opp_rows; r += stride) {
            if (opp_targets[static_cast<Sz>(r) * 8U] >= 0.0F) {
                ++loc_opp;
            }
        }
    }
    int loc_tile = 0;
    if (tile_targets != nullptr) {
        for (int r = idx0; r < tile_rows; r += stride) {
            if (tile_targets[static_cast<Sz>(r) * 3U + 1U] >= 0.0F) {
                ++loc_tile;
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_opp += __shfl_down_sync(0xFFFFFFFFU, loc_opp, off);
        loc_tile += __shfl_down_sync(0xFFFFFFFFU, loc_tile, off);
    }
    __shared__ int s_red[2][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        s_red[0][w] = loc_opp;
        s_red[1][w] = loc_tile;
    }
    __syncthreads();
    if (tid == 0) {
        const int tot_opp = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + s_red[0][4] +
            s_red[0][5] + s_red[0][6] + s_red[0][7];
        const int tot_tile = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + s_red[1][4] +
            s_red[1][5] + s_red[1][6] + s_red[1][7];
        if (tot_opp > 0) {
            atomicAdd(out2 + 0, tot_opp);
        }
        if (tot_tile > 0) {
            atomicAdd(out2 + 1, tot_tile);
        }
    }
}

// ReadingTarget Opp-Seat [B, 3, 8] loss backward (exact rl_loss.py:1138-1178 & 1210-1220 parity):
//   ch 0: tenpai BCE (w=1.0), ch 1..4: 4-class shanten CE (w=0.25), ch 5: dama-tenpai BCE (w=1.0),
//   ch 6: opp_dora Huber(0.25) (w=2.0), ch 7: opp_live_w Huber(0.25) (w=2.0), scaled by 1/8.

__global__ void __launch_bounds__(128, 6) v72_reading_opp_loss_bwd_kernel(ReadingOppLossBwdArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    int n_act = 0;
    if (a.n_act_dev != nullptr) {
        n_act = *a.n_act_dev;
    } else {
        int loc_act = 0;
        for (int r = tid; r < a.total_rows; r += 128) {
            if (a.targets[static_cast<Sz>(r) * 8U] >= 0.0F) {
                ++loc_act;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_act += __shfl_down_sync(0xFFFFFFFFU, loc_act, off);
        }
        __shared__ int s_act[4];
        if ((tid & 31) == 0) {
            s_act[tid >> 5] = loc_act;
        }
        __syncthreads();
        if (tid == 0) {
            s_act[0] = s_act[0] + s_act[1] + s_act[2] + s_act[3];
        }
        __syncthreads();
        n_act = s_act[0];
    }
    const float scale =
        (n_act > 0 && a.weight > 0.0F) ? (a.weight / (8.0F * static_cast<float>(n_act))) : 0.0F;

    constexpr float kDelta = 0.25F;
    const int stride = static_cast<int>(gridDim.x) * 128;
    for (int r = static_cast<int>(blockIdx.x) * 128 + tid; r < a.total_rows; r += stride) {
        float* dst = a.d_logits_out + static_cast<Sz>(r) * 8U;
        const float* y = a.targets + static_cast<Sz>(r) * 8U;
        if (!(y[0] >= 0.0F) || scale <= 0.0F) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                dst[c] = 0.0F;
            }
            continue;
        }
        const float* x = a.logits + static_cast<Sz>(r) * 8U;
        const float p0 = 1.0F / (1.0F + expf(-x[0]));
        dst[0] = scale * (p0 - y[0]);

        const float ysum = y[1] + y[2] + y[3] + y[4];
        if (ysum > 0.5F) {
            const float inv_y = 1.0F / ysum;
            const float mx = fmaxf(fmaxf(x[1], x[2]), fmaxf(x[3], x[4]));
            const float e0 = expf(x[1] - mx);
            const float e1 = expf(x[2] - mx);
            const float e2 = expf(x[3] - mx);
            const float e3 = expf(x[4] - mx);
            const float inv_e = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
            const float sc_sh = 0.25F * scale;
            dst[1] = sc_sh * (e0 * inv_e - y[1] * inv_y);
            dst[2] = sc_sh * (e1 * inv_e - y[2] * inv_y);
            dst[3] = sc_sh * (e2 * inv_e - y[3] * inv_y);
            dst[4] = sc_sh * (e3 * inv_e - y[4] * inv_y);
        } else {
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
            dst[4] = 0.0F;
        }

        const float p5 = 1.0F / (1.0F + expf(-x[5]));
        dst[5] = scale * (p5 - y[5]);

        const float d6 = x[6] - y[6];
        dst[6] = 2.0F * scale * ((fabsf(d6) > kDelta) ? copysignf(kDelta, d6) : d6);
        const float d7 = x[7] - y[7];
        dst[7] = 2.0F * scale * ((fabsf(d7) > kDelta) ? copysignf(kDelta, d7) : d7);
    }
}

// ReadingTarget Tile-Dpts [B, 34, 3] loss backward (exact rl_loss.py:1180-1220 parity):
//   ch 0: danger-weighted max_dora_wait Huber(0.25) (w=4.0, 4x when danger),
//   ch 1: any_rii_wait BCE(pos_weight=4.0) (w=0.5),
//   ch 2: any_dama_wait BCE(pos_weight=4.0) (w=0.5), scaled by 1/8.

__global__ void __launch_bounds__(256, 4) v72_reading_tile_loss_bwd_kernel(
    ReadingTileLossBwdArgs a
) {
    const int tid = static_cast<int>(threadIdx.x);
    int n_act = 0;
    if (a.n_act_dev != nullptr) {
        n_act = *a.n_act_dev;
    } else {
        int loc_act = 0;
        for (int r = tid; r < a.total_rows; r += 256) {
            if (a.targets[static_cast<Sz>(r) * 3U + 1U] >= 0.0F) {
                ++loc_act;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_act += __shfl_down_sync(0xFFFFFFFFU, loc_act, off);
        }
        __shared__ int s_act[8];
        if ((tid & 31) == 0) {
            s_act[tid >> 5] = loc_act;
        }
        __syncthreads();
        if (tid == 0) {
            s_act[0] = s_act[0] + s_act[1] + s_act[2] + s_act[3] + s_act[4] + s_act[5] + s_act[6] +
                s_act[7];
        }
        __syncthreads();
        n_act = s_act[0];
    }
    const float scale =
        (n_act > 0 && a.weight > 0.0F) ? (a.weight / (8.0F * static_cast<float>(n_act))) : 0.0F;

    constexpr float kDelta = 0.25F;
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int r = static_cast<int>(blockIdx.x) * 256 + tid; r < a.total_rows; r += stride) {
        float* dst = a.d_logits_out + static_cast<Sz>(r) * 3U;
        const float* y = a.targets + static_cast<Sz>(r) * 3U;
        if (!(y[1] >= 0.0F) || scale <= 0.0F) {
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            continue;
        }
        const float* x = a.logits + static_cast<Sz>(r) * 3U;
        const float w_dpts = (y[1] > 0.5F || y[2] > 0.5F) ? 4.0F : 1.0F;
        const float d0 = x[0] - y[0];
        dst[0] = 4.0F * w_dpts * scale * ((fabsf(d0) > kDelta) ? copysignf(kDelta, d0) : d0);
        const float p1 = 1.0F / (1.0F + expf(-x[1]));
        dst[1] = 0.5F * scale * (p1 * (1.0F + 3.0F * y[1]) - 4.0F * y[1]);
        const float p2 = 1.0F / (1.0F + expf(-x[2]));
        dst[2] = 0.5F * scale * (p2 * (1.0F + 3.0F * y[2]) - 4.0F * y[2]);
    }
}

}  // namespace hydra3::v72
