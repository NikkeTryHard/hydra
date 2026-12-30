#include "bwd_kernel_decls.cuh"

namespace hydra3::v72 {

__device__ __forceinline__ V72PayoffVec
dev_payoff_vec_bwd(V72UtilityMode mode, float uma_lambda) noexcept {
    if (mode == V72UtilityMode::ArenaPlackettLuce) {
        return V72PayoffVec{{1.0F, 0.6F, 0.0F, -1.2F}};
    }
    if (mode == V72UtilityMode::MeanRank) {
        return V72PayoffVec{{1.0F, 1.0F / 3.0F, -1.0F / 3.0F, -1.0F}};
    }
    return V72PayoffVec{{1.0F, 0.5F, 0.0F, -(uma_lambda / 6.0F)}};
}

// Computes exact active-mask normalization scales for PrivQ action heads (matching ValueHead &
// TPU 1.000x under 1/8 TV holdout and League hero_mask) while preserving V72-DEF-7 masked NaN
// safety (never reading targets where mask <= 0). Multi-CTA when gridDim.x > 1 (paired with
// v72_dist_q_finalize_scales_kernel); single-CTA direct finalize when gridDim.x == 1.
__global__ void __launch_bounds__(256, 4) v72_dist_q_active_scales_kernel(DistQActiveScalesArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    float loc_ce = 0.0F;
    float loc_mse = 0.0F;
    float loc_opp = 0.0F;
    const bool need_ce = (a.q_rk4_soft_tgt != nullptr && a.ce_weight > 0.0F);
    const bool need_mse = (a.mse_weight > 0.0F);
    const bool need_opp = (a.q_rk4_opp_soft_tgt != nullptr && a.opp_ce_weight > 0.0F);
    for (int c = static_cast<int>(blockIdx.x) * 256 + tid; c < a.total_cands; c += stride) {
        if (need_ce) {
            const float m = (a.q_rk4_mask != nullptr) ? a.q_rk4_mask[c] : 1.0F;
            if (m > 0.0F) {
                const float* y = a.q_rk4_soft_tgt + static_cast<Sz>(c) * 4U;
                if (y[0] + y[1] + y[2] + y[3] > 0.5F) {
                    loc_ce += m;
                }
            }
        }
        if (need_mse && a.q_scalar_mask != nullptr) {
            const float m = a.q_scalar_mask[c];
            if (m > 0.0F) {
                loc_mse += m;
            }
        }
        if (need_opp) {
            const float m = (a.q_rk4_opp_mask != nullptr) ? a.q_rk4_opp_mask[c] : 1.0F;
            if (m > 0.0F) {
                const float* ybase = a.q_rk4_opp_soft_tgt + static_cast<Sz>(c) * 12U;
                int valid_opps = 0;
#pragma unroll
                for (int opp = 0; opp < 3; ++opp) {
                    const float* y = ybase + opp * 4;
                    if (y[0] + y[1] + y[2] + y[3] > 0.5F) {
                        ++valid_opps;
                    }
                }
                if (valid_opps > 0) {
                    loc_opp += m * static_cast<float>(valid_opps);
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_ce += __shfl_down_sync(0xFFFFFFFFU, loc_ce, off);
        loc_mse += __shfl_down_sync(0xFFFFFFFFU, loc_mse, off);
        loc_opp += __shfl_down_sync(0xFFFFFFFFU, loc_opp, off);
    }
    __shared__ float s_red[3][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        s_red[0][w] = loc_ce;
        s_red[1][w] = loc_mse;
        s_red[2][w] = loc_opp;
    }
    __syncthreads();
    if (tid == 0) {
        const float sum_ce = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + s_red[0][4] +
            s_red[0][5] + s_red[0][6] + s_red[0][7];
        const float sum_mse = (need_mse && a.q_scalar_mask == nullptr)
            ? static_cast<float>(a.total_cands)
            : (s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + s_red[1][4] + s_red[1][5] +
               s_red[1][6] + s_red[1][7]);
        const float sum_opp = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3] + s_red[2][4] +
            s_red[2][5] + s_red[2][6] + s_red[2][7];
        if (gridDim.x == 1U) {
            a.scales_out3[0] =
                (need_ce && sum_ce > 0.0F) ? (a.ce_weight / fmaxf(sum_ce, 1.0F)) : 0.0F;
            a.scales_out3[1] =
                (need_mse && sum_mse > 0.0F) ? (a.mse_weight / fmaxf(sum_mse, 1.0F)) : 0.0F;
            a.scales_out3[2] =
                (need_opp && sum_opp > 0.0F) ? (a.opp_ce_weight / fmaxf(sum_opp, 1.0F)) : 0.0F;
        } else {
            if (need_ce && sum_ce > 0.0F) {
                atomicAdd(a.scales_out3 + 0, sum_ce);
            }
            if (need_mse && a.q_scalar_mask != nullptr && sum_mse > 0.0F) {
                atomicAdd(a.scales_out3 + 1, sum_mse);
            }
            if (need_opp && sum_opp > 0.0F) {
                atomicAdd(a.scales_out3 + 2, sum_opp);
            }
        }
    }
}

__global__ void __launch_bounds__(32, 1) v72_dist_q_finalize_scales_kernel(
    DistQActiveScalesArgs a
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const bool need_ce = (a.q_rk4_soft_tgt != nullptr && a.ce_weight > 0.0F);
    const bool need_mse = (a.mse_weight > 0.0F);
    const bool need_opp = (a.q_rk4_opp_soft_tgt != nullptr && a.opp_ce_weight > 0.0F);
    const float sum_ce = a.scales_out3[0];
    const float sum_mse = (need_mse && a.q_scalar_mask == nullptr)
        ? static_cast<float>(a.total_cands)
        : a.scales_out3[1];
    const float sum_opp = a.scales_out3[2];
    a.scales_out3[0] = (need_ce && sum_ce > 0.0F) ? (a.ce_weight / fmaxf(sum_ce, 1.0F)) : 0.0F;
    a.scales_out3[1] = (need_mse && sum_mse > 0.0F) ? (a.mse_weight / fmaxf(sum_mse, 1.0F)) : 0.0F;
    a.scales_out3[2] =
        (need_opp && sum_opp > 0.0F) ? (a.opp_ce_weight / fmaxf(sum_opp, 1.0F)) : 0.0F;
}

__device__ __forceinline__ void dist_q_rank4_eval_cand(
    const DistQRank4BwdArgs& a,
    int c,
    const V72PayoffVec& pv,
    float eff_ce_scale,
    float eff_mse_scale,
    float& ce_acc,
    float& mse_acc
) noexcept {
    const float* z = a.q_rk4_logits + static_cast<Sz>(c) * 4U;
    const float z0 = z[0];
    const float z1 = z[1];
    const float z2 = z[2];
    const float z3 = z[3];
    const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
    const float e0 = expf(z0 - mx);
    const float e1 = expf(z1 - mx);
    const float e2 = expf(z2 - mx);
    const float e3 = expf(z3 - mx);
    const float lse = mx + logf(fmaxf(e0 + e1 + e2 + e3, 1.0e-30F));
    const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    const float p0 = e0 * inv;
    const float p1 = e1 * inv;
    const float p2 = e2 * inv;
    const float p3 = e3 * inv;

    float g0 = 0.0F;
    float g1 = 0.0F;
    float g2 = 0.0F;
    float g3 = 0.0F;

    if (a.q_rk4_soft_tgt != nullptr && eff_ce_scale > 0.0F) {
        const float m = (a.q_rk4_mask != nullptr) ? a.q_rk4_mask[c] : 1.0F;
        if (m > 0.0F) {
            const float* y = a.q_rk4_soft_tgt + static_cast<Sz>(c) * 4U;
            const float ysum = y[0] + y[1] + y[2] + y[3];
            if (ysum > 0.5F) {
                const float w = eff_ce_scale * m;
                const float ce =
                    -(y[0] * (z0 - lse) + y[1] * (z1 - lse) + y[2] * (z2 - lse) +
                      y[3] * (z3 - lse));
                ce_acc += w * ce;
                g0 += w * (p0 - y[0]);
                g1 += w * (p1 - y[1]);
                g2 += w * (p2 - y[2]);
                g3 += w * (p3 - y[3]);
            }
        }
    }

    const float u0 = pv.u[0];
    const float u1 = pv.u[1];
    const float u2 = pv.u[2];
    const float u3 = pv.u[3];
    const float u_min = fminf(fminf(u0, u1), fminf(u2, u3));
    const float u_max = fmaxf(fmaxf(u0, u1), fmaxf(u2, u3));

    float dq_u = 0.0F;
    const float q_u = p0 * u0 + p1 * u1 + p2 * u2 + p3 * u3;
    if (a.q_scalar_tgt != nullptr && eff_mse_scale > 0.0F) {
        const float m = (a.q_scalar_mask != nullptr) ? a.q_scalar_mask[c] : 1.0F;
        if (m > 0.0F) {
            const float tgt_c = fminf(fmaxf(a.q_scalar_tgt[c], u_min), u_max);
            const float diff = q_u - tgt_c;
            const float adiff = fabsf(diff);
            if (a.huber_delta > 0.0F && adiff > a.huber_delta) {
                mse_acc += eff_mse_scale * m * a.huber_delta * (adiff - 0.5F * a.huber_delta);
                dq_u += eff_mse_scale * m * copysignf(a.huber_delta, diff);
            } else {
                mse_acc += 0.5F * eff_mse_scale * m * diff * diff;
                dq_u += eff_mse_scale * m * diff;
            }
        }
    }
    if (a.q_pair_grad_in != nullptr) {
        dq_u += a.q_pair_grad_in[c];
    }
    if (dq_u != 0.0F) {
        if (a.fix_qmse_jacobian) {
            // 2C safe_clamped_st: gate kEta = 0 when pushing past a saturated extreme vertex
            // so logits stay bounded while retaining 100% saddle escape.
            const bool sat_out =
                (dq_u < 0.0F && q_u >= u_max - 1.0e-4F) || (dq_u > 0.0F && q_u <= u_min + 1.0e-4F);
            const float kEta = sat_out ? 0.0F : 0.25F;
            const float kKeep = 1.0F - kEta;
            const float u_bar = 0.25F * (u0 + u1 + u2 + u3);
            g0 += dq_u * (kKeep * p0 * (u0 - q_u) + (0.25F * kEta) * (u0 - u_bar));
            g1 += dq_u * (kKeep * p1 * (u1 - q_u) + (0.25F * kEta) * (u1 - u_bar));
            g2 += dq_u * (kKeep * p2 * (u2 - q_u) + (0.25F * kEta) * (u2 - u_bar));
            g3 += dq_u * (kKeep * p3 * (u3 - q_u) + (0.25F * kEta) * (u3 - u_bar));
        } else {
            g0 += dq_u * p0 * (u0 - q_u);
            g1 += dq_u * p1 * (u1 - q_u);
            g2 += dq_u * p2 * (u2 - q_u);
            g3 += dq_u * p3 * (u3 - q_u);
        }
    }

    float* dst = a.d_q_rk4_out + static_cast<Sz>(c) * 4U;
    dst[0] = g0;
    dst[1] = g1;
    dst[2] = g2;
    dst[3] = g3;
}

__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_loss_bwd_kernel(DistQRank4BwdArgs a) {
    const float eff_ce_scale =
        (a.active_scales_dev != nullptr) ? a.active_scales_dev[0] : a.ce_scale;
    const float eff_mse_scale =
        (a.active_scales_dev != nullptr) ? a.active_scales_dev[1] : a.mse_scale;
    float ce_acc = 0.0F;
    float mse_acc = 0.0F;
    if (a.lane_lambda_opt != nullptr) {
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int b = static_cast<int>(blockIdx.x) * 8 + warp;
        if (b < a.batch) {
            const int lc = static_cast<int>(a.legal_count[b]);
            if (lc > 0) {
                const int off = static_cast<int>(a.offsets[b]);
                const V72PayoffVec pv = dev_payoff_vec_bwd(a.u_mode, a.lane_lambda_opt[b]);
                for (int k = lane; k < lc; k += 32) {
                    dist_q_rank4_eval_cand(
                        a,
                        off + k,
                        pv,
                        eff_ce_scale,
                        eff_mse_scale,
                        ce_acc,
                        mse_acc
                    );
                }
            }
        }
    } else {
        const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        if (c < a.total_cands) {
            dist_q_rank4_eval_cand(a, c, a.payoff, eff_ce_scale, eff_mse_scale, ce_acc, mse_acc);
        }
    }
    if (a.loss_out != nullptr || a.ce_loss_out != nullptr || a.mse_loss_out != nullptr) {
        __shared__ float s_red[2][8];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ce_acc += __shfl_down_sync(0xFFFFFFFFU, ce_acc, off);
            mse_acc += __shfl_down_sync(0xFFFFFFFFU, mse_acc, off);
        }
        const int tid = static_cast<int>(threadIdx.x);
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            s_red[0][w] = ce_acc;
            s_red[1][w] = mse_acc;
        }
        __syncthreads();
        if (tid == 0) {
            const float tot_ce = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
            const float tot_mse = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] +
                s_red[1][4] + s_red[1][5] + s_red[1][6] + s_red[1][7];
            const float tot = tot_ce + tot_mse;
            if (tot != 0.0F && a.loss_out != nullptr) {
                atomicAdd(a.loss_out, tot);
            }
            if (tot_ce != 0.0F && a.ce_loss_out != nullptr) {
                atomicAdd(a.ce_loss_out, tot_ce);
            }
            if (tot_mse != 0.0F && a.mse_loss_out != nullptr) {
                atomicAdd(a.mse_loss_out, tot_mse);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_opp_ce_bwd_kernel(
    DistQRank4OppBwdArgs a
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= a.total_cands) {
        return;
    }
    const float eff_ce_scale =
        (a.active_scales_dev != nullptr) ? a.active_scales_dev[2] : a.ce_scale;
    const float m = (a.q_rk4_opp_mask != nullptr) ? a.q_rk4_opp_mask[c] : 1.0F;
    float* dst = a.d_q_rk4_opp_out + static_cast<Sz>(c) * 12U;
    if (m <= 0.0F || eff_ce_scale <= 0.0F || a.q_rk4_opp_soft_tgt == nullptr) {
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            dst[k] = 0.0F;
        }
        return;
    }
    const float w = eff_ce_scale * m;
    const float* zbase = a.q_rk4_opp_logits + static_cast<Sz>(c) * 12U;
    const float* ybase = a.q_rk4_opp_soft_tgt + static_cast<Sz>(c) * 12U;
#pragma unroll
    for (int opp = 0; opp < 3; ++opp) {
        const float* y = ybase + opp * 4;
        float* g = dst + opp * 4;
        const float ysum = y[0] + y[1] + y[2] + y[3];
        if (ysum <= 0.5F) {
            g[0] = 0.0F;
            g[1] = 0.0F;
            g[2] = 0.0F;
            g[3] = 0.0F;
            continue;
        }
        const float* z = zbase + opp * 4;
        const float z0 = z[0];
        const float z1 = z[1];
        const float z2 = z[2];
        const float z3 = z[3];
        const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
        const float e0 = expf(z0 - mx);
        const float e1 = expf(z1 - mx);
        const float e2 = expf(z2 - mx);
        const float e3 = expf(z3 - mx);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        g[0] = w * (e0 * inv - y[0]);
        g[1] = w * (e1 * inv - y[1]);
        g[2] = w * (e2 * inv - y[2]);
        g[3] = w * (e3 * inv - y[3]);
    }
}

}  // namespace hydra3::v72
