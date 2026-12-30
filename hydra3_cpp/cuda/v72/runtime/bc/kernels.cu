#include "v72_bc_detail.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(256, 4) v72_bc_match_chosen_kernel(V72BcMatchArgs a) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= a.batch) {
        return;
    }
    const std::uint8_t want_aid = a.chosen_action_id[b];
    std::uint8_t found = 255U;
    if (want_aid < static_cast<std::uint8_t>(kMaxActV71)) {
        const U32 off = a.offsets[b];
        const int cnt = static_cast<int>(a.lc[b]);
        for (int k = 0; k < cnt; ++k) {
            const Sz row = (static_cast<Sz>(off) + static_cast<Sz>(k)) * 16U;
            if (static_cast<int>(a.desc_compact[row]) == static_cast<int>(want_aid)) {
                found = static_cast<std::uint8_t>(k);
                break;
            }
        }
        if (found == 255U && a.mismatch_count != nullptr) {
            atomicAdd(a.mismatch_count, 1U);
        }
    }
    a.chosen_idx_out[b] = found;

    const bool keep_val = (want_aid < static_cast<std::uint8_t>(kMaxActV71)) &&
        (a.critic_keep == nullptr || a.critic_keep[b] != 0U);
    if (a.rank4_rel_out != nullptr && a.term_ranks4_abs != nullptr && a.actor_seat != nullptr) {
        const int seat = static_cast<int>(a.actor_seat[b]) & 3;
        const Sz base = static_cast<Sz>(b) * 4U;
#pragma unroll
        for (int r_rel = 0; r_rel < 4; ++r_rel) {
            const int abs_s = (seat + r_rel) & 3;
            a.rank4_rel_out[base + static_cast<Sz>(r_rel)] = keep_val
                ? a.term_ranks4_abs[base + static_cast<Sz>(abs_s)]
                : static_cast<std::uint8_t>(255U);
        }
    }
    if (a.hlgauss_mask_out != nullptr) {
        a.hlgauss_mask_out[b] = keep_val ? 1.0F : 0.0F;
    }
}

__global__ void __launch_bounds__(kCeThreads, 4) v72_bc_ce_loss_bwd_kernel(V72BcCeArgs a) {
    __shared__ float s_aw[kCeWarps];
    __shared__ float s_inv_aw;
    __shared__ float s_red[kCeWarps][6];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Pass 1: exact active actor-weight sum across all B lanes (zero host sync).
    float loc_aw = 0.0F;
    for (int i = tid; i < a.batch; i += kCeThreads) {
        const int cnt = static_cast<int>(a.lc[i]);
        const int ch = static_cast<int>(a.chosen_idx[i]);
        const int fr = (a.forced != nullptr) ? static_cast<int>(a.forced[i]) : 0;
        const float aw = (a.actor_weight != nullptr) ? fmaxf(a.actor_weight[i], 0.0F) : 1.0F;
        const U64 end = static_cast<U64>(a.offsets[i]) + static_cast<U64>(cnt);
        if (cnt > 1 && fr == 0 && ch < cnt && aw > 0.0F && end <= static_cast<U64>(a.cand_cap)) {
            loc_aw += aw;
        }
    }
    loc_aw = bc_warp_sum_f32(loc_aw);
    if (lane == 0) {
        s_aw[warp] = loc_aw;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float tot_aw = 0.0F;
#pragma unroll
        for (int w = 0; w < kCeWarps; ++w) {
            tot_aw += s_aw[w];
        }
        s_inv_aw = (tot_aw > 0.0F) ? (a.grad_scale / tot_aw) : 0.0F;
        if (blockIdx.x == 0U && a.stats_out7 != nullptr && tot_aw > 0.0F) {
            atomicAdd(&a.stats_out7[4], tot_aw);
        }
    }
    __syncthreads();

    // Pass 2: warp-cooperative softmax CE, win-masked label smoothing, top-1/top-3, and entropy.
    const float inv_aw = s_inv_aw;
    float a_ce = 0.0F;
    float a_top1 = 0.0F;
    float a_top3 = 0.0F;
    float a_ent = 0.0F;
    float a_cnt = 0.0F;
    float a_smooth_ce = 0.0F;

    const int stride = static_cast<int>(gridDim.x) * kCeWarps;
    for (int b = static_cast<int>(blockIdx.x) * kCeWarps + warp; b < a.batch; b += stride) {
        const int cnt = static_cast<int>(a.lc[b]);
        const U32 off = a.offsets[b];
        if (cnt <= 0 ||
            static_cast<U64>(off) + static_cast<U64>(cnt) > static_cast<U64>(a.cand_cap)) {
            continue;
        }
        const int ch = static_cast<int>(a.chosen_idx[b]);
        const int fr = (a.forced != nullptr) ? static_cast<int>(a.forced[b]) : 0;
        const float aw = (a.actor_weight != nullptr) ? fmaxf(a.actor_weight[b], 0.0F) : 1.0F;
        if (!(cnt > 1 && fr == 0 && ch < cnt && aw > 0.0F)) {
            if (a.d_logits_out != nullptr) {
                for (int k = lane; k < cnt; k += 32) {
                    a.d_logits_out[off + static_cast<U32>(k)] = 0.0F;
                }
            }
            continue;
        }

        float mx = -INFINITY;
        float zcl = 0.0F;
        bool local_win = false;
        for (int k = lane; k < cnt; k += 32) {
            const U32 idx = off + static_cast<U32>(k);
            const float z = a.logits[idx];
            mx = fmaxf(mx, z);
            if (k == ch) {
                zcl = z;
            }
            if (a.desc_compact != nullptr) {
                const int kd = static_cast<int>(a.desc_compact[static_cast<Sz>(idx) * 16U + 1U]);
                if (kd == 9 || kd == 10) {
                    local_win = true;
                }
            }
        }
        mx = bc_warp_max_f32(mx);
        const float z_ch = __shfl_sync(kFullMask, zcl, ch & 31);
        const bool has_win = (__any_sync(kFullMask, local_win) != 0);

        float se = 0.0F;
        float sedz = 0.0F;
        float sum_dz = 0.0F;
        int better = 0;
        for (int k = lane; k < cnt; k += 32) {
            const float z = a.logits[off + static_cast<U32>(k)];
            const float dz = z - mx;
            const float ex = expf(dz);
            se += ex;
            sedz += (ex > 0.0F) ? (ex * dz) : 0.0F;
            sum_dz += dz;
            if (k != ch && (z > z_ch || (z == z_ch && k < ch))) {
                ++better;
            }
        }
        se = fmaxf(bc_warp_sum_f32(se), 1.0e-30F);
        sedz = bc_warp_sum_f32(sedz);
        sum_dz = bc_warp_sum_f32(sum_dz);
        better = bc_warp_sum_i32(better);

        const float inv_se = 1.0F / se;
        const float lse_o = logf(se);
        const float eps = (a.label_smoothing > 0.0F && cnt > 2 && !has_win)
            ? fminf(a.label_smoothing, 1.0F)
            : 0.0F;
        const float eu = eps / static_cast<float>(cnt);

        if (lane == 0) {
            const float dz_ch = z_ch - mx;
            a_ce += aw * (lse_o - dz_ch);
            a_top1 += (better == 0) ? aw : 0.0F;
            a_top3 += (better < 3) ? aw : 0.0F;
            a_ent += aw * (lse_o - sedz * inv_se);
            a_cnt += 1.0F;
            a_smooth_ce += aw * (lse_o - (1.0F - eps) * dz_ch - eu * sum_dz);
        }
        if (a.d_logits_out != nullptr) {
            const float gsc = aw * inv_aw;
            for (int k = lane; k < cnt; k += 32) {
                const U32 idx = off + static_cast<U32>(k);
                const float pk = expf(a.logits[idx] - mx) * inv_se;
                const float qk = ((k == ch) ? (1.0F - eps) : 0.0F) + eu;
                a.d_logits_out[idx] = gsc * (pk - qk);
            }
        }
    }

    if (a.stats_out7 == nullptr) {
        return;
    }
    if (lane == 0) {
        s_red[warp][0] = a_ce;
        s_red[warp][1] = a_top1;
        s_red[warp][2] = a_top3;
        s_red[warp][3] = a_ent;
        s_red[warp][4] = a_cnt;
        s_red[warp][5] = a_smooth_ce;
    }
    __syncthreads();
    if (warp == 0 && lane < 6) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < kCeWarps; ++w) {
            tot += s_red[w][lane];
        }
        if (tot != 0.0F) {
            const int dst_slot = (lane < 4) ? lane : (lane + 1);
            atomicAdd(&a.stats_out7[dst_slot], tot);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_bc_scatter_q_targets_kernel(V72BcQScatterArgs a) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= a.batch) {
        return;
    }
    const U32 off = a.offsets[b];
    const int cnt = static_cast<int>(a.lc[b]);
    for (int k = 0; k < cnt; ++k) {
        const U32 idx = off + static_cast<U32>(k);
        if (a.q_rank4_mask != nullptr) {
            a.q_rank4_mask[idx] = 0.0F;
        }
        if (a.q_mask != nullptr) {
            a.q_mask[idx] = 0.0F;
        }
        if (a.q_rank4_opp_mask != nullptr) {
            a.q_rank4_opp_mask[idx] = 0.0F;
        }
        if (a.cand_target_mask_out != nullptr) {
            a.cand_target_mask_out[idx] = 0.0F;
        }
    }

    const int ch = static_cast<int>(a.chosen_idx[b]);
    if (ch < 0 || ch >= cnt || ch == 255) {
        return;
    }
    const bool keep = (a.critic_keep == nullptr || a.critic_keep[b] != 0U);
    if (!keep) {
        return;
    }

    const U32 c = off + static_cast<U32>(ch);
    const Sz rbase = static_cast<Sz>(b) * 4U;
    const int hero_rk = static_cast<int>(a.rank4_rel[rbase]);
    if (hero_rk >= 0 && hero_rk < 4) {
        if (a.q_rank4_soft_targets != nullptr && a.q_rank4_mask != nullptr) {
            float* dst4 = a.q_rank4_soft_targets + static_cast<Sz>(c) * 4U;
            dst4[0] = (hero_rk == 0) ? 1.0F : 0.0F;
            dst4[1] = (hero_rk == 1) ? 1.0F : 0.0F;
            dst4[2] = (hero_rk == 2) ? 1.0F : 0.0F;
            dst4[3] = (hero_rk == 3) ? 1.0F : 0.0F;
            a.q_rank4_mask[c] = 1.0F;
        }
        if (a.q_targets != nullptr && a.q_mask != nullptr) {
            const float u_val = (hero_rk == 0) ? a.payoff.u[0]
                : (hero_rk == 1)               ? a.payoff.u[1]
                : (hero_rk == 2)               ? a.payoff.u[2]
                                               : a.payoff.u[3];
            a.q_targets[c] = u_val;
            a.q_mask[c] = 1.0F;
        }
    }
    if (a.q_rank4_opp_soft_targets != nullptr && a.q_rank4_opp_mask != nullptr) {
        float* dst12 = a.q_rank4_opp_soft_targets + static_cast<Sz>(c) * 12U;
        bool any_opp = false;
#pragma unroll
        for (int opp = 0; opp < 3; ++opp) {
            const int ork = static_cast<int>(a.rank4_rel[rbase + static_cast<Sz>(opp + 1)]);
            if (ork >= 0 && ork < 4) {
                any_opp = true;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                dst12[opp * 4 + r] = (ork == r) ? 1.0F : 0.0F;
            }
        }
        a.q_rank4_opp_mask[c] = any_opp ? 1.0F : 0.0F;
    }
    if (a.cand_target_out != nullptr && a.cand_target_mask_out != nullptr &&
        a.kyoku_delta_pts != nullptr) {
        const float h = a.kyoku_delta_pts[b];
        float* dst = a.cand_target_out + static_cast<Sz>(c) * static_cast<Sz>(kV73CandTargetDim);
        dst[0] = (h >= 1000.0F) ? 1.0F : 0.0F;
        dst[1] = (h >= 3900.0F) ? 1.0F : 0.0F;
        dst[2] = (h <= -2000.0F) ? 1.0F : 0.0F;
        dst[3] = fminf(3.0F, fmaxf(-3.0F, h * (1.0F / 8000.0F)));
        a.cand_target_mask_out[c] = 1.0F;
    }
}

void launch_match_chosen_impl(const V72BcMatchArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.batch + 255) / 256);
    v72_bc_match_chosen_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "v72_bc_match_chosen");
}

void launch_ce_loss_bwd_impl(const V72BcCeArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    const unsigned int need = static_cast<unsigned int>((a.batch + kCeWarps - 1) / kCeWarps);
    const unsigned int grid = (need < kCeMaxCtas) ? need : kCeMaxCtas;
    v72_bc_ce_loss_bwd_kernel<<<grid, kCeThreads, 0U, stream>>>(a);
    ck(cudaGetLastError(), "v72_bc_ce_loss_bwd");
}

void launch_scatter_q_targets_impl(const V72BcQScatterArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.batch + 255) / 256);
    v72_bc_scatter_q_targets_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "v72_bc_scatter_q_targets");
}

#ifdef HYDRA3_HAS_BC_RUST

__global__ void __launch_bounds__(256, 4) v72_bc_unpack_b2_kernel(V72BcUnpackB2Args a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(a.batch) * 102U;
    if (idx >= total) {
        return;
    }
    const Sz b = idx / 102U;
    if (a.chosen_action_id != nullptr &&
        a.chosen_action_id[b] >= static_cast<std::uint8_t>(kMaxActV71)) {
        a.b2_wait_out[idx] = -1.0F;
        a.b2_danger_out[idx] = -1.0F;
        return;
    }
    const Sz go = idx / 34U;
    const unsigned int f = static_cast<unsigned int>(idx - go * 34U);
    a.b2_wait_out[idx] = (((a.b2_wait_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
    a.b2_danger_out[idx] = (((a.b2_danger_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
}

__global__ void __launch_bounds__(256, 4) v72_bc_mask_padded_aux_kernel(V72BcMaskPadArgs a) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= a.batch || a.chosen_action_id[b] < static_cast<std::uint8_t>(kMaxActV71)) {
        return;
    }
    const Sz bu = static_cast<Sz>(b);
    if (a.b1_rows != nullptr) {
        for (int k = 0; k < 4; ++k) {
            a.b1_rows[bu * 4U + static_cast<Sz>(k)] = 0.0F;
        }
    }
    if (a.b1_cols != nullptr) {
        for (int k = 0; k < 37; ++k) {
            a.b1_cols[bu * 37U + static_cast<Sz>(k)] = 0.0F;
        }
    }
    if (a.b1_counts != nullptr) {
        for (int k = 0; k < 148; ++k) {
            a.b1_counts[bu * 148U + static_cast<Sz>(k)] = 0.0F;
        }
    }
    if (a.reading_opp != nullptr) {
        for (int k = 0; k < 24; ++k) {
            a.reading_opp[bu * 24U + static_cast<Sz>(k)] = -1.0F;
        }
    }
    if (a.reading_tile != nullptr) {
        for (int k = 0; k < 102; ++k) {
            a.reading_tile[bu * 102U + static_cast<Sz>(k)] = -1.0F;
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_bc_critic_eval_metrics_kernel(V72BcCriticEvalArgs a) {
    __shared__ float s_red[8][4];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stride = static_cast<int>(gridDim.x) * 256;

    float q_ce = 0.0F;
    float q_cnt = 0.0F;
    float v_ce = 0.0F;
    float v_cnt = 0.0F;

    for (int b = static_cast<int>(blockIdx.x) * 256 + tid; b < a.batch; b += stride) {
        const Sz rbase = static_cast<Sz>(b) * 4U;
        if (a.q_rank4_logits != nullptr) {
            const int ch = static_cast<int>(a.chosen_idx[b]);
            const int cnt = static_cast<int>(a.lc[b]);
            const bool keep = (a.critic_keep == nullptr || a.critic_keep[b] != 0U);
            const int hero_rk = static_cast<int>(a.rank4_rel[rbase]);
            if (keep && ch >= 0 && ch < cnt && ch != 255 && hero_rk >= 0 && hero_rk < 4) {
                const U32 c = a.offsets[b] + static_cast<U32>(ch);
                q_ce += ce4_hard(a.q_rank4_logits + static_cast<Sz>(c) * 4U, hero_rk);
                q_cnt += 1.0F;
            }
        }
        if (a.rank4_logits != nullptr) {
            const float* vb = a.rank4_logits + static_cast<Sz>(b) * 16U;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int rk = static_cast<int>(a.rank4_rel[rbase + static_cast<Sz>(s)]);
                if (rk >= 0 && rk < 4) {
                    v_ce += ce4_hard(vb + s * 4, rk);
                    v_cnt += 1.0F;
                }
            }
        }
    }

    q_ce = bc_warp_sum_f32(q_ce);
    q_cnt = bc_warp_sum_f32(q_cnt);
    v_ce = bc_warp_sum_f32(v_ce);
    v_cnt = bc_warp_sum_f32(v_cnt);
    if (lane == 0) {
        s_red[warp][0] = q_ce;
        s_red[warp][1] = q_cnt;
        s_red[warp][2] = v_ce;
        s_red[warp][3] = v_cnt;
    }
    __syncthreads();
    if (warp == 0 && lane < 4) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_red[w][lane];
        }
        if (tot != 0.0F) {
            atomicAdd(&a.stats_out4[lane], tot);
        }
    }
}

#endif

}  // namespace hydra3::v72
