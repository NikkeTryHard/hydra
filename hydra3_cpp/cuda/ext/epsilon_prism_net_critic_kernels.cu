#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "ext/epsilon_prism_net_internal.cuh"

namespace hydra3::ext::epsilon_detail {
namespace {

__device__ __forceinline__ float silu_f32(float x) noexcept {
    return x / (1.0F + __expf(-x));
}

__global__ void __launch_bounds__(256, 4) eps_gather_tile_state_kernel(GatherTileStateArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= a.T_tot)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const i32* tc = a.trans_cat + static_cast<Sz>(t) * kTransCatW;
    const int tid = (tc[3] > 0) ? tc[3] : tc[1];  // CALL_DISCARD else MAIN_TILE (0..34)
    float v = 0.0F;
    if (tid > 0 && tid <= 34) {
        const int b = a.trans_batch[t];
        v = a.states
                [(static_cast<Sz>(b) * kFixed + static_cast<Sz>(4 + tid)) * kHidden +
                 static_cast<Sz>(c)];
    }
    const Sz idx = static_cast<Sz>(t) * kHidden + static_cast<Sz>(c);
    if (a.out_f32 != nullptr)
        a.out_f32[idx] = v;
    if (a.out_bf16 != nullptr)
        a.out_bf16[idx] = __float2bfloat16(v);
}

// 1 block (128 threads = 8 heads x 16 dim) per transition -> Flash cross-attention over 39 fixed!
__global__ void __launch_bounds__(128, 6) eps_cand_cross_attn_kernel(CandCrossAttnArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= a.T_tot)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const int b = a.trans_batch[t];

    const float qb = a.q_bias[tid];
    const float kb = a.kv_bias[tid];
    const float vb = a.kv_bias[128 + tid];
    const float qv = a.q_cand[static_cast<Sz>(t) * kAttnDim + static_cast<Sz>(tid)] + qb;

    const i32* tcodes = a.trans_code + static_cast<Sz>(t) * kFixed;
    float m_max = -1.0e30F;
    float l_sum = 0.0F;
    float acc_v = 0.0F;

    for (int k = 0; k < kFixed; ++k) {
        const Sz kv_base = (static_cast<Sz>(b) * kFixed + static_cast<Sz>(k)) * 256U;
        const int code = tcodes[k];
        const float kv = a.kv_fixed[kv_base + static_cast<Sz>(tid)] + kb +
            a.code_key[static_cast<Sz>(code) * kAttnDim + static_cast<Sz>(tid)];
        const float vv = a.kv_fixed[kv_base + 128U + static_cast<Sz>(tid)] + vb +
            a.code_val[static_cast<Sz>(code) * kAttnDim + static_cast<Sz>(tid)];
        float dot = qv * kv;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, off);
        }
        const float logit = dot * 0.25F;
        const float new_m = fmaxf(m_max, logit);
        const float alpha = __expf(m_max - new_m);
        const float p = __expf(logit - new_m);
        l_sum = fmaf(l_sum, alpha, p);
        acc_v = fmaf(acc_v, alpha, p * vv);
        m_max = new_m;
    }

    const float out = (l_sum > 0.0F) ? (acc_v / l_sum) : 0.0F;
    const Sz dst = static_cast<Sz>(t) * kAttnDim + static_cast<Sz>(tid);
    if (a.out_f32 != nullptr)
        a.out_f32[dst] = out;
    if (a.out_bf16 != nullptr)
        a.out_bf16[dst] = __float2bfloat16(out);
}

__global__ void __launch_bounds__(256, 4) eps_discard_value_kernel(DiscardValArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= a.T_tot)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const float u = a.u_hid[static_cast<Sz>(t) * kHidden + static_cast<Sz>(c)] + a.u_bias[c];
    float prod = silu_f32(u) * a.dv_out[c];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_xor_sync(0xFFFFFFFFU, prod, off);
    }
    __shared__ float s_w[8];
    if ((c & 31) == 0)
        s_w[c >> 5] = prod;
    __syncthreads();
    if (c == 0) {
        float val = 0.0F;
        for (int w = 0; w < 8; ++w)
            val += s_w[w];
        const float* ex = a.disc_exact + static_cast<Sz>(t) * 8U;
        for (int i = 0; i < 8; ++i)
            val += ex[i] * a.dv_exact[i];
        a.B_out[t] = val;
    }
}

// 1 block (256 threads) per active lane b -> builds [RMSNorm(chosen), RMSNorm(base), states[b,0]]!
__global__ void __launch_bounds__(256, 4) eps_prep_gates_kernel(PrepGatesArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.B)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const int toff = a.trans_off[b];
    const int aoff = a.act_off[b];
    const int acnt = a.act_cnt[b];
    if (acnt <= 0)
        return;

    __shared__ float s_bar[kHidden];
    __shared__ float s_w[8];
    __shared__ float s_inv;

    // 1. Compute `bar`: softmax(B / 0.01) over unique representative DISCARD (role == 0) transitions!
    float bar_v = 0.0F;
    {
        float max_b = -1.0e30F;
        int n_disc = 0;
        for (int ai = 0; ai < acnt; ++ai) {
            const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
            if (col[3] == 0 && col[5] == ai) {
                const float bv = a.B_val[toff + col[1]];
                if (bv > max_b)
                    max_b = bv;
                ++n_disc;
            }
        }
        if (n_disc == 1) {
            for (int ai = 0; ai < acnt; ++ai) {
                const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
                if (col[3] == 0 && col[5] == ai) {
                    bar_v = a.z_fp32[static_cast<Sz>(toff + col[1]) * kHidden + static_cast<Sz>(c)];
                    break;
                }
            }
        } else if (n_disc > 1) {
            float sum_w = 0.0F;
            float num = 0.0F;
            for (int ai = 0; ai < acnt; ++ai) {
                const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
                if (col[3] == 0 && col[5] == ai) {
                    const float w = expf((a.B_val[toff + col[1]] - max_b) * 100.0F);
                    sum_w += w;
                    num +=
                        w * a.z_fp32[static_cast<Sz>(toff + col[1]) * kHidden + static_cast<Sz>(c)];
                }
            }
            bar_v = (sum_w > 0.0F) ? (num / sum_w) : 0.0F;
        }
    }
    s_bar[c] = bar_v;
    __syncthreads();

    auto rms_norm_val = [&](float v) -> float {
        float sq = v * v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
        if ((c & 31) == 0)
            s_w[c >> 5] = sq;
        __syncthreads();
        if (c == 0) {
            float tot = 0.0F;
            for (int w = 0; w < 8; ++w)
                tot += s_w[w];
            s_inv = rsqrtf(tot * (1.0F / 256.0F) + 1.0e-5F);
        }
        __syncthreads();
        const float y = v * s_inv * a.gate_norm[c];
        return y;
    };

    const float bar_norm = rms_norm_val(s_bar[c]);
    const float st0 = a.states[(static_cast<Sz>(b) * kFixed) * kHidden + static_cast<Sz>(c)];

    for (int ai = 0; ai < acnt; ++ai) {
        const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
        const int role = col[3];
        if (role < 1 || role > 6) {
            // Zero skipped rows so downstream GEMM over all A_tot rows never reads stale/uninit
            // VRAM (initcheck clean).
            const Sz row = static_cast<Sz>(aoff + ai) * 768U;
            if (a.g_in_bf16 != nullptr) {
                const Bf16 z = __float2bfloat16(0.0F);
                a.g_in_bf16[row + static_cast<Sz>(c)] = z;
                a.g_in_bf16[row + 256U + static_cast<Sz>(c)] = z;
                a.g_in_bf16[row + 512U + static_cast<Sz>(c)] = z;
            } else {
                a.g_in_f32[row + static_cast<Sz>(c)] = 0.0F;
                a.g_in_f32[row + 256U + static_cast<Sz>(c)] = 0.0F;
                a.g_in_f32[row + 512U + static_cast<Sz>(c)] = 0.0F;
            }
            continue;
        }
        const int rep = col[5];
        const i32* rcol = a.action_col + static_cast<Sz>(aoff + rep) * 6U;
        const int first_t = toff + rcol[1];
        const int cnt_t = rcol[2];

        // chosen[ai]: temperature-0.01 softmax pool over [first_t, first_t + cnt_t)
        float chosen_v = 0.0F;
        if (cnt_t == 1) {
            chosen_v = a.z_fp32[static_cast<Sz>(first_t) * kHidden + static_cast<Sz>(c)];
        } else if (cnt_t > 1) {
            float mb = -1.0e30F;
            for (int k = 0; k < cnt_t; ++k) {
                const float bv = a.B_val[first_t + k];
                if (bv > mb)
                    mb = bv;
            }
            float sw = 0.0F, num = 0.0F;
            for (int k = 0; k < cnt_t; ++k) {
                const float w = expf((a.B_val[first_t + k] - mb) * 100.0F);
                sw += w;
                num += w * a.z_fp32[static_cast<Sz>(first_t + k) * kHidden + static_cast<Sz>(c)];
            }
            chosen_v = (sw > 0.0F) ? (num / sw) : 0.0F;
        }
        const float ch_norm = rms_norm_val(chosen_v);

        float b_norm = bar_norm;
        if (role == 1 || role == 2 || role == 5) {
            const int base_ai = col[4];
            float bv = 0.0F;
            if (base_ai >= 0 && base_ai < acnt) {
                const int base_rep = a.action_col[static_cast<Sz>(aoff + base_ai) * 6U + 5U];
                const int base_t = toff + a.action_col[static_cast<Sz>(aoff + base_rep) * 6U + 1U];
                bv = a.z_fp32[static_cast<Sz>(base_t) * kHidden + static_cast<Sz>(c)];
            }
            b_norm = rms_norm_val(bv);
        }

        const Sz row = static_cast<Sz>(aoff + ai) * 768U;
        if (a.g_in_bf16 != nullptr) {
            a.g_in_bf16[row + static_cast<Sz>(c)] = __float2bfloat16(ch_norm);
            a.g_in_bf16[row + 256U + static_cast<Sz>(c)] = __float2bfloat16(b_norm);
            a.g_in_bf16[row + 512U + static_cast<Sz>(c)] = __float2bfloat16(st0);
        } else {
            a.g_in_f32[row + static_cast<Sz>(c)] = ch_norm;
            a.g_in_f32[row + 256U + static_cast<Sz>(c)] = b_norm;
            a.g_in_f32[row + 512U + static_cast<Sz>(c)] = st0;
        }
    }
}

__global__ void __launch_bounds__(256, 4) eps_gate_delta_kernel(GateDeltaArgs a) {
    const int ai = static_cast<int>(blockIdx.x);
    if (ai >= a.A_tot)
        return;
    const int role = a.action_col[static_cast<Sz>(ai) * 6U + 3U];
    if (role < 1 || role > 6)
        return;
    const int kind = role - 1;
    const int c = static_cast<int>(threadIdx.x);

    float u = a.g_hid[static_cast<Sz>(ai) * kHidden + static_cast<Sz>(c)] + a.g_hid_bias[c];
    u += a.kind_off[static_cast<Sz>(kind) * kHidden + static_cast<Sz>(c)];

    const float* ex = a.action_exact + static_cast<Sz>(ai) * 10U;
    const float* ep = a.exact_proj + (static_cast<Sz>(kind) * kHidden + static_cast<Sz>(c)) * 10U;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        u = fmaf(ep[i], ex[i], u);
    }
    float prod = silu_f32(u) * a.g_out[static_cast<Sz>(kind) * kHidden + static_cast<Sz>(c)];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        prod += __shfl_xor_sync(0xFFFFFFFFU, prod, off);
    __shared__ float s_w[8];
    if ((c & 31) == 0)
        s_w[c >> 5] = prod;
    __syncthreads();
    if (c == 0) {
        float d = a.g_out_bias[kind];
        for (int w = 0; w < 8; ++w)
            d += s_w[w];
        const float* eo = a.exact_out + static_cast<Sz>(kind) * 10U;
        for (int i = 0; i < 10; ++i)
            d += eo[i] * ex[i];
        a.delta_out[ai] = d;
    }
}

__global__ void __launch_bounds__(128, 4) eps_compose_greedy_kernel(ComposeGreedyArgs a) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= a.B)
        return;
    if (a.is_trivial != nullptr && a.is_trivial[b] != 0U) {
        if (a.chosen_idx_out != nullptr)
            a.chosen_idx_out[b] = 0;
        if (a.mahcu_actions_out != nullptr && a.active_lanes != nullptr) {
            a.mahcu_actions_out[a.active_lanes[b]] = a.trivial_mahcu_act[b];
        }
        return;
    }

    const int toff = a.trans_off[b];
    const int aoff = a.act_off[b];
    const int acnt = a.act_cnt[b];
    if (acnt <= 0)
        return;

    // Pass 1: score DISCARD (0), RIICHI (1), CALL (2), RON (5), PASS (7) and compute `peak`!
    float peak = -1.0e30F;
    bool has_peak = false;
    for (int ai = 0; ai < acnt; ++ai) {
        const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
        const int role = col[3];
        float sc = 0.0F;
        if (role == 0) {
            const int rep = col[5];
            const int t0 = toff + a.action_col[static_cast<Sz>(aoff + rep) * 6U + 1U];
            sc = a.B_val[t0];
            if (sc > peak)
                peak = sc;
            has_peak = true;
        } else if (role == 1) {
            const int base_ai = col[4];
            float base_b = 0.0F;
            if (base_ai >= 0 && base_ai < acnt) {
                const int base_rep = a.action_col[static_cast<Sz>(aoff + base_ai) * 6U + 5U];
                if (base_rep >= 0 && base_rep < acnt) {
                    const int bt = toff + a.action_col[static_cast<Sz>(aoff + base_rep) * 6U + 1U];
                    base_b = a.B_val[bt];
                }
            }
            sc = base_b + a.delta_val[aoff + ai];
            if (sc > peak)
                peak = sc;
            has_peak = true;
        } else if (role == 2 || role == 5) {
            sc = a.delta_val[aoff + ai];
        } else if (role == 7) {
            sc = 0.0F;
        }
        a.scores_out[aoff + ai] = sc;
    }
    const float peak_val = has_peak ? peak : 0.0F;

    // Pass 2: score turn gates KAN (3), TSUMO (4), KYUSHU (6) and pick Greedy.argmax!
    int best_i = 0;
    float best_s = -1.0e30F;
    float best_p = -1.0e30F;
    for (int ai = 0; ai < acnt; ++ai) {
        const int role = a.action_col[static_cast<Sz>(aoff + ai) * 6U + 3U];
        float sc = a.scores_out[aoff + ai];
        if (role == 3 || role == 4 || role == 6) {
            sc = peak_val + a.delta_val[aoff + ai];
            a.scores_out[aoff + ai] = sc;
        }
        const float pr = a.prior[aoff + ai];
        if (ai == 0 || sc > best_s || (sc == best_s && pr > best_p)) {
            best_i = ai;
            best_s = sc;
            best_p = pr;
        }
    }
    if (a.chosen_idx_out != nullptr) {
        a.chosen_idx_out[b] = best_i;
    }
    if (a.mahcu_actions_out != nullptr && a.active_lanes != nullptr && a.act_mahcu_id != nullptr) {
        a.mahcu_actions_out[a.active_lanes[b]] = a.act_mahcu_id[aoff + best_i];
    }
}

__global__ void __launch_bounds__(256, 4) eps_cast_f32_bf16_kernel(CastF32Bf16Args a) {
    const Sz i = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (i < a.n)
        a.dst[i] = __float2bfloat16(a.src[i]);
}

}  // namespace

void launch_eps_gather_tile_state(const GatherTileStateArgs& a, cudaStream_t stream) {
    if (a.T_tot <= 0) {
        return;
    }
    eps_gather_tile_state_kernel<<<static_cast<unsigned int>(a.T_tot), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps gather_tile_state launch");
}

void launch_eps_cand_cross_attn(const CandCrossAttnArgs& a, cudaStream_t stream) {
    if (a.T_tot <= 0) {
        return;
    }
    eps_cand_cross_attn_kernel<<<static_cast<unsigned int>(a.T_tot), 128U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps cand_cross_attn launch");
}

void launch_eps_discard_value(const DiscardValArgs& a, cudaStream_t stream) {
    if (a.T_tot <= 0) {
        return;
    }
    eps_discard_value_kernel<<<static_cast<unsigned int>(a.T_tot), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps discard_value launch");
}

void launch_eps_prep_gates(const PrepGatesArgs& a, cudaStream_t stream) {
    if (a.B <= 0) {
        return;
    }
    eps_prep_gates_kernel<<<static_cast<unsigned int>(a.B), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps prep_gates launch");
}

void launch_eps_gate_delta(const GateDeltaArgs& a, cudaStream_t stream) {
    if (a.A_tot <= 0) {
        return;
    }
    eps_gate_delta_kernel<<<static_cast<unsigned int>(a.A_tot), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps gate_delta launch");
}

void launch_eps_compose_greedy(const ComposeGreedyArgs& a, cudaStream_t stream) {
    if (a.B <= 0) {
        return;
    }
    const unsigned int g_blks = static_cast<unsigned int>((a.B + 127) / 128);
    eps_compose_greedy_kernel<<<g_blks, 128U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps compose_greedy launch");
}

void launch_eps_cast_f32_bf16(const CastF32Bf16Args& a, cudaStream_t stream) {
    const unsigned int blks = static_cast<unsigned int>((a.n + 255U) / 256U);
    if (blks == 0U) {
        return;
    }
    eps_cast_f32_bf16_kernel<<<blks, 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps cast_f32_bf16 launch");
}

}  // namespace hydra3::ext::epsilon_detail
