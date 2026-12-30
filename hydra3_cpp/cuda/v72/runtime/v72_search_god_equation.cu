#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_search.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/swar_hand.hpp"
#include "v72_search_detail.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(256, 4) v72_search_tile_desc_events_kernel(TileDescEventsArgs a) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tot_d = a.num_worlds * a.num_actions;
    if (idx < tot_d) {
        const int act = idx % a.num_actions;
        const auto* src_u4 = reinterpret_cast<const uint4*>(a.desc_1);
        auto* dst_u4 = reinterpret_cast<uint4*>(a.desc_k);
        dst_u4[idx] = src_u4[act];
    }
    if (idx < a.num_worlds) {
        a.offs_k[idx] = static_cast<U32>(idx * a.num_actions);
        a.lc_k[idx] = static_cast<std::uint8_t>(a.num_actions);
        a.evlens_k[idx] = a.event_len;
    }
    if (a.events_1 != nullptr && a.event_len > 0) {
        const int tot_e = a.num_worlds * a.event_len;
        for (int eidx = idx; eidx < tot_e; eidx += static_cast<int>(gridDim.x) * 256) {
            const int kw = eidx / a.event_len;
            const int t = eidx - kw * a.event_len;
            a.events_k[kw * 72 + t] = a.events_1[t];
        }
    }
}

__global__ void __launch_bounds__(128, 2) v72_search_god_equation_reduce_kernel(GodEqArgs a) {
    __shared__ float s_logpi[kMaxAct];
    __shared__ float s_logeq[kMaxAct];
    __shared__ float s_score[kMaxAct];
    __shared__ float s_v_clair_sum[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int A = (a.num_actions > kMaxAct) ? kMaxAct : a.num_actions;
    const float tb = fmaxf(a.tau + a.beta, 1.0e-6F);
    const float w_pi = a.tau / tb;
    const float w_eq = a.beta / tb;
    const float inv_tb = 1.0F / tb;

    // 1. Copy & normalize log pi(a) and optional log sigma_eq(a)
    if (tid < A) {
        const float lg = (a.actor_logits != nullptr) ? a.actor_logits[tid] : 0.0F;
        s_logpi[tid] = lg;
        a.packed_out[250 + tid] = lg;
        s_logeq[tid] = (a.eq_logits_opt != nullptr) ? a.eq_logits_opt[tid] : lg;
    }
    __syncthreads();

    if (tid == 0) {
        float mp = s_logpi[0];
        float me = s_logeq[0];
        for (int i = 1; i < A; ++i) {
            mp = fmaxf(mp, s_logpi[i]);
            me = fmaxf(me, s_logeq[i]);
        }
        float sp = 0.0F;
        float se = 0.0F;
        for (int i = 0; i < A; ++i) {
            sp += expf(s_logpi[i] - mp);
            se += expf(s_logeq[i] - me);
        }
        const float lzp = mp + logf(fmaxf(sp, 1.0e-30F));
        const float lze = me + logf(fmaxf(se, 1.0e-30F));
        for (int i = 0; i < A; ++i) {
            s_logpi[i] -= lzp;
            s_logeq[i] -= lze;
        }
    }
    __syncthreads();

    // 2. Average Q_priv(w_k, a) across all valid K worlds BEFORE taking softmax (Theorem G4!).
    //    If all K worlds failed hard Riichi legality validation (valid_cnt == 0), fall back
    //    gracefully to exact Rung-0 Actor prior instead of averaging 100% invalid worlds or NaN.
    int valid_cnt = a.num_worlds;
    if (a.world_valid_opt != nullptr && a.num_worlds > 0) {
        valid_cnt = 0;
        for (int k = 0; k < a.num_worlds; ++k) {
            if (a.world_valid_opt[k] != 0U) {
                ++valid_cnt;
            }
        }
    }
    const bool all_invalid = (a.world_valid_opt != nullptr && a.num_worlds > 0 && valid_cnt == 0);
    const bool filter_valid = (a.world_valid_opt != nullptr && valid_cnt > 0);
    const int eff_k = all_invalid ? 0 : (filter_valid ? valid_cnt : a.num_worlds);
    if (tid < A) {
        float acc = 0.0F;
        if (a.q_kxa != nullptr && eff_k > 0) {
            for (int k = 0; k < a.num_worlds; ++k) {
                if (!filter_valid || a.world_valid_opt[k] != 0U) {
                    acc += a.q_kxa[k * A + tid];
                }
            }
            acc /= static_cast<float>(eff_k);
        }
        a.packed_out[125 + tid] = acc;
        s_score[tid] =
            all_invalid ? s_logpi[tid] : (w_pi * s_logpi[tid] + w_eq * s_logeq[tid] + acc * inv_tb);
    }

    // 3. Parallel compute clairvoyant E_w[V_{tau,beta}^*(Q_w)] for exact Jensen gap telemetry
    float vc_local = 0.0F;
    if (a.q_kxa != nullptr && eff_k > 0) {
        for (int k = tid; k < a.num_worlds; k += 128) {
            if (filter_valid && a.world_valid_opt[k] == 0U) {
                continue;
            }
            const float* qk = a.q_kxa + k * A;
            float mx = w_pi * s_logpi[0] + w_eq * s_logeq[0] + qk[0] * inv_tb;
            for (int i = 1; i < A; ++i) {
                mx = fmaxf(mx, w_pi * s_logpi[i] + w_eq * s_logeq[i] + qk[i] * inv_tb);
            }
            float sm = 0.0F;
            for (int i = 0; i < A; ++i) {
                sm += expf((w_pi * s_logpi[i] + w_eq * s_logeq[i] + qk[i] * inv_tb) - mx);
            }
            vc_local += tb * (mx + logf(fmaxf(sm, 1.0e-30F)));
        }
    }
    s_v_clair_sum[tid] = vc_local;
    __syncthreads();

    // 4. Finalize exact sigma*, V_god, V_clairvoyant, argmax
    if (tid == 0) {
        float mx = s_score[0];
        int best_i = 0;
        for (int i = 1; i < A; ++i) {
            if (s_score[i] > mx) {
                mx = s_score[i];
                best_i = i;
            }
        }
        float sm = 0.0F;
        for (int i = 0; i < A; ++i) {
            sm += expf(s_score[i] - mx);
        }
        const float inv_sm = 1.0F / fmaxf(sm, 1.0e-30F);
        for (int i = 0; i < A; ++i) {
            a.packed_out[i] = expf(s_score[i] - mx) * inv_sm;
        }
        const float v_god = tb * (mx + logf(fmaxf(sm, 1.0e-30F)));
        float vc_tot = 0.0F;
        if (a.q_kxa != nullptr && eff_k > 0) {
            for (int i = 0; i < 128; ++i) {
                vc_tot += s_v_clair_sum[i];
            }
            vc_tot /= static_cast<float>(eff_k);
        } else {
            vc_tot = v_god;
        }
        const int best_mahcu =
            (a.desc_1 != nullptr) ? static_cast<int>(a.desc_1[best_i * 16]) : best_i;
        a.packed_out[375] = static_cast<float>(best_i);
        a.packed_out[376] = static_cast<float>(best_mahcu);
        a.packed_out[377] = v_god;
        a.packed_out[378] = vc_tot;
        a.packed_out[379] = static_cast<float>(
            (a.world_valid_opt != nullptr && a.num_worlds > valid_cnt) ? (a.num_worlds - valid_cnt)
                                                                       : 0
        );
    }
}

__global__ void __launch_bounds__(32, 1) v72_search_set_meta1_kernel(
    U32* off1,
    std::uint8_t* lc1,
    std::int32_t* evlen1,
    int lc,
    int evlen
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *off1 = 0U;
        *lc1 = static_cast<std::uint8_t>(lc);
        *evlen1 = evlen;
    }
}

}  // namespace hydra3::v72
