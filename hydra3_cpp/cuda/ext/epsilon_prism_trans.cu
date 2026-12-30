// Clean-room 100% GPU Epsilon-Prism v760 candidate transition generator:
// exact Turn/Response legal action enumeration from mahcu masks, Twins dedup,
// PostCallDiscards kuikae expansion, SWAR ShapeAnalysis + FP64 hitWithin(1..3),
// WaitProjection, WinFacts + Pao, TRANSITION_CODE[39], and FP64 RulePrior (STACK: 0).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "epsilon_trans_candidates_phase2_detail.cuh"
#include "epsilon_trans_common.cuh"
#include "epsilon_trans_win_math.cuh"
#include "ext/epsilon_prism_common.cuh"
#include "ext/mortal_v4_common.cuh"
#include "mahcu/action.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::ext::epsilon_detail {
namespace {

__device__ __forceinline__ void eps_build_candidates_phase3(
    const EpsCandBuildArgs& a,
    int b,
    CandSmem& sm
) noexcept {
    int n_disc = 0, n_call = 0;
    double q_max = -1.0e30;
    for (int ai = 0; ai < sm.n_act; ++ai) {
        const LegalAct& la = sm.legal[ai];
        const int ga = sm.aoff + ai;
        if (ga < a.buf.max_act_tot) {
            i32* col = a.buf.action_col + static_cast<Sz>(ga) * 6U;
            col[0] = 0;
            col[1] = static_cast<i32>(la.t_first);
            col[2] = static_cast<i32>(la.t_cnt);
            col[3] = static_cast<i32>(la.role);
            col[4] = static_cast<i32>(la.base_act);
            col[5] = static_cast<i32>(la.rep);
            a.buf.act_mahcu_id[ga] = static_cast<i32>(la.mahcu_id);

            float* ae = a.buf.action_exact + static_cast<Sz>(ga) * 10U;
            if (la.kind == 7U || la.kind == 8U) {
                for (int k = 0; k < 10; ++k)
                    ae[k] = sm.win_exact[k];
            } else if (la.kind == 6U) {
                const int rep = static_cast<int>(la.rep);
                for (int k = 0; k < 6; ++k)
                    ae[k] = sm.riichi_delta[rep][k];
                for (int k = 6; k < 10; ++k)
                    ae[k] = 0.0F;
            } else {
                for (int k = 0; k < 10; ++k)
                    ae[k] = 0.0F;
            }
        }
        if (la.kind == 0U || la.kind == 6U) {
            ++n_disc;
            const int ft = static_cast<int>(sm.legal[la.rep].t_first);
            const float sh_f = __fsub_rn(
                __fmul_rn(9.0F, __fdiv_rn(static_cast<float>(sm.sh_min[ft] + 1), 9.0F)),
                1.0F
            );
            const float uk_f =
                __fmul_rn(136.0F, __fdiv_rn(static_cast<float>(sm.live_uk[ft]), 136.0F));
            const double q = -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
            if (q > q_max)
                q_max = q;
        } else if (la.kind == 1U || la.kind == 2U) {
            ++n_call;
        }
    }

    double exp_disc_sum = 0.0;
    if (n_disc >= 2) {
        for (int ai = 0; ai < sm.n_act; ++ai) {
            const LegalAct& la = sm.legal[ai];
            if (la.kind == 0U || la.kind == 6U) {
                const int ft = static_cast<int>(sm.legal[la.rep].t_first);
                const float sh_f = __fsub_rn(
                    __fmul_rn(9.0F, __fdiv_rn(static_cast<float>(sm.sh_min[ft] + 1), 9.0F)),
                    1.0F
                );
                const float uk_f =
                    __fmul_rn(136.0F, __fdiv_rn(static_cast<float>(sm.live_uk[ft]), 136.0F));
                const double q =
                    -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
                exp_disc_sum += exp(q - q_max);
            }
        }
    }
    const double norm = (n_disc >= 2)
        ? (q_max + log(exp_disc_sum + 1.0e-300) - log(static_cast<double>(n_disc)))
        : 0.0;
    const bool single_grp = (n_disc == sm.n_act) || (n_call == sm.n_act);
    const double disc_shift = (!single_grp && n_disc > 0) ? log(static_cast<double>(n_disc)) : 0.0;
    const double call_shift = (!single_grp && n_call > 0) ? log(static_cast<double>(n_call)) : 0.0;

    auto z_of = [&](int ai) -> double {
        const LegalAct& la = sm.legal[ai];
        double z = 0.0;
        if (la.kind == 0U || la.kind == 6U) {
            if (n_disc >= 2) {
                const int ft = static_cast<int>(sm.legal[la.rep].t_first);
                const float sh_f = __fsub_rn(
                    __fmul_rn(9.0F, __fdiv_rn(static_cast<float>(sm.sh_min[ft] + 1), 9.0F)),
                    1.0F
                );
                const float uk_f =
                    __fmul_rn(136.0F, __fdiv_rn(static_cast<float>(sm.live_uk[ft]), 136.0F));
                const double q =
                    -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
                z = q - norm;
            }
            z -= disc_shift;
        } else if (la.kind == 1U || la.kind == 2U) {
            z -= call_shift;
        }
        return z;
    };

    double z_max = -1.0e30;
    for (int ai = 0; ai < sm.n_act; ++ai) {
        const double z = z_of(ai);
        if (z > z_max)
            z_max = z;
    }
    double w_sum = 0.0;
    for (int ai = 0; ai < sm.n_act; ++ai) {
        w_sum += exp(z_of(ai) - z_max);
    }
    for (int ai = 0; ai < sm.n_act; ++ai) {
        const int ga = sm.aoff + ai;
        if (ga < a.buf.max_act_tot) {
            const float p = static_cast<float>(exp(z_of(ai) - z_max) / w_sum);
            a.buf.prior[ga] = (p > FLT_MIN) ? p : FLT_MIN;
        }
    }
}

}  // namespace

namespace {
__global__ void __launch_bounds__(64, 4) eps_build_candidates_kernel(EpsCandBuildArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.active_b)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ CandSmem sm;

    if (tid < 36) {
        sm.dora_i8[tid] =
            (tid < 34) ? static_cast<i8>(a.parsed[b].dora_mult[tid]) : static_cast<i8>(0);
    }
    __syncthreads();  // Ensure all warps finish writing sm.dora_i8 before tid 0 reads it in eps_eval_win_facts.
    if (tid == 0) {
        eps_build_candidates_phase1(a, b, sm);
    }
    __syncthreads();
    if (sm.trivial != 0U)
        return;
    eps_build_candidates_phase2(a, b, tid, sm);
    __syncthreads();
    if (tid == 0) {
        eps_build_candidates_phase3(a, b, sm);
    }
}
}  // namespace

void launch_epsilon_build_candidates(const EpsCandBuildArgs& a, cudaStream_t stream) {
    if (a.active_b <= 0)
        return;
    eps_build_candidates_kernel<<<static_cast<unsigned int>(a.active_b), 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "eps build_candidates launch");
}

}  // namespace hydra3::ext::epsilon_detail
