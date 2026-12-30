#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"
#include "v72_rl_ops_detail.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

__global__ void __launch_bounds__(256, 4) v72_accum_hero_style_stats_kernel(RlHeroStyleArgs a) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = a.horizon * a.games;
    bool ok = (idx < total);
    bool is_win_ch = false;
    bool is_riichi_ch = false;
    bool is_meld_ch = false;
    bool has_meld_opp = false;
    bool has_riichi_opp = false;
    bool has_win_opp = false;

    if (ok) {
        const bool valid = (a.valid_step == nullptr) || (a.valid_step[idx] != 0U);
        const bool hero = (a.hero_mask == nullptr) || (a.hero_mask[idx] != 0U);
        const int lc = static_cast<int>(a.lc[idx]);
        const int ch = static_cast<int>(a.chosen_idx[idx]);
        if (!valid || !hero || lc <= 1 || ch < 0 || ch >= lc) {
            ok = false;
        } else {
            const int t = idx / a.games;
            const Sz cand_base =
                static_cast<Sz>(t) * static_cast<Sz>(a.cap_cands) + static_cast<Sz>(a.offsets[idx]);
            const int ch_kind =
                static_cast<int>(a.desc_compact[(cand_base + static_cast<Sz>(ch)) * 16U + 1U]);
            is_win_ch =
                (ch_kind == mahcu::token_wire_detail::kKindTsumo ||
                 ch_kind == mahcu::token_wire_detail::kKindRon);
            is_riichi_ch = (ch_kind == mahcu::token_wire_detail::kKindRiichiDiscard);
            is_meld_ch =
                (ch_kind >= mahcu::token_wire_detail::kKindChi &&
                 ch_kind <= mahcu::token_wire_detail::kKindKakan);
            has_win_opp = (a.cat_win != nullptr) && ((a.cat_win[idx] & 0x80U) != 0U);
            for (int k = 0; k < lc; ++k) {
                const int kind =
                    static_cast<int>(a.desc_compact[(cand_base + static_cast<Sz>(k)) * 16U + 1U]);
                if (kind == mahcu::token_wire_detail::kKindTsumo ||
                    kind == mahcu::token_wire_detail::kKindRon) {
                    has_win_opp = true;
                } else if (kind == mahcu::token_wire_detail::kKindRiichiDiscard) {
                    has_riichi_opp = true;
                } else if (
                    kind >= mahcu::token_wire_detail::kKindChi &&
                    kind <= mahcu::token_wire_detail::kKindKakan
                ) {
                    has_meld_opp = true;
                }
            }
        }
    }

    const U32 c_dec = static_cast<U32>(__popc(__ballot_sync(kFullMask, ok)));
    const U32 c_wch = static_cast<U32>(__popc(__ballot_sync(kFullMask, is_win_ch)));
    const U32 c_rch = static_cast<U32>(__popc(__ballot_sync(kFullMask, is_riichi_ch)));
    const U32 c_mch = static_cast<U32>(__popc(__ballot_sync(kFullMask, is_meld_ch)));
    const U32 c_mop = static_cast<U32>(__popc(__ballot_sync(kFullMask, has_meld_opp)));
    const U32 c_rop = static_cast<U32>(__popc(__ballot_sync(kFullMask, has_riichi_opp)));
    const U32 c_wop = static_cast<U32>(__popc(__ballot_sync(kFullMask, has_win_opp)));
    if ((static_cast<int>(threadIdx.x) & 31) == 0 && c_dec > 0U) {
        atomicAdd(&a.style_stats7_out[0], c_dec);
        if (c_wch > 0U) {
            atomicAdd(&a.style_stats7_out[1], c_wch);
        }
        if (c_rch > 0U) {
            atomicAdd(&a.style_stats7_out[2], c_rch);
        }
        if (c_mch > 0U) {
            atomicAdd(&a.style_stats7_out[3], c_mch);
        }
        if (c_mop > 0U) {
            atomicAdd(&a.style_stats7_out[4], c_mop);
        }
        if (c_rop > 0U) {
            atomicAdd(&a.style_stats7_out[5], c_rop);
        }
        if (c_wop > 0U) {
            atomicAdd(&a.style_stats7_out[6], c_wop);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_critic_ev_stats_kernel(
    int n,
    const float* pred_v,
    const float* target_ret,
    const std::uint8_t* valid_opt,
    const std::uint8_t* hero_mask_opt,
    double* stats6_out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    double sy = 0.0;
    double sy2 = 0.0;
    double sp = 0.0;
    double se = 0.0;
    double se2 = 0.0;
    double cnt = 0.0;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < n; i += stride) {
        if ((valid_opt != nullptr && valid_opt[i] == 0U) ||
            (hero_mask_opt != nullptr && hero_mask_opt[i] == 0U)) {
            continue;
        }
        const double y = static_cast<double>(target_ret[i]);
        const double p = static_cast<double>(pred_v[i]);
        const double e = p - y;
        sy += y;
        sy2 += y * y;
        sp += p;
        se += e;
        se2 += e * e;
        cnt += 1.0;
    }
    sy = warp_sum_f64(sy);
    sy2 = warp_sum_f64(sy2);
    sp = warp_sum_f64(sp);
    se = warp_sum_f64(se);
    se2 = warp_sum_f64(se2);
    cnt = warp_sum_f64(cnt);
    __shared__ double sh[6][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sh[0][w] = sy;
        sh[1][w] = sy2;
        sh[2][w] = sp;
        sh[3][w] = se;
        sh[4][w] = se2;
        sh[5][w] = cnt;
    }
    __syncthreads();
    if (tid < 6) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(stats6_out + tid, tot);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_param_rel_diff2_kernel(
    Sz numel,
    const float* param_f32,
    const float* ema_f32,
    double* diff_norm2_out
) {
    const Sz tid = static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;
    double sd2 = 0.0;
    double sw2 = 0.0;
    for (Sz i = static_cast<Sz>(blockIdx.x) * 256U + tid; i < numel; i += stride) {
        const double w = static_cast<double>(param_f32[i]);
        const double e = static_cast<double>(ema_f32[i]);
        const double d = w - e;
        sd2 += d * d;
        sw2 += w * w;
    }
    sd2 = warp_sum_f64(sd2);
    sw2 = warp_sum_f64(sw2);
    __shared__ double sh[2][8];
    if ((tid & 31U) == 0U) {
        const Sz w = tid >> 5;
        sh[0][w] = sd2;
        sh[1][w] = sw2;
    }
    __syncthreads();
    if (tid < 2U) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(diff_norm2_out + tid, tot);
        }
    }
}

// MRG-2: Smooth GPA Eq. 12 displacement update (arXiv:2512.17131, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_smooth_gpa_eq12_kernel(RlSmoothGpaEq12KernelArgs ka) {
    const RlSmoothGpaEq12Args& a = ka.base;
    if (a.nonfinite_dev_opt != nullptr && *a.nonfinite_dev_opt != 0U) {
        return;
    }
    const Sz i =
        static_cast<Sz>(blockIdx.x) * static_cast<Sz>(blockDim.x) + static_cast<Sz>(threadIdx.x);
    if (i >= a.total_numel) {
        return;
    }
    const float y_old = a.y_old_f32[i];
    const float y_in = a.y_f32[i];
    const float z_old = a.z_f32[i];
    const float v73_lr_mult = (a.v73_lr_mult > 0.0F) ? a.v73_lr_mult : 1.0F;
    const float dw_lr_mult = (a.dw_lr_mult > 0.0F) ? a.dw_lr_mult : 1.0F;

    float grad_scale = 1.0F;
    float lr_i = a.lr_adamw;
    float wd_i = 0.0F;
    float l2i_i = 0.0F;

    if (a.use_muon) {
        if (i < a.muon_numel) {
            const bool is_sb =
                (i >= a.sb1_beg && i < a.sb1_end) || (i >= a.sb2_beg && i < a.sb2_end);
            const bool is_hero = (i >= a.hero_beg && i < a.hero_end);
            lr_i = is_hero ? (a.lr_muon * v73_lr_mult) : a.lr_muon;
            wd_i = is_sb ? 0.0F : a.muon_wd;
            l2i_i = (is_sb || a.init_f32_opt == nullptr) ? 0.0F : a.l2_init_wd;
        } else {
            const Sz rel = i - a.muon_numel;
            const Sz q = rel >> 2U;
            const unsigned int bit = 1U << static_cast<unsigned int>(rel & 3U);
            if (a.live_mask4_opt != nullptr && (a.live_mask4_opt[q] & bit) == 0U) {
                return;
            }
            const bool allow_wd = (a.wd_mask4_opt == nullptr) || ((a.wd_mask4_opt[q] & bit) != 0U);
            const bool is_dw =
                (i >= a.dw1_beg && i < a.dw1_end) || (i >= a.dw2_beg && i < a.dw2_end);
            const bool is_v73 = (a.v73_mask4_opt != nullptr) && ((a.v73_mask4_opt[q] & bit) != 0U);
            lr_i = a.lr_adamw * (is_dw ? dw_lr_mult : 1.0F) * (is_v73 ? v73_lr_mult : 1.0F);
            wd_i = allow_wd ? a.adam_wd : 0.0F;
            l2i_i = (allow_wd && a.init_f32_opt != nullptr) ? a.l2_init_wd : 0.0F;
        }
    } else {
        const std::uint8_t fl =
            (a.full_wd_mask_opt != nullptr) ? a.full_wd_mask_opt[i] : kRlAdamWdApply;
        if ((fl & kRlAdamPadMask) != 0U) {
            return;
        }
        const bool is_sb = (i >= a.sb1_beg && i < a.sb1_end) || (i >= a.sb2_beg && i < a.sb2_end);
        const bool allow_wd = !is_sb && ((fl & kRlAdamWdApply) != 0U);
        float lr_mult_i = 1.0F;
        if (i < a.muon_numel) {
            if (i >= a.hero_beg && i < a.hero_end) {
                lr_mult_i = v73_lr_mult;
            }
        } else {
            const Sz rel = i - a.muon_numel;
            const Sz q = rel >> 2U;
            const unsigned int bit = 1U << static_cast<unsigned int>(rel & 3U);
            const bool is_dw =
                (i >= a.dw1_beg && i < a.dw1_end) || (i >= a.dw2_beg && i < a.dw2_end);
            const bool is_v73 = (a.v73_mask4_opt != nullptr) && ((a.v73_mask4_opt[q] & bit) != 0U);
            lr_mult_i = (is_dw ? dw_lr_mult : 1.0F) * (is_v73 ? v73_lr_mult : 1.0F);
        }
        // Inner scalar-LR AdamW step produced y_in - y_old = -lr_adamw * u_eff; scale by
        // lr_mult_i so both the gradient step and decoupled WD/L2-Init honor v73/dw multipliers.
        grad_scale = lr_mult_i;
        lr_i = a.lr_adamw * lr_mult_i;
        wd_i = allow_wd ? a.adam_wd : 0.0F;
        l2i_i = (allow_wd && a.init_f32_opt != nullptr) ? a.l2_init_wd : 0.0F;
    }

    const float dz_grad = (y_in - y_old) * grad_scale;
    float dz = dz_grad;
    // Cautious WD (arXiv:2510.12402): dz_grad = -lr_i * u_eff, so u_eff * z_old > 0 iff
    // dz_grad * z_old < 0. L2-Init anchor decay stays unconditional (matching Muon & TPU optim.py).
    if (wd_i > 0.0F && (!ka.cautious_wd || (dz_grad * z_old < 0.0F))) {
        dz -= lr_i * wd_i * z_old;
    }
    if (l2i_i > 0.0F && a.init_f32_opt != nullptr) {
        dz -= lr_i * l2i_i * (z_old - a.init_f32_opt[i]);
    }
    const float z_new = z_old + dz;
    const float y_new = a.mu_x * y_old + (1.0F - a.mu_x) * z_old + (1.0F - a.mu_x * a.mu_y) * dz;
    a.z_f32[i] = z_new;
    a.y_f32[i] = y_new;
    if (a.y_bf16_opt != nullptr) {
        a.y_bf16_opt[i] = __float2bfloat16_rn(y_new);
    }
}

// MRG-2: Recover Smooth GPA primal average x = (1 / mu_y) * y + (1 - 1 / mu_y) * z (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_recover_gpa_primal_x_kernel(
    RlRecoverGpaPrimalXArgs a
) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const float inv_my = 1.0F / fmaxf(a.mu_y, 1.0e-6F);
    const float one_m = 1.0F - inv_my;
    if (idx + 4U <= a.numel) {
        const float4 y = *reinterpret_cast<const float4*>(a.y_f32 + idx);
        const float4 z = *reinterpret_cast<const float4*>(a.z_f32 + idx);
        *reinterpret_cast<float4*>(a.x_out_f32 + idx) = make_float4(
            inv_my * y.x + one_m * z.x,
            inv_my * y.y + one_m * z.y,
            inv_my * y.z + one_m * z.z,
            inv_my * y.w + one_m * z.w
        );
    } else {
        for (Sz i = idx; i < a.numel; ++i) {
            a.x_out_f32[i] = inv_my * a.y_f32[i] + one_m * a.z_f32[i];
        }
    }
}

// L2 ball projection cap for small 1D vectors (e.g. nap_w_out_cap on scorer.w_out, STACK: 0).
__global__ void __launch_bounds__(256, 1) v72_cap_l2_norm_f32_kernel(RlCapL2NormArgs a) {
    if (a.nonfinite_dev_opt != nullptr && *a.nonfinite_dev_opt != 0U) {
        return;
    }
    if (a.numel <= 0 || !(a.max_norm > 0.0F) || a.vec_f32 == nullptr) {
        return;
    }
    __shared__ float s_red[8];
    const int tid = static_cast<int>(threadIdx.x);
    float sq = 0.0F;
    for (int i = tid; i < a.numel; i += 256) {
        const float v = a.vec_f32[i];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        const float nrm = sqrtf(tot + 1.0e-12F);
        s_red[0] = (nrm > a.max_norm) ? (a.max_norm / nrm) : 1.0F;
    }
    __syncthreads();
    const float sc = s_red[0];
    if (sc < 1.0F) {
        for (int i = tid; i < a.numel; i += 256) {
            const float nv = a.vec_f32[i] * sc;
            a.vec_f32[i] = nv;
            if (a.vec_bf16_opt != nullptr) {
                a.vec_bf16_opt[i] = __float2bfloat16_rn(nv);
            }
        }
    }
}

}  // namespace hydra3::v72
