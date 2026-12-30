#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "v72_bnet_detail.cuh"

namespace hydra3::v72 {
using namespace bnet_detail;

__global__ void __launch_bounds__(32, 4) v72_bnet_sample_block_kernel(BNetSampleStepArgs a) {
    const int kw = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    if (kw >= a.num_worlds) {
        return;
    }
    const Sz sb = a.broadcast_state ? 0U : static_cast<Sz>(kw);
    const float* cs = a.col_sums_37 + sb * 37U;
    const std::uint8_t* fb =
        (a.forbid_4x37_opt != nullptr) ? (a.forbid_4x37_opt + sb * 148U) : nullptr;
    const float* lg = a.step_logits16 + static_cast<Sz>(kw) * 16U;
    Bf16* ctx = a.step_ctx_bf16 + static_cast<Sz>(kw) * 152U;
    float* rem = a.sample_rem_row + static_cast<Sz>(kw) * 4U;
    std::uint8_t* wout = a.worlds_out + static_cast<Sz>(kw) * 148U;

    const int f0 = bnet_block_start(a.step_s);
    const int fl = bnet_block_len(a.step_s);
    const float inv_temp = *a.d_inv_temp;
    float r0 = rem[0];
    float r1 = rem[1];
    float r2 = rem[2];
    float r3 = rem[3];
    U64 st = bnet_sm64(
        bnet_sm64(*a.d_rng_seed) ^ bnet_sm64(static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL) ^
        bnet_sm64(static_cast<U64>(a.step_s) * 0xD6E8FEB86659FD93ULL)
    );

    const float* sfr = (a.sf_res_4x37 != nullptr) ? (a.sf_res_4x37 + sb * 148U) : nullptr;
    for (int i = 0; i < fl; ++i) {
        const int f = f0 + i;
        const int copies = static_cast<int>(cs[f] + 0.5F);
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        const float l0 =
            (lg[i * 4 + 0] + a.bias_out[i * 4 + 0] + (sfr != nullptr ? sfr[0 * 37 + f] : 0.0F)) *
            inv_temp;
        const float l1 =
            (lg[i * 4 + 1] + a.bias_out[i * 4 + 1] + (sfr != nullptr ? sfr[1 * 37 + f] : 0.0F)) *
            inv_temp;
        const float l2 =
            (lg[i * 4 + 2] + a.bias_out[i * 4 + 2] + (sfr != nullptr ? sfr[2 * 37 + f] : 0.0F)) *
            inv_temp;
        const float l3 =
            (lg[i * 4 + 3] + a.bias_out[i * 4 + 3] + (sfr != nullptr ? sfr[3 * 37 + f] : 0.0F)) *
            inv_temp;
        const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        const float e0 = __expf(l0 - mx);
        const float e1 = __expf(l1 - mx);
        const float e2 = __expf(l2 - mx);
        const float e3 = __expf(l3 - mx);
        const bool ok0 = (fb == nullptr || fb[0 * 37 + f] == 0U);
        const bool ok1 = (fb == nullptr || fb[1 * 37 + f] == 0U);
        const bool ok2 = (fb == nullptr || fb[2 * 37 + f] == 0U);
        const bool ok3 = (fb == nullptr || fb[3 * 37 + f] == 0U);

        // When hard forbid mask is active, precompute remaining non-forbidden supply across
        // strictly later faces (f+1..36) for all 14 non-empty proper subsets S of {0,1,2,3}.
        // By Hall's Marriage / Gale-Ryser theorem, a feasible conservation-exact assignment of
        // remaining tiles exists iff sum_{z in S} rem_cap[z] <= supply(S) for all 14 subsets S.
        // Stored as 14 scalar registers (zero local arrays -> STACK: 0 guaranteed).
        int fut1 = 0, fut2 = 0, fut3 = 0, fut4 = 0, fut5 = 0, fut6 = 0, fut7 = 0;
        int fut8 = 0, fut9 = 0, fut10 = 0, fut11 = 0, fut12 = 0, fut13 = 0, fut14 = 0;
        if (fb != nullptr && copies > 0) {
            for (int ff = f + 1; ff < 37; ++ff) {
                const int cf = static_cast<int>(cs[ff] + 0.5F);
                if (cf <= 0) {
                    continue;
                }
                const int am = ((fb[0 * 37 + ff] == 0U) ? 1 : 0) |
                    ((fb[1 * 37 + ff] == 0U) ? 2 : 0) | ((fb[2 * 37 + ff] == 0U) ? 4 : 0) |
                    ((fb[3 * 37 + ff] == 0U) ? 8 : 0);
                if ((am & 1) != 0)
                    fut1 += cf;
                if ((am & 2) != 0)
                    fut2 += cf;
                if ((am & 3) != 0)
                    fut3 += cf;
                if ((am & 4) != 0)
                    fut4 += cf;
                if ((am & 5) != 0)
                    fut5 += cf;
                if ((am & 6) != 0)
                    fut6 += cf;
                if ((am & 7) != 0)
                    fut7 += cf;
                if ((am & 8) != 0)
                    fut8 += cf;
                if ((am & 9) != 0)
                    fut9 += cf;
                if ((am & 10) != 0)
                    fut10 += cf;
                if ((am & 11) != 0)
                    fut11 += cf;
                if ((am & 12) != 0)
                    fut12 += cf;
                if ((am & 13) != 0)
                    fut13 += cf;
                if ((am & 14) != 0)
                    fut14 += cf;
            }
        }

        const int cur_am = (ok0 ? 1 : 0) | (ok1 ? 2 : 0) | (ok2 ? 4 : 0) | (ok3 ? 8 : 0);
        for (int cp = 0; cp < copies; ++cp) {
            const int rem_cp = copies - 1 - cp;
            float w0 = (r0 > 0.5F && ok0) ? (r0 * e0) : 0.0F;
            float w1 = (r1 > 0.5F && ok1) ? (r1 * e1) : 0.0F;
            float w2 = (r2 > 0.5F && ok2) ? (r2 * e2) : 0.0F;
            float w3 = (r3 > 0.5F && ok3) ? (r3 * e3) : 0.0F;
            // Exact 14-subset Hall marriage lookahead (necessary and sufficient for 4 zones):
            // any tight subset S with cap(S) > sup(S) forces this copy into S.
            if (fb != nullptr) {
                const int rc0 = static_cast<int>(r0 + 0.5F);
                const int rc1 = static_cast<int>(r1 + 0.5F);
                const int rc2 = static_cast<int>(r2 + 0.5F);
                const int rc3 = static_cast<int>(r3 + 0.5F);
                int hall_m = cur_am &
                    ((rc0 > 0 ? 1 : 0) | (rc1 > 0 ? 2 : 0) | (rc2 > 0 ? 4 : 0) | (rc3 > 0 ? 8 : 0));
                auto tight = [&](int sm, int cap_s, int fut_s) {
                    const int sup_s = fut_s + (((cur_am & sm) != 0) ? rem_cp : 0);
                    if (cap_s > sup_s) {
                        hall_m &= sm;
                    }
                };
                tight(1, rc0, fut1);
                tight(2, rc1, fut2);
                tight(3, rc0 + rc1, fut3);
                tight(4, rc2, fut4);
                tight(5, rc0 + rc2, fut5);
                tight(6, rc1 + rc2, fut6);
                tight(7, rc0 + rc1 + rc2, fut7);
                tight(8, rc3, fut8);
                tight(9, rc0 + rc3, fut9);
                tight(10, rc1 + rc3, fut10);
                tight(11, rc0 + rc1 + rc3, fut11);
                tight(12, rc2 + rc3, fut12);
                tight(13, rc0 + rc2 + rc3, fut13);
                tight(14, rc1 + rc2 + rc3, fut14);
                if (hall_m != 0) {
                    if ((hall_m & 1) == 0)
                        w0 = 0.0F;
                    if ((hall_m & 2) == 0)
                        w1 = 0.0F;
                    if ((hall_m & 4) == 0)
                        w2 = 0.0F;
                    if ((hall_m & 8) == 0)
                        w3 = 0.0F;
                }
            }
            float tot = w0 + w1 + w2 + w3;
            bool relaxed = false;
            if (tot <= 0.0F) {
                // Only if mathematically infeasible under the forbid mask: fallback to capacity.
                relaxed = true;
                w0 = (r0 > 0.5F) ? (r0 * e0) : 0.0F;
                w1 = (r1 > 0.5F) ? (r1 * e1) : 0.0F;
                w2 = (r2 > 0.5F) ? (r2 * e2) : 0.0F;
                w3 = (r3 > 0.5F) ? (r3 * e3) : 0.0F;
                tot = w0 + w1 + w2 + w3;
            }
            st = bnet_sm64(st);
            const float u = static_cast<float>(st >> 40U) * (1.0F / 16777216.0F) * tot;
            int picked = 3;
            if (u < w0) {
                picked = 0;
            } else if (u < w0 + w1) {
                picked = 1;
            } else if (u < w0 + w1 + w2) {
                picked = 2;
            } else if (w3 > 0.0F) {
                picked = 3;
            } else if (w2 > 0.0F) {
                picked = 2;
            } else if (w1 > 0.0F) {
                picked = 1;
            } else if (w0 > 0.0F) {
                picked = 0;
            } else if (r3 > 0.5F && (ok3 || relaxed)) {
                picked = 3;
            } else if (r2 > 0.5F && (ok2 || relaxed)) {
                picked = 2;
            } else if (r1 > 0.5F && (ok1 || relaxed)) {
                picked = 1;
            } else {
                picked = 0;
            }
            if (picked == 0) {
                ++c0;
                r0 -= 1.0F;
            } else if (picked == 1) {
                ++c1;
                r1 -= 1.0F;
            } else if (picked == 2) {
                ++c2;
                r2 -= 1.0F;
            } else {
                ++c3;
                r3 -= 1.0F;
            }
        }
        wout[0 * 37 + f] = static_cast<std::uint8_t>(c0);
        wout[1 * 37 + f] = static_cast<std::uint8_t>(c1);
        wout[2 * 37 + f] = static_cast<std::uint8_t>(c2);
        wout[3 * 37 + f] = static_cast<std::uint8_t>(c3);
        if (a.step_s + 1 < kBNetBlocks) {
            ctx[0 * 37 + f] = __float2bfloat16(static_cast<float>(c0) * 0.25F);
            ctx[1 * 37 + f] = __float2bfloat16(static_cast<float>(c1) * 0.25F);
            ctx[2 * 37 + f] = __float2bfloat16(static_cast<float>(c2) * 0.25F);
            ctx[3 * 37 + f] = __float2bfloat16(static_cast<float>(c3) * 0.25F);
        }
    }
    if (a.step_s + 1 < kBNetBlocks) {
        rem[0] = r0;
        rem[1] = r1;
        rem[2] = r2;
        rem[3] = r3;
        ctx[148] = __float2bfloat16(r0 * kBNetInvMaxRem);
        ctx[149] = __float2bfloat16(r1 * kBNetInvMaxRem);
        ctx[150] = __float2bfloat16(r2 * kBNetInvMaxRem);
        ctx[151] = __float2bfloat16(r3 * kBNetInvMaxRem);
    }
}

__global__ void __launch_bounds__(256, 4) v72_bnet_init_sample_ctx_kernel(
    const float* row_sums_4,
    float* sample_rem_row,
    Bf16* step_ctx_bf16,
    int num_worlds,
    bool broadcast_state
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(num_worlds) * 152U;
    if (idx >= total) {
        return;
    }
    const Sz kw = idx / 152U;
    const Sz c = idx - kw * 152U;
    if (c < 148U) {
        step_ctx_bf16[idx] = __float2bfloat16(0.0F);
    } else {
        const Sz z = c - 148U;
        const Sz sb = broadcast_state ? 0U : kw;
        const float r = row_sums_4[sb * 4U + z];
        sample_rem_row[kw * 4U + z] = r;
        step_ctx_bf16[idx] = __float2bfloat16(r * kBNetInvMaxRem);
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_bnet_blk_pos_bwd_kernel(const Bf16* d_x0, float* d_blk_pos_io, int batch, int width) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(kBNetBlocks) * static_cast<Sz>(width);
    if (idx >= total) {
        return;
    }
    const Sz w = static_cast<Sz>(width);
    const Sz s = idx / w;
    const Sz c = idx - s * w;
    float acc = 0.0F;
    for (int b = 0; b < batch; ++b) {
        acc += __bfloat162float(d_x0[(static_cast<Sz>(b) * kBNetBlocks + s) * w + c]);
    }
    d_blk_pos_io[idx] += acc;
}

__global__ void __launch_bounds__(
    256,
    4
) v72_bnet_sum_blocks_bwd_kernel(const Bf16* d_x0, Bf16* d_cond_out, int batch, int width) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(batch) * static_cast<Sz>(width);
    if (idx >= total) {
        return;
    }
    const Sz w = static_cast<Sz>(width);
    const Sz b = idx / w;
    const Sz c = idx - b * w;
    float acc = 0.0F;
    for (int s = 0; s < kBNetBlocks; ++s) {
        acc += __bfloat162float(d_x0[(b * kBNetBlocks + static_cast<Sz>(s)) * w + c]);
    }
    d_cond_out[idx] = __float2bfloat16(acc);
}

}  // namespace hydra3::v72
