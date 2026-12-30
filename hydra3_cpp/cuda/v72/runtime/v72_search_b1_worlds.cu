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

__global__ void __launch_bounds__(32, 4) v72_search_b1_sample_worlds_kernel(B1SampleArgs a) {
    const int kw = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    if (kw >= a.num_worlds) {
        return;
    }
    __shared__ std::uint8_t s_ord[32][40];
    std::uint8_t* ord = s_ord[threadIdx.x];

    float r0 = a.row_sums_4[0];
    float r1 = a.row_sums_4[1];
    float r2 = a.row_sums_4[2];
    float r3 = a.row_sums_4[3];
    // Normalize B1_CD1 expected counts by original zone capacity so remaining capacity r_z
    // is NOT double-counted as r_z^2 during sequential without-replacement sampling.
    const float inv_r0 = 1.0F / fmaxf(r0, 1.0F);
    const float inv_r1 = 1.0F / fmaxf(r1, 1.0F);
    const float inv_r2 = 1.0F / fmaxf(r2, 1.0F);
    const float inv_r3 = 1.0F / fmaxf(r3, 1.0F);
    std::uint8_t* wout = a.worlds_out + static_cast<Sz>(kw) * 148U;
    U64 st = search_sm64(
        search_sm64(a.rng_seed) ^ search_sm64(static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL)
    );

    // World-keyed Fisher-Yates permutation over all 37 faces (eliminates order bias onto
    // Honors 27..33 and Red-5s 34..36; kept in shared memory for guaranteed STACK: 0).
    for (int i = 0; i < 37; ++i) {
        ord[i] = static_cast<std::uint8_t>(i);
    }
    for (int i = 36; i > 0; --i) {
        st = search_sm64(st);
        const int j = static_cast<int>(st % static_cast<U64>(i + 1));
        const std::uint8_t tmp = ord[i];
        ord[i] = ord[j];
        ord[j] = tmp;
    }

    for (int pos = 0; pos < 37; ++pos) {
        const int f = static_cast<int>(ord[pos]);
        const int copies = static_cast<int>(a.col_sums_37[f] + 0.5F);
        int c0 = 0;
        int c1 = 0;
        int c2 = 0;
        int c3 = 0;
        const float p0 = (a.b1_probs_4x37 != nullptr)
            ? powf(fmaxf(a.b1_probs_4x37[0 * 37 + f] * inv_r0, 1.0e-5F), a.inv_temp)
            : 1.0F;
        const float p1 = (a.b1_probs_4x37 != nullptr)
            ? powf(fmaxf(a.b1_probs_4x37[1 * 37 + f] * inv_r1, 1.0e-5F), a.inv_temp)
            : 1.0F;
        const float p2 = (a.b1_probs_4x37 != nullptr)
            ? powf(fmaxf(a.b1_probs_4x37[2 * 37 + f] * inv_r2, 1.0e-5F), a.inv_temp)
            : 1.0F;
        const float p3 = (a.b1_probs_4x37 != nullptr)
            ? powf(fmaxf(a.b1_probs_4x37[3 * 37 + f] * inv_r3, 1.0e-5F), a.inv_temp)
            : 1.0F;
        const bool ok0 = (a.forbid_4x37_opt == nullptr || a.forbid_4x37_opt[0 * 37 + f] == 0U);
        const bool ok1 = (a.forbid_4x37_opt == nullptr || a.forbid_4x37_opt[1 * 37 + f] == 0U);
        const bool ok2 = (a.forbid_4x37_opt == nullptr || a.forbid_4x37_opt[2 * 37 + f] == 0U);
        const bool ok3 = (a.forbid_4x37_opt == nullptr || a.forbid_4x37_opt[3 * 37 + f] == 0U);

        // Exact 14-subset Hall marriage supply over remaining shuffled faces ord[pos+1..36].
        int fut1 = 0, fut2 = 0, fut3 = 0, fut4 = 0, fut5 = 0, fut6 = 0, fut7 = 0;
        int fut8 = 0, fut9 = 0, fut10 = 0, fut11 = 0, fut12 = 0, fut13 = 0, fut14 = 0;
        if (a.forbid_4x37_opt != nullptr && copies > 0) {
            for (int p2i = pos + 1; p2i < 37; ++p2i) {
                const int ff = static_cast<int>(ord[p2i]);
                const int cf = static_cast<int>(a.col_sums_37[ff] + 0.5F);
                if (cf <= 0) {
                    continue;
                }
                const int am = ((a.forbid_4x37_opt[0 * 37 + ff] == 0U) ? 1 : 0) |
                    ((a.forbid_4x37_opt[1 * 37 + ff] == 0U) ? 2 : 0) |
                    ((a.forbid_4x37_opt[2 * 37 + ff] == 0U) ? 4 : 0) |
                    ((a.forbid_4x37_opt[3 * 37 + ff] == 0U) ? 8 : 0);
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
            float w0 = (r0 > 0.5F && ok0) ? (r0 * p0) : 0.0F;
            float w1 = (r1 > 0.5F && ok1) ? (r1 * p1) : 0.0F;
            float w2 = (r2 > 0.5F && ok2) ? (r2 * p2) : 0.0F;
            float w3 = (r3 > 0.5F && ok3) ? (r3 * p3) : 0.0F;
            if (a.forbid_4x37_opt != nullptr) {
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
                    if ((hall_m & 1) == 0) {
                        w0 = 0.0F;
                    }
                    if ((hall_m & 2) == 0) {
                        w1 = 0.0F;
                    }
                    if ((hall_m & 4) == 0) {
                        w2 = 0.0F;
                    }
                    if ((hall_m & 8) == 0) {
                        w3 = 0.0F;
                    }
                }
            }
            float tot = w0 + w1 + w2 + w3;
            if (tot <= 0.0F) {
                w0 = (r0 > 0.5F) ? (r0 * p0) : 0.0F;
                w1 = (r1 > 0.5F) ? (r1 * p1) : 0.0F;
                w2 = (r2 > 0.5F) ? (r2 * p2) : 0.0F;
                w3 = (r3 > 0.5F) ? (r3 * p3) : 0.0F;
                tot = w0 + w1 + w2 + w3;
            }
            st = search_sm64(st);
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
            } else if (r3 > 0.5F) {
                picked = 3;
            } else if (r2 > 0.5F) {
                picked = 2;
            } else if (r1 > 0.5F) {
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
    }
}

}  // namespace hydra3::v72
