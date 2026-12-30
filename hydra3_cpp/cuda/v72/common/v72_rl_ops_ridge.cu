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
#include "v72_rl_ops_kernels.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

float v72_solve_vr2_ridge_corr(
    const double* gram,
    int dim,
    float* w_out,
    float max_abs_w,
    double corr_ridge
) {
    if (w_out == nullptr || dim <= 0 || dim > kV72Vr2RidgeDim) {
        return 0.0F;
    }
    for (int i = 0; i < dim; ++i) {
        w_out[i] = 0.0F;
    }
    if (gram == nullptr) {
        return 0.0F;
    }
    const double n = gram[dim * dim + dim];
    if (!std::isfinite(n) || n < 16.0) {
        return 0.0F;
    }

    int act[kV72Vr2RidgeDim]{};
    double d[kV72Vr2RidgeDim]{};
    int m = 0;
    for (int f = 0; f < dim; ++f) {
        const double aff = gram[f * dim + f];
        if (std::isfinite(aff) && aff > 1.0e-12) {
            act[m] = f;
            d[m] = std::sqrt(aff);
            ++m;
        }
    }
    if (m == 0) {
        return 0.0F;
    }

    const double base_ridge = std::max(corr_ridge, 1.0e-9);
    double r_mat[kV72Vr2RidgeDim][kV72Vr2RidgeDim]{};
    double bn[kV72Vr2RidgeDim]{};
    for (int i = 0; i < m; ++i) {
        const int fi = act[i];
        const double bi = gram[dim * dim + fi];
        bn[i] = std::isfinite(bi) ? (bi / d[i]) : 0.0;
        for (int j = 0; j < m; ++j) {
            const int fj = act[j];
            const double aij = gram[fi * dim + fj];
            const double aji = gram[fj * dim + fi];
            const double sym =
                0.5 * ((std::isfinite(aij) ? aij : 0.0) + (std::isfinite(aji) ? aji : 0.0));
            r_mat[i][j] = (i == j) ? (1.0 + base_ridge) : (sym / (d[i] * d[j]));
        }
    }

    double l_mat[kV72Vr2RidgeDim][kV72Vr2RidgeDim]{};
    bool chol_ok = false;
    for (int attempt = 0; attempt < 3 && !chol_ok; ++attempt) {
        if (attempt > 0) {
            const double bump = (attempt == 1) ? 1.0e-2 : 1.0e-1;
            for (int i = 0; i < m; ++i) {
                r_mat[i][i] += bump;
            }
        }
        chol_ok = true;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = r_mat[i][j];
                for (int k = 0; k < j; ++k) {
                    s -= l_mat[i][k] * l_mat[j][k];
                }
                if (i == j) {
                    if (!(s > 1.0e-15)) {
                        chol_ok = false;
                        break;
                    }
                    l_mat[i][j] = std::sqrt(s);
                } else {
                    l_mat[i][j] = s / l_mat[j][j];
                }
            }
            if (!chol_ok) {
                break;
            }
        }
    }
    if (!chol_ok) {
        return 0.0F;
    }

    double z[kV72Vr2RidgeDim]{};
    for (int i = 0; i < m; ++i) {
        double s = bn[i];
        for (int k = 0; k < i; ++k) {
            s -= l_mat[i][k] * z[k];
        }
        z[i] = s / l_mat[i][i];
    }
    double y[kV72Vr2RidgeDim]{};
    for (int i = m - 1; i >= 0; --i) {
        double s = z[i];
        for (int k = i + 1; k < m; ++k) {
            s -= l_mat[k][i] * y[k];
        }
        y[i] = s / l_mat[i][i];
    }

    double l2_sq = 0.0;
    const double cap = static_cast<double>(max_abs_w > 0.0F ? max_abs_w : 4.0F);
    for (int i = 0; i < m; ++i) {
        double wi = y[i] / d[i];
        if (!std::isfinite(wi)) {
            wi = 0.0;
        }
        if (wi > cap) {
            wi = cap;
        } else if (wi < -cap) {
            wi = -cap;
        }
        w_out[act[i]] = static_cast<float>(wi);
        l2_sq += wi * wi;
    }
    return static_cast<float>(std::sqrt(l2_sq));
}

float v72_solve_aivat_ridge_20(
    const double gram421[kV72AivatGramDoubles],
    float w_out[kV72AivatChannels],
    float max_abs_w
) {
    return v72_solve_vr2_ridge_corr(gram421, kV72AivatChannels, w_out, max_abs_w, 0.002);
}

}  // namespace hydra3::v72
