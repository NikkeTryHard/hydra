#include "tests/unified_tenpai_dfa_host/host_tests.hpp"

namespace hydra3_tpu_tests::unified_tenpai_dfa_host {

void enumerate_rec(EnumContext& ctx, int idx, int rem, double prod_w) {
    if (rem == 0) {
        ++ctx.total_enumerated;
        const bool gt = ground_truth_tenpai(*ctx.tb, ctx.cur, ctx.rc_o);
        const bool got = ctx.dfa->accepts(ctx.cur, ctx.rc_o);
        if (got && !gt) {
            ++ctx.fp;
        } else if (!got && gt) {
            ++ctx.fn;
        }
        if (gt) {
            BruteHand bh;
            std::memcpy(bh.key.h.data(), ctx.cur, kTileFaces);
            bh.boltz_w = prod_w;
            const int mc = 4 - (ctx.rc_o - 1) / 3;
            bh.wait_cnt = std::popcount(tenpai_mask_u8(*ctx.tb, ctx.cur, mc));
            bh.is_chii = (ctx.rc_o == 13) && is_chiitoi_tenpai(ctx.cur);
            bh.is_std = is_std_tenpai_ground_truth(*ctx.tb, ctx.cur);
            ctx.tenpai_hands.push_back(bh);
        }
        return;
    }
    if (idx == ctx.n_active || rem > ctx.suffix_cap[idx]) {
        return;
    }
    const int face = ctx.active_faces[idx];
    const int max_c = std::min(static_cast<int>(ctx.avail[face]), rem);
    const double b = ctx.odds[face];
    double pw = 1.0;
    for (int c = 0; c <= max_c; ++c) {
        if (rem - c <= ctx.suffix_cap[idx + 1]) {
            ctx.cur[face] = static_cast<std::uint8_t>(c);
            enumerate_rec(ctx, idx + 1, rem - c, prod_w * pw);
        }
        pw *= b;
    }
    ctx.cur[face] = 0U;
}

bool solve_linear_system(int n, double a[16][16], double b[16], double x[16]) noexcept {
    double aug[16][17] = {};
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            aug[i][j] = a[i][j];
        }
        aug[i][n] = b[i];
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_abs = std::fabs(aug[col][col]);
        for (int row = col + 1; row < n; ++row) {
            const double v = std::fabs(aug[row][col]);
            if (v > max_abs) {
                max_abs = v;
                piv = row;
            }
        }
        if (max_abs < 1.0e-18 || !std::isfinite(max_abs)) {
            return false;
        }
        if (piv != col) {
            for (int j = col; j <= n; ++j) {
                std::swap(aug[col][j], aug[piv][j]);
            }
        }
        const double diag = aug[col][col];
        for (int row = col + 1; row < n; ++row) {
            const double factor = aug[row][col] / diag;
            aug[row][col] = 0.0;
            for (int j = col + 1; j <= n; ++j) {
                aug[row][j] -= factor * aug[col][j];
            }
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double rhs = aug[i][n];
        for (int j = i + 1; j < n; ++j) {
            rhs -= aug[i][j] * x[j];
        }
        x[i] = rhs / aug[i][i];
        if (!std::isfinite(x[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::unified_tenpai_dfa_host
