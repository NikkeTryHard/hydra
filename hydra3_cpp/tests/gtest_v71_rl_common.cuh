#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"

#ifndef HYDRA3_TEST_ASSETS_DIR
#define HYDRA3_TEST_ASSETS_DIR "mahcu/assets"
#endif

namespace hydra3::v71::test_rl {

using Arch = V71SemiMdpArchive;
using i8 = std::int8_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using Vf = std::vector<float>;
using Vd = std::vector<double>;
using Vu8 = std::vector<u8>;
inline constexpr auto kFp32 = PrecisionMode::Fp32;
inline constexpr std::nullptr_t N = nullptr;

template <typename T>
inline std::size_t sz(T n) noexcept {
    return static_cast<std::size_t>(n);
}

inline float F(double x) noexcept {
    return static_cast<float>(x);
}

inline bool near(double a, double b, double t = 1e-5) noexcept {
    return std::fabs(a - b) < t;
}

template <typename T>
inline void h2d(T* d, const std::type_identity_t<std::vector<T>>& s) {
    hydra3::cuda_check(
        cudaMemcpy(d, s.data(), s.size() * sizeof(T), cudaMemcpyHostToDevice),
        "h2d"
    );
}

template <typename T>
inline std::vector<T> d2h(const T* s, std::size_t n) {
    hydra3::cuda_check(cudaDeviceSynchronize(), "v71_rl sync");
    std::vector<T> o(n);
    hydra3::cuda_check(cudaMemcpy(o.data(), s, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return o;
}

inline hydra3::GpuArena dev_f(const Vf& h) {
    hydra3::GpuArena b(h.size() * 4U);
    h2d(b.at<float>(0U), h);
    return b;
}

inline Arch loss_arch(const Vu8& lc, const Vu8& ch, const Vf& olp, const Vf& aw) {
    std::vector<u32> off(lc.size());
    std::exclusive_scan(lc.begin(), lc.end(), off.begin(), 0U);
    Arch a(static_cast<u32>(lc.size()), std::accumulate(lc.begin(), lc.end(), 0U), 1);
    h2d(a.offsets, off);
    h2d(a.legal_count, lc);
    h2d(a.chosen_idx, ch);
    h2d(a.old_logp, olp);
    h2d(a.actor_weight, aw);
    return a;
}

template <typename T>
inline double softmax_ref(const T* z, int n, Vd& p) {
    p.resize(sz(n));
    const auto mx = static_cast<double>(*std::max_element(z, z + n));
    double se = 0.0;
    for (int k = 0; k < n; ++k) {
        se += (p[sz(k)] = std::exp(static_cast<double>(z[k]) - mx));
    }
    for (double& x : p) {
        x /= se;
    }
    return mx + std::log(std::max(se, 1.0e-300));
}

inline double util_c(const float* p4, float lam) noexcept {
    return double{V71GrpMarkovTable::centered_utility({p4[0], p4[1], p4[2], p4[3]}, lam)};
}

struct RmDir {
    std::filesystem::path p;

    ~RmDir() {
        std::error_code e;
        std::filesystem::remove_all(p, e);
    }
};

inline kernels::V71RlAdvViews adv_vw(const Arch& a, bool kg = false) noexcept {
    const std::int32_t *h = a.traj_head, *p = a.prev_dec;
    const u8 *l = a.legal_count, *r = a.round_id, *f = a.step_flags, *s = a.seat, *k = a.d_ranks4;
    const float *ov = a.old_value4, *kp = kg ? a.kyoku_term_p4 : N;
    float *v = a.adv, *t = a.ret_v4, *w = a.actor_weight, *c = a.critic_weight, *g = a.d_sigma_sp;
    return {h, p, l, r, f, N, s, ov, kp, k, v, t, w, c, g};
}

inline std::pair<Vf, Vf> run_loss(
    const kernels::V71RlLossConfig& c,
    const Arch& a,
    const float* z,
    int f = 0
) {
    hydra3::GpuArena dl = dev_f(Vf(sz(c.cand_cap), -99.0F));
    hydra3::GpuArena m(sz(kRlLossMetricCount) * 4U);
    const u32* o = a.offsets;
    const u8 *l = a.legal_count, *ch = a.chosen_idx, *w = a.is_win_choice, *k = a.ent_category;
    const float *ol = a.old_logp, *av = a.adv, *aw = a.actor_weight;
    const float *ap = (f & 1) ? a.anchor_cand_logp : N, *ep = (f & 2) ? a.ema_cand_logp : N;
    auto *dp = dl.at<float>(0U), *mp = m.at<float>(0U);
    kernels::V71RlLossViews v{z, o, l, ch, w, k, ol, av, aw, ap, ep, N, N, N, dp, N, mp};
    kernels::launch_v71_rl_dapo_cispo_kl_loss(c, v);
    return {d2h(dp, sz(c.cand_cap)), d2h(mp, sz(kRlLossMetricCount))};
}

inline void run_gather(
    const Arch& s,
    const Arch& d,
    const u32* ix,
    float* dt,
    kernels::V71MbGatherConfig c
) {
    const u8 *sp = s.packed_tokens, *sl = s.legal_count, *sc = s.chosen_idx, *sw = s.is_win_choice;
    const i8* sd = s.desc_i8;
    const u32* so = s.offsets;
    const float *ol = s.old_logp, *av = s.adv, *aw = s.actor_weight, *an = s.anchor_cand_logp;
    float *o2 = d.old_logp, *a2 = d.adv, *w2 = d.actor_weight, *n2 = d.anchor_cand_logp;
    u32 *df = d.offsets, *tc = d.d_cursors, *ov = d.d_cursors + 1;
    u8 *dl = d.legal_count, *dc = d.chosen_idx, *dw = d.is_win_choice;
    i8* dd = d.desc_i8;
    kernels::V71MbGatherViews g{ix, sp, sd, so, sl, sc, sw, N,  ol, av, aw, N,  N,
                                an, N,  N,  N,  N,  N,  dt, dd, df, dl, dc, dw, N,
                                o2, a2, w2, N,  N,  n2, N,  N,  N,  N,  N,  tc, ov};
    kernels::launch_v71_gather_unpack_mb(c, g);
}

}  // namespace hydra3::v71::test_rl
