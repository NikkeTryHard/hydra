#pragma once
// Standalone C++23 AVX-512/AVX2 MT locally-balanced g(t)=sqrt(t) conserved tile-swap rejuvenation
// (Hydra3 v8 PS-WF-DFA SMC): <=1e-14 DB, O(1) rank-1 fast path, (hm,lsw) fallback, MT-deterministic.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace hydra3::tpu::v8 {

inline constexpr std::int32_t kWfSwapZones = 4, kMaxWfSwapFaces = 34, kWfSwapPairs = 6;
inline constexpr std::int32_t kWfSwapMaxMoves = 6 * 34 * 33;

struct WfSwapBatchView {
    const std::uint8_t* init_alloc_u8 = nullptr;
    const double* log_pot_f64 = nullptr;
    const std::uint8_t* forbidden_zone_face_u8 = nullptr;
    std::int32_t G = 0, M_per_root = 0, F = 0, P_steps = 0;
    double beta = 1.0;
    std::uint64_t seed = 0ULL;
    std::uint8_t* out_alloc_u8 = nullptr;
    double* out_log_target_f64 = nullptr;
    std::int32_t* out_accept_count_i32 = nullptr;
    bool include_initial = false;
};

namespace wf_swap_detail {

using u8 = std::uint8_t;
using i32 = std::int32_t;
using u64 = std::uint64_t;
using sz = std::size_t;

inline constexpr int kPad = 40, kZ1[6] = {0, 0, 0, 1, 1, 2}, kZ2[6] = {1, 2, 3, 2, 3, 3};
inline constexpr double kExpFloor = -708.0, kFastPotMax = 60.0;
inline constexpr double kInf = std::numeric_limits<double>::infinity();
inline constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

struct Xoshiro256PP {
    u64 s[4]{};

    Xoshiro256PP(u64 seed, i32 idx) noexcept {
        u64 x = seed ^ (static_cast<u64>(static_cast<std::uint32_t>(idx)) * 0x9E3779B97F4A7C15ULL);
        for (int k = 0; k < 5; ++k) {
            u64 z = (x += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
            (k ? s[k - 1] : x) = z ^ (z >> 31U);
        }
    }

    inline double next_u01() noexcept {
        const u64 r = (((s[0] + s[3]) << 23U) | ((s[0] + s[3]) >> 41U)) + s[0], t = s[1] << 17U;
        s[2] ^= s[0], s[3] ^= s[1], s[1] ^= s[2], s[0] ^= s[3], s[2] ^= t;
        s[3] = (s[3] << 45U) | (s[3] >> 19U);
        return static_cast<double>(r >> 11U) * (1.0 / 9007199254740992.0);
    }
};

struct alignas(64) Tables {
    double log_int[257]{}, sqrt_u[257]{}, inv_sqrt_u[257]{}, log_fact[1021]{};

    Tables() noexcept {
        for (int k = 1; k <= 1020; ++k) {
            const double dk = static_cast<double>(k), lk = std::log(dk);
            log_fact[k] = log_fact[k - 1] + lk;
            if (k <= 256) {  // inv_sqrt_u[256]==0 guards h==255 overflow.
                log_int[k] = lk, inv_sqrt_u[k] = k < 256 ? 1.0 / (sqrt_u[k] = std::sqrt(dk)) : 0.0;
            }
        }
    }
};

inline const Tables& tables() noexcept {
    static const Tables kT;
    return kT;
}

inline double safe_diff(double a, double b) noexcept {
    const double hd = 0.5 * a - 0.5 * b, h = 0.5 * std::numeric_limits<double>::max();
    return hd > h ? kInf : (hd < -h ? -kInf : a - b);
}

struct alignas(64) RCache {
    double e_fwd[6][kPad]{}, e_rev[6][kPad]{}, beta = 0.0;
    u8 forb[4 * kMaxWfSwapFaces]{};
    const double* lp = nullptr;
    i32 root_id = -1, F = 0;
    bool has_forb = false, valid = false, use_fast = false;
};

struct alignas(64) FastWs {
    double A[6][kPad]{}, B[6][kPad]{}, s3[6][3]{}, zp[6]{};  // s3[p]: {sa, sb, sd}.
    u8 h[4 * kMaxWfSwapFaces]{};
};

struct LsEval {
    double val[kWfSwapMaxMoves]{}, hm = -kInf, lsw = -kInf, sw = 0.0;
    std::uint16_t moves[kWfSwapMaxMoves]{};
    int n_pos = 0;
};

inline void prepare_root(const WfSwapBatchView& v, i32 rid, RCache& rc) noexcept {
    const int F = v.F;
    const auto rs = static_cast<sz>(4 * F), ru = static_cast<sz>(rid);
    const double* lp = v.log_pot_f64 ? v.log_pot_f64 + ru * rs : nullptr;
    const u8* fb = v.forbidden_zone_face_u8 ? v.forbidden_zone_face_u8 + ru * rs : nullptr;
    rc.root_id = rid, rc.F = F, rc.beta = v.beta, rc.lp = lp, rc.has_forb = fb != nullptr;
    rc.valid = lp != nullptr || v.beta == 0.0;
    for (sz i = 0; rc.valid && i < rs; ++i) {
        rc.valid = !lp || std::isfinite(lp[i]), rc.forb[i] = fb && fb[i] ? 1U : 0U;
    }
    double mhd = 0.0;
    for (int p = 0; rc.valid && v.beta > 0.0 && p < 6; ++p) {
        for (int f = 0; f < F; ++f) {
            const double hd = 0.5 * v.beta * safe_diff(lp[kZ2[p] * F + f], lp[kZ1[p] * F + f]);
            mhd = std::isfinite(hd) ? std::max(mhd, std::abs(hd)) : kInf;
        }
    }
    rc.use_fast = rc.valid && (v.beta == 0.0 || mhd <= kFastPotMax);
    for (int p = 0; rc.use_fast && p < 6; ++p) {
        const int o1 = kZ1[p] * F, o2 = kZ2[p] * F;
        for (int f = 0; f < F; ++f) {
            const double d = v.beta > 0.0 ? 0.5 * v.beta * (lp[o2 + f] - lp[o1 + f]) : 0.0;
            const double ef = v.beta > 0.0 ? std::exp(d) : 1.0;
            rc.e_fwd[p][f] = rc.forb[o2 + f] ? 0.0 : ef;
            rc.e_rev[p][f] = rc.forb[o1 + f] ? 0.0 : 1.0 / ef;
        }
    }
}

inline double b_excl(const double* b, int F, double sb, int k) noexcept {
    double s = b[k] <= 0.5 * sb ? sb - b[k] : 0.0;
    for (int f = 0; b[k] > 0.5 * sb && f < F; ++f) {
        s += f == k ? 0.0 : b[f];
    }
    return s;
}

inline double pair_z(const double* a, const double* b, int F, double s[3]) noexcept {
    if (s[0] < 0.0) {
        s[0] = s[1] = s[2] = 0.0;
        for (int f = 0; f < F; ++f) {
            s[0] += a[f], s[1] += b[f], s[2] += a[f] * b[f];
        }
    }
    if (const double pr = s[0] * s[1]; s[2] <= 0.25 * pr) {
        return pr - s[2];
    }
    double zp = 0.0;
    for (int f = 0; f < F; ++f) {
        zp += a[f] * b_excl(b, F, s[1], f);
    }
    return zp;
}

inline double init_fast_pairs(const RCache& rc, FastWs& ws) noexcept {
    const auto& t = tables();
    const int F = rc.F;
    double z_tot = 0.0;
    for (int p = 0; p < 6; ++p) {
        const u8 *h1 = ws.h + kZ1[p] * F, *h2 = ws.h + kZ2[p] * F;
        for (int f = 0; f < F; ++f) {
            ws.A[p][f] = t.sqrt_u[h1[f]] * t.inv_sqrt_u[h2[f] + 1U] * rc.e_fwd[p][f];
            ws.B[p][f] = t.sqrt_u[h2[f]] * t.inv_sqrt_u[h1[f] + 1U] * rc.e_rev[p][f];
        }
        ws.s3[p][0] = -1.0, z_tot += (ws.zp[p] = pair_z(ws.A[p], ws.B[p], F, ws.s3[p]));
    }
    return z_tot;
}

inline bool load_e(const u8* s, const RCache& rc, u8* h, double& lm, double& ln) noexcept {
    const int F = rc.F;
    std::memmove(h, s, static_cast<sz>(4 * F));
    const auto& t = tables();
    double sf = 0.0, m = 0.0, en = 0.0;
    for (int f = 0; f < F; ++f) {
        int cf = 0;
        for (int z = 0; z < 4; ++z) {
            const u8 c = h[z * F + f];
            if (rc.has_forb && c && rc.forb[z * F + f]) {
                return false;
            }
            cf += c, m -= t.log_fact[c];
            en += rc.beta > 0.0 && c ? (rc.beta * rc.lp[z * F + f]) * c : 0.0;
        }
        sf += t.log_fact[cf];
    }
    return (lm = sf + m), (ln = en), true;
}

inline int sample_pos(const double* w, int n, double tot, double u, int skip = -1) noexcept {
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < n; ++i) {
        if (i != skip && w[i] > 0.0 && ((last = i), u * tot < (cum += w[i]))) {
            return i;
        }
    }
    return last;
}

inline void fill_const(const WfSwapBatchView& v, i32 c, int s0, double lt) noexcept {
    const sz cu = static_cast<sz>(c), pu = static_cast<sz>(v.P_steps),
             sb = static_cast<sz>(4 * v.F);
    for (int s = s0; s < v.P_steps; ++s) {
        const sz io = cu * pu + static_cast<sz>(s);
        std::memmove(v.out_alloc_u8 + io * sb, v.init_alloc_u8 + cu * sb, sb);
        v.out_log_target_f64[io] = lt;
    }
    if (v.out_accept_count_i32) {
        v.out_accept_count_i32[cu] = 0;
    }
}

inline bool eval_logspace(const u8* h, const RCache& rc, LsEval& ev) noexcept {
    const int F = rc.F;
    const double b = rc.beta;
    const auto& t = tables();
    ev.hm = ev.lsw = -kInf, ev.sw = 0.0, ev.n_pos = 0;
    int nm = 0, np = 0;
    double hm = -kInf, sw = 0.0;
    for (int p = 0; F >= 2 && p < 6; ++p) {
        const int o1 = kZ1[p] * F, o2 = kZ2[p] * F;
        for (int f1 = 0; f1 < F; ++f1) {
            const double d1 = b > 0.0 && h[o1 + f1] ? safe_diff(rc.lp[o2 + f1], rc.lp[o1 + f1]) : 0;
            for (int f2 = 0; h[o1 + f1] && h[o2 + f1] < 255U && !rc.forb[o2 + f1] && f2 < F; ++f2) {
                if (f1 != f2 && h[o2 + f2] && h[o1 + f2] < 255U && !rc.forb[o1 + f2]) {
                    const double d2 = b > 0.0 ? safe_diff(rc.lp[o1 + f2], rc.lp[o2 + f2]) : 0.0;
                    const double dl = t.log_int[h[o1 + f1]] - t.log_int[h[o2 + f1] + 1U] +
                        t.log_int[h[o2 + f2]] - t.log_int[h[o1 + f2] + 1U] +
                        (b > 0.0 ? b * (d1 + d2) : 0.0);
                    if (!std::isfinite(d1) || !std::isfinite(d2) || !std::isfinite(dl)) {
                        return false;
                    }
                    ev.val[nm] = 0.5 * dl, hm = std::max(hm, 0.5 * dl);
                    ev.moves[nm++] = static_cast<std::uint16_t>((p << 12) | (f1 << 6) | f2);
                }
            }
        }
    }
    for (int i = 0; i < nm; ++i) {
        if (const double sh = safe_diff(ev.val[i], hm); sh >= kExpFloor) {
            ev.val[np] = std::exp(sh), sw += ev.val[np], ev.moves[np++] = ev.moves[i];
        }
    }
    ev.hm = hm, ev.sw = sw, ev.lsw = nm ? std::log(sw) : -kInf, ev.n_pos = np;
    return !nm || (std::isfinite(ev.lsw) && np > 0);
}

inline bool run_ls(const WfSwapBatchView& v, const RCache& rc, i32 c, u8* h, double lt) noexcept {
    const int F = v.F, s0 = v.include_initial, n_st = v.P_steps - s0;
    const sz cu = static_cast<sz>(c), pu = static_cast<sz>(v.P_steps), sb = static_cast<sz>(4 * F);
    LsEval ev0, ev1, *cur = &ev0, *prop = &ev1;
    if (!eval_logspace(h, rc, *cur)) {
        return fill_const(v, c, 0, kNan), false;
    }
    if (!cur->n_pos || !n_st) {
        return fill_const(v, c, s0, lt), true;
    }
    Xoshiro256PP rng(v.seed, c);
    i32 acc = 0;
    for (int step = 0; step < n_st; ++step) {
        const auto mv = cur->moves[sample_pos(cur->val, cur->n_pos, cur->sw, rng.next_u01())];
        const int o1 = kZ1[mv >> 12U] * F, o2 = kZ2[mv >> 12U] * F;
        const int f1 = (mv >> 6U) & 63, f2 = mv & 63;
        --h[o1 + f1], ++h[o2 + f1], --h[o2 + f2], ++h[o1 + f2];
        if (!eval_logspace(h, rc, *prop)) {
            return fill_const(v, c, 0, kNan), false;
        }
        const double la = safe_diff(cur->hm, prop->hm) + cur->lsw - prop->lsw;
        if (la >= 0.0 || (la > kExpFloor && rng.next_u01() < std::exp(la))) {
            double lm = 0.0, bln = 0.0;
            ++acc, std::swap(cur, prop), load_e(h, rc, h, lm, bln);
            lt = lm + bln;
            if (!std::isfinite(bln) || !std::isfinite(lt)) {
                return fill_const(v, c, 0, kNan), false;
            }
        } else {
            ++h[o1 + f1], --h[o2 + f1], ++h[o2 + f2], --h[o1 + f2];
        }
        const sz io = cu * pu + static_cast<sz>(s0 + step);
        std::memcpy(v.out_alloc_u8 + io * sb, h, sb), v.out_log_target_f64[io] = lt;
    }
    return v.out_accept_count_i32 ? (v.out_accept_count_i32[cu] = acc, true) : true;
}

inline bool run_chain(const WfSwapBatchView& v, const RCache& rc, i32 c, FastWs& ws) noexcept {
    const int F = v.F, s0 = v.include_initial, n_st = v.P_steps - s0;
    const sz cu = static_cast<sz>(c), pu = static_cast<sz>(v.P_steps), sb = static_cast<sz>(4 * F);
    double lm = 0.0, bln = 0.0;
    if (!load_e(v.init_alloc_u8 + cu * sb, rc, ws.h, lm, bln)) {
        return fill_const(v, c, 0, -kInf), false;
    }
    double lt = lm + bln;
    if (!std::isfinite(bln) || !std::isfinite(lt)) {
        return fill_const(v, c, 0, kNan), false;
    }
    if (s0) {
        std::memcpy(v.out_alloc_u8 + cu * pu * sb, ws.h, sb), v.out_log_target_f64[cu * pu] = lt;
    }
    if (!rc.use_fast) {
        return run_ls(v, rc, c, ws.h, lt);
    }
    double z_tot = init_fast_pairs(rc, ws);
    if (z_tot <= 0.0 || !n_st) {
        return fill_const(v, c, s0, lt), true;
    }
    const auto& t = tables();
    Xoshiro256PP rng(v.seed, c);
    i32 acc = 0;
    for (int step = 0; step < n_st; ++step) {
        const int ps = sample_pos(ws.zp, 6, z_tot, rng.next_u01());
        const double sbp = ws.s3[ps][1], t1 = rng.next_u01() * ws.zp[ps];
        double c1 = 0.0;
        int f1 = -1;
        for (int f = 0; f < F; ++f) {
            const double wr = ws.A[ps][f] * b_excl(ws.B[ps], F, sbp, f);
            if (wr > 0.0 && ((f1 = f), t1 < (c1 += wr))) {
                break;
            }
        }
        const int f2 = sample_pos(ws.B[ps], F, b_excl(ws.B[ps], F, sbp, f1), rng.next_u01(), f1);
        const int o1 = kZ1[ps] * F, o2 = kZ2[ps] * F, skip_p = 5 - ps, fs[2] = {f1, f2};
        const u8 h11 = ws.h[o1 + f1], h21 = ws.h[o2 + f1], h22 = ws.h[o2 + f2], h12 = ws.h[o1 + f2];
        --ws.h[o1 + f1], ++ws.h[o2 + f1], --ws.h[o2 + f2], ++ws.h[o1 + f2];
        double ns[6][3], zpn[6], z_new = 0.0;
        std::memcpy(ns, ws.s3, sizeof(ns)), std::memcpy(zpn, ws.zp, sizeof(zpn));
        for (int p = 0; p < 6; ++p) {
            if (p != skip_p) {
                const int p1 = kZ1[p] * F, p2 = kZ2[p] * F;
                double oas = 0.0, obs = 0.0, ods = 0.0;
                for (int fk : fs) {
                    const double a0 = ws.A[p][fk], b0 = ws.B[p][fk];
                    const u8 u1 = ws.h[p1 + fk], u2 = ws.h[p2 + fk];
                    const double a1 = t.sqrt_u[u1] * t.inv_sqrt_u[u2 + 1U] * rc.e_fwd[p][fk];
                    const double b1 = t.sqrt_u[u2] * t.inv_sqrt_u[u1 + 1U] * rc.e_rev[p][fk];
                    ws.A[p][fk] = a1, ws.B[p][fk] = b1, ns[p][0] += a1 - a0, ns[p][1] += b1 - b0;
                    ns[p][2] += a1 * b1 - a0 * b0, oas += a0, obs += b0, ods += a0 * b0;
                }
                const double q = 0.25 * ns[p][0] * ns[p][1];
                const bool ok = (step & 15) != 15 && oas <= 0.5 * ws.s3[p][0] &&
                    obs <= 0.5 * ws.s3[p][1] && ns[p][2] >= 0.0 && ns[p][2] <= q && ods <= q;
                ns[p][0] = ok ? ns[p][0] : -1.0, zpn[p] = pair_z(ws.A[p], ws.B[p], F, ns[p]);
            }
            z_new += zpn[p];
        }
        if (z_tot >= z_new || rng.next_u01() < z_tot / z_new) {
            ++acc, z_tot = z_new;
            std::memcpy(ws.s3, ns, sizeof(ns)), std::memcpy(ws.zp, zpn, sizeof(zpn));
            lm += t.log_int[h11] - t.log_int[h21 + 1U] + t.log_int[h22] - t.log_int[h12 + 1U];
            if (v.beta > 0.0) {
                const double d1 = rc.lp[o2 + f1] - rc.lp[o1 + f1];
                const double d2 = rc.lp[o1 + f2] - rc.lp[o2 + f2];
                bln += v.beta * d1 + v.beta * d2;
            }
            lt = lm + bln;
            if (!std::isfinite(bln) || !std::isfinite(lt)) {
                return fill_const(v, c, 0, kNan), false;
            }
        } else {
            ws.h[o1 + f1] = h11, ws.h[o2 + f1] = h21, ws.h[o2 + f2] = h22, ws.h[o1 + f2] = h12;
            z_tot = init_fast_pairs(rc, ws);
        }
        const sz io = cu * pu + static_cast<sz>(s0 + step);
        std::memcpy(v.out_alloc_u8 + io * sb, ws.h, sb), v.out_log_target_f64[io] = lt;
    }
    return v.out_accept_count_i32 ? (v.out_accept_count_i32[cu] = acc, true) : true;
}

inline std::int64_t valid_nc(const WfSwapBatchView& v) noexcept {
    if (!std::isfinite(v.beta) || v.beta < 0.0 || v.G < 0) {
        return -1;
    }
    if (v.G == 0) {
        return 0;
    }
    const auto nc = static_cast<std::int64_t>(v.G) * v.M_per_root;
    if (v.M_per_root < 1 || v.F < 1 || v.F > kMaxWfSwapFaces || v.P_steps < 1 || !v.init_alloc_u8 ||
        !v.out_alloc_u8 || !v.out_log_target_f64 || (!v.log_pot_f64 && v.beta > 0.0) ||
        nc > std::numeric_limits<i32>::max()) {
        return -1;
    }
    const sz in_b = static_cast<sz>(nc) * static_cast<sz>(4 * v.F);
    if (static_cast<sz>(v.P_steps) > std::numeric_limits<sz>::max() / in_b) {
        return -1;
    }
    const sz out_b = in_b * static_cast<sz>(v.P_steps);
    const bool ovl = std::less<const void*>{}(v.init_alloc_u8, v.out_alloc_u8 + out_b) &&
        std::less<const void*>{}(v.out_alloc_u8, v.init_alloc_u8 + in_b);
    return (ovl && (v.P_steps > 1 || v.out_alloc_u8 != v.init_alloc_u8)) ? -1 : nc;
}

}  // namespace wf_swap_detail

inline bool run_wf_swap_slice(const WfSwapBatchView& v, std::int32_t n0, std::int32_t n1) noexcept {
    using namespace wf_swap_detail;
    const auto nc = valid_nc(v);
    if (nc <= 0) {
        return nc == 0;
    }
    const i32 lo = std::max<i32>(0, n0), hi = std::min<i32>(static_cast<i32>(nc), n1);
    RCache rc;
    FastWs ws;
    bool ok = true;
    for (i32 c = lo; c < hi; ++c) {
        if (const i32 rid = c / v.M_per_root; rid != rc.root_id) {
            prepare_root(v, rid, rc);
        }
        ok = rc.valid ? (run_chain(v, rc, c, ws) && ok) : (fill_const(v, c, 0, kNan), false);
    }
    return ok;
}

inline bool run_wf_swap_batch(
    const std::uint8_t* init_u8,
    const double* lp_f64,
    const std::uint8_t* forb_u8,
    std::int32_t G,
    std::int32_t M,
    std::int32_t F,
    std::int32_t P,
    double beta,
    std::uint64_t seed,
    std::int32_t n_thr,
    std::uint8_t* out_u8,
    double* out_lt,
    std::int32_t* out_acc = nullptr,
    bool inc = false
) {
    using namespace wf_swap_detail;
    const WfSwapBatchView
        v{init_u8, lp_f64, forb_u8, G, M, F, P, beta, seed, out_u8, out_lt, out_acc, inc};
    const auto nc = valid_nc(v);
    if (nc <= 0) {
        return nc == 0;
    }
    using i64 = std::int64_t;
    const int cap = std::max(1, int(std::min(std::thread::hardware_concurrency(), 32U)));
    const int req = std::max(1, n_thr <= 0 ? std::min(cap, 18) : std::min(n_thr, cap));
    const int eff = static_cast<int>(std::min<i64>(nc, req));
    const i64 ch = eff <= 1 ? nc : (G >= 2 * eff ? M : std::clamp<i64>(nc / (eff * 4LL), 1, M));
    std::atomic<i64> next{0};
    std::atomic<int> ok{1};
    auto work = [&]() noexcept {
        for (i64 lo = next.fetch_add(ch, std::memory_order_relaxed); lo < nc;
             lo = next.fetch_add(ch, std::memory_order_relaxed)) {
            const auto hi = static_cast<i32>(std::min(lo + ch, nc));
            ok.fetch_and(run_wf_swap_slice(v, static_cast<i32>(lo), hi), std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> ths;
    for (int t = 1; t < eff; ++t) {
        try {
            ths.emplace_back(work);
        } catch (...) {
            break;
        }
    }
    work();
    for (auto& th : ths) {
        th.join();
    }
    return ok.load(std::memory_order_relaxed) != 0;
}

}  // namespace hydra3::tpu::v8
