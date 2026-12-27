// Host test & benchmark for v8_wf_swap_rejuv.hpp: 58-state 4x4 DB (<1e-14, fast/ls/forb/b=0/1e17),
// 128x48x4x34 Mahjong conservation/masks/exact log_target, 1T==8T==18T, fail-closed edges, timing.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "v8_wf_swap_rejuv.hpp"

namespace {

using namespace hydra3::tpu::v8;
namespace d = hydra3::tpu::v8::wf_swap_detail;
using u8 = std::uint8_t;
using i32 = std::int32_t;
using sz = std::size_t;
using S16 = std::array<u8, 16>;
using DbRes = std::pair<double, std::vector<double>>;

void req(bool ok, const char* m) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", m), std::exit(1);
    }
}

double ref_lt(const u8* h, const double* lp, const u8* fb, int F, double b) {
    double lm = 0.0, ln = 0.0;
    for (int f = 0; f < F; ++f) {
        int cf = 0;
        for (int z = 0; z < 4; ++z) {
            const u8 v = h[z * F + f];
            req(!fb || !fb[z * F + f] || !v, "ref mask");
            cf += v, lm -= std::lgamma(v + 1.0), ln += b > 0.0 && v ? (b * lp[z * F + f]) * v : 0.0;
        }
        lm += std::lgamma(cf + 1.0);
    }
    return lm + ln;
}

sz idx_of(const std::vector<S16>& st, const u8* p) {
    S16 s{};
    std::memcpy(s.data(), p, 16);
    const auto it = std::find(st.begin(), st.end(), s);
    return req(it != st.end(), "polytope"), static_cast<sz>(it - st.begin());
}

bool call_b(const WfSwapBatchView& v, i32 nt = 1) {
    const auto& [a, l, f, G, M, F, P, b, s, oa, ol, oc, i] = v;
    return run_wf_swap_batch(a, l, f, G, M, F, P, b, s, nt, oa, ol, oc, i);
}

std::vector<S16> enum_58() {
    constexpr int sup[4] = {2, 2, 1, 1};
    std::vector<S16> out;
    for (sz xy = 0; xy < 256; ++xy) {
        if (const sz x = xy >> 4, a = (xy >> 2) & 3, b = xy & 3; b >= a) {
            S16 s{};
            ++s[a], ++s[b], ++s[4 + (x >> 2)], ++s[8 + (x & 3)];
            int ok = 1;
            for (sz f = 0; f < 4; ++f) {
                const int r = sup[f] - s[f] - s[4 + f] - s[8 + f];
                ok &= r >= 0, s[12 + f] = static_cast<u8>(r < 0 ? 0 : r);
            }
            if (ok) {
                out.push_back(s);
            }
        }
    }
    return req(out.size() == 58U, "58 states"), out;
}

DbRes check_db(const std::vector<S16>& st, const double* lp, const u8* fb, double b, bool fls) {
    const sz n = st.size();
    std::vector<double> lps(n), pi(n), tr(n * n, 0.0);
    double mlp = -d::kInf, zpi = 0.0, mdb = 0.0;
    for (sz i = 0; i < n; ++i) {
        mlp = std::max(mlp, lps[i] = ref_lt(st[i].data(), lp, fb, 4, b));
    }
    for (sz i = 0; i < n; ++i) {
        zpi += (pi[i] = d::safe_diff(lps[i], mlp) >= -700.0 ? std::exp(lps[i] - mlp) : 0.0);
    }
    d::RCache rc;
    d::FastWs ws, wn;
    d::LsEval cur, prop;
    d::prepare_root({nullptr, lp, fb, 1, 1, 4, 1, b}, 0, rc), req(rc.valid, "rc");
    for (sz i = 0; i < n; ++i) {
        double lm = 0.0, ln = 0.0, sm = 0.0;
        pi[i] /= zpi, req(d::load_e(st[i].data(), rc, ws.h, lm, ln), "load");
        auto mv_h = [&](int p, int f1, int f2) {
            const int o1 = d::kZ1[p] * 4, o2 = d::kZ2[p] * 4;
            std::memcpy(wn.h, ws.h, 16);
            --wn.h[o1 + f1], ++wn.h[o2 + f1], --wn.h[o2 + f2], ++wn.h[o1 + f2];
            return idx_of(st, wn.h);
        };
        if (rc.use_fast && !fls) {
            const double z0 = d::init_fast_pairs(rc, ws);
            for (int pk = 0; z0 > 0.0 && pk < 96; ++pk) {
                const int p = pk >> 4, f1 = (pk >> 2) & 3, f2 = pk & 3;
                if (f1 != f2 && ws.A[p][f1] > 0.0 && ws.B[p][f2] > 0.0) {
                    const sz j = mv_h(p, f1, f2);
                    const double z1 = d::init_fast_pairs(rc, wn);
                    const double pr = ws.A[p][f1] * ws.B[p][f2] / z0 * std::min(1.0, z0 / z1);
                    tr[i * n + j] += pr, sm += pr;
                }
            }
        } else {
            req(d::eval_logspace(ws.h, rc, cur), "ls");
            for (int m = 0; m < cur.n_pos; ++m) {
                const auto mv = cur.moves[m];
                const sz j = mv_h(mv >> 12U, (mv >> 6U) & 63, mv & 63);
                req(d::eval_logspace(wn.h, rc, prop), "p");
                const double la = d::safe_diff(cur.hm, prop.hm) + cur.lsw - prop.lsw;
                const double a = la >= 0.0 ? 1.0 : (la > d::kExpFloor ? std::exp(la) : 0.0);
                tr[i * n + j] += cur.val[m] / cur.sw * a, sm += cur.val[m] / cur.sw * a;
            }
        }
        tr[i * n + i] += std::max(0.0, 1.0 - sm);
    }
    for (sz i = 0; i < n; ++i) {
        double rs = 0.0, pp = 0.0;
        for (sz j = 0; j < n; ++j) {
            rs += tr[i * n + j], pp += pi[j] * tr[j * n + i];
            mdb = std::max(mdb, std::abs(pi[i] * tr[i * n + j] - pi[j] * tr[j * n + i]));
        }
        req(std::abs(rs - 1.0) < 1e-14 && std::abs(pp - pi[i]) < 1e-14, "row/stat");
    }
    return req(mdb < 1e-14, "DB"), DbRes{mdb, std::move(tr)};
}

void check_emp(const std::vector<S16>& st, WfSwapBatchView v, const DbRes& r) {
    constexpr i32 kD = 4000;
    const sz n = st.size(), i0 = n / 2U;
    std::vector<u8> in(kD * 16), oa(kD * 16);
    std::vector<double> olt(kD);
    std::vector<int> cnt(n, 0);
    for (sz k = 0; k < kD; ++k) {
        std::memcpy(&in[k * 16], st[i0].data(), 16);
    }
    v.init_alloc_u8 = in.data(), v.out_alloc_u8 = oa.data(), v.out_log_target_f64 = olt.data();
    v.G = 1, v.M_per_root = kD, v.F = 4, v.P_steps = 1, req(call_b(v, 4), "emp");
    for (sz k = 0; k < kD; ++k) {
        ++cnt[idx_of(st, &oa[k * 16])];
    }
    for (sz j = 0; j < n; ++j) {
        const double p = r.second[i0 * n + j], se = std::sqrt(std::max(p * (1.0 - p), 1e-6) / kD);
        req(std::abs(static_cast<double>(cnt[j]) / kD - p) / se < 4.0, "emp < 4*SE");
    }
}

void make_mj(sz G, sz M, std::vector<u8>& in, std::vector<double>& lp, std::vector<u8>& fb) {
    in.assign(G * M * 136, 0U), lp.assign(G * 136, 0.0), fb.assign(G * 136, 0U);
    d::Xoshiro256PP rng(0xCAFE133DULL, 0);
    for (sz g = 0; g < G; ++g) {
        u8 dk[136];
        for (sz i = 0; i < 136; ++i) {
            dk[i] = static_cast<u8>(i / 4), lp[g * 136 + i] = (rng.next_u01() - 0.5) * 1.4;
        }
        auto sh = [&](sz o, sz n) {
            for (sz i = n - 1; i > 0; --i) {
                std::swap(dk[o + i], dk[o + static_cast<sz>(rng.next_u01() * (i + 1))]);
            }
        };
        sh(0, 136);
        for (sz m = 0; m < M; ++m) {
            sh(27, 109);
            for (sz k = 0; k < 109; ++k) {
                ++in[(g * M + m) * 136 + (k < 39 ? k / 13 : 3) * 34 + dk[27 + k]];
            }
        }
        int mk[3]{};
        for (sz zf = 0; zf < 102; ++zf) {
            bool z0 = mk[zf / 34] < 3;
            for (sz m = 0; m < M && z0; ++m) {
                z0 = !in[(g * M + m) * 136 + zf];
            }
            if (z0) {
                fb[g * 136 + zf] = 1U, ++mk[zf / 34];
            }
        }
    }
}

}  // namespace

int main() {
    const auto all58 = enum_58();
    const double lps[] = {.8, -.4, .5, -.1, -.3, .9, -.6, .2, .4, .1, .7, -.8, -.2, -.1, .3, .6};
    const u8 fb4[16] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0};
    std::vector<S16> afb;
    S16 fst{};
    for (const auto& s : all58) {
        if (!s[0] && !s[11]) {
            afb.push_back(s);
        }
        fst = s[0] ? s : fst;
    }
    const auto rf = check_db(all58, lps, nullptr, 1.0, false),
               rls = check_db(all58, lps, nullptr, 1.0, true),
               rfb1 = check_db(afb, lps, fb4, 1.0, false),
               rfb0 = check_db(afb, lps, fb4, 0.0, false);
    double lp308[16], lp17[16]{}, lpt[16]{}, mfl = 0.0;
    for (sz i = 0; i < rf.second.size(); ++i) {
        mfl = std::max(mfl, std::abs(rf.second[i] - rls.second[i]));
    }
    for (int i = 0; i < 16; ++i) {
        lp308[i] = i % 4 == 1 ? -1e308 : 1e308;
    }
    lp17[0] = lp17[10] = 1e17, lp17[5] = lp17[15] = -1e17;
    lpt[0] = lpt[10] = 1e4, lpt[5] = lpt[15] = -1e4;
    const auto rb0 = check_db(all58, lp308, nullptr, 0.0, false),
               r17 = check_db(all58, lp17, nullptr, 1.0, false),
               rt = check_db(all58, lpt, nullptr, 1.0, false);
    req(mfl < 1e-14, "fast vs ls");
    check_emp(all58, {nullptr, lps, nullptr, 0, 0, 0, 0, 1.0, 12801}, rf);
    check_emp(afb, {nullptr, lps, fb4, 0, 0, 0, 0, 1.0, 12802}, rfb1);
    check_emp(all58, {nullptr, lp17, nullptr, 0, 0, 0, 0, 1.0, 12803}, r17);
    std::vector<u8> in_t(3200), oa_t(3200);
    std::vector<double> lt_t(200);
    for (sz k = 0; k < 200; ++k) {
        std::memcpy(&in_t[k * 16], all58[0].data(), 16);
    }
    req(call_b({in_t.data(), lpt, nullptr, 1, 200, 4, 1, 1.0, 29, oa_t.data(), lt_t.data()}), "t");
    for (sz k = 0; k < 200; ++k) {
        req(rt.second[idx_of(all58, &oa_t[k * 16])] > 0.0, "P1-1");
    }

    constexpr i32 kG = 128, kM = 48, kP = 4, kF = 34;
    constexpr sz kN = 128 * 48;
    std::vector<u8> mi, mf, o1(kN * kP * 136), o2(kN * kP * 136);
    std::vector<double> ml, l1(kN * kP), l2(kN * kP);
    std::vector<i32> a1(kN), a2(kN);
    make_mj(kG, kM, mi, ml, mf);
    WfSwapBatchView vm{mi.data(), ml.data(), mf.data(), kG, kM, kF, kP, 0.85, 777};
    auto set_o = [&](auto& o, auto& l, auto& a) {
        vm.out_alloc_u8 = o.data(), vm.out_log_target_f64 = l.data(),
        vm.out_accept_count_i32 = a.data();
    };
    set_o(o1, l1, a1), req(call_b(vm, 1), "1T");
    double mlt = 0.0;
    std::int64_t tacc = 0;
    for (sz c = 0; c < kN; ++c) {
        tacc += a1[c];
        const u8 *h0 = mi.data() + c * 136, *fb = mf.data() + (c / kM) * 136;
        for (sz p = 0; p < kP; ++p) {
            const u8* hs = o1.data() + (c * kP + p) * 136;
            int sp[kF]{}, s0[kF]{}, cz[4]{}, cz0[4]{};
            for (int i = 0; i < 136; ++i) {
                req(!fb[i] || !hs[i], "mask");
                s0[i % kF] += h0[i], cz0[i / kF] += h0[i], sp[i % kF] += hs[i], cz[i / kF] += hs[i];
            }
            req(std::equal(sp, sp + kF, s0) && std::equal(cz, cz + 4, cz0), "conserve");
            if (c < 128U) {
                const double r = ref_lt(hs, ml.data() + (c / kM) * 136, fb, kF, 0.85);
                mlt = std::max(mlt, std::abs(l1[c * kP + p] - r));
            }
        }
    }
    const double acc_r = static_cast<double>(tacc) / static_cast<double>(kN * kP);
    req(mlt < 1e-12 && acc_r > 0.25, "lt & acc"), set_o(o2, l2, a2);
    for (i32 nt : {8, 18}) {
        std::fill(o2.begin(), o2.end(), u8{0});
        req(call_b(vm, nt) && o1 == o2 && l1 == l2 && a1 == a2, "1T==MT");
    }
    std::fill(o2.begin(), o2.end(), u8{0});
    const bool s_ok = run_wf_swap_slice(vm, 0, 2000) && run_wf_swap_slice(vm, 2000, kG * kM);
    req(s_ok && o2 == o1 && l2 == l1 && a2 == a1, "slice");

    const u8 iso[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 3};
    u8 io[64]{};
    double ilt[4]{}, lpn[16];
    i32 iacc = -1;
    std::memcpy(lpn, lps, sizeof(lpn)), lpn[3] = d::kNan;
    WfSwapBatchView v0{iso, nullptr, nullptr, 1, 1, 3, 4, 0.0, 99, io, ilt, &iacc};
    req(call_b(v0) && !iacc && !std::memcmp(io + 36, iso, 12), "iso");
    v0 = {all58[0].data(), lps, nullptr, 1, 1, 4, 4, 1.0, 7, io, ilt, nullptr, true};
    req(call_b(v0) && !std::memcmp(io, all58[0].data(), 16) && call_b({}), "inc/G0");
    const WfSwapBatchView bads[] = {
        {iso, nullptr, nullptr, -1, 1, 3, 4, 1.0, 0, io, ilt},
        {iso, nullptr, nullptr, 1, 1, 35, 4, 0.0, 0, io, ilt},
        {iso, nullptr, nullptr, 1, 1, 3, 0, 0.0, 0, io, ilt},
        {iso, nullptr, nullptr, 1, 1, 3, 4, -0.1, 0, io, ilt},
        {iso, nullptr, nullptr, 1, 1, 3, 4, d::kNan, 0, io, ilt},
        {iso, nullptr, nullptr, 1, 1, 3, 4, 1.0, 0, io, ilt},
        {all58[0].data(), lpn, nullptr, 1, 1, 4, 4, 1.0, 1, io, ilt},
        {all58[0].data(), lpn, nullptr, 1, 1, 4, 4, 0.0, 1, io, ilt},
        {all58[0].data(), lp308, nullptr, 1, 1, 4, 2, 1.0, 1, io, ilt},
        {io, lps, nullptr, 1, 1, 4, 2, 1.0, 1, io, ilt},
        {io, lps, nullptr, 1, 2, 4, 1, 1.0, 1, io + 16, ilt},
        {fst.data(), lps, fb4, 1, 1, 4, 4, 1.0, 1, io, ilt}
    };
    for (const auto& bv : bads) {
        req(!call_b(bv), "fail-closed");
    }
    req(ilt[0] == -d::kInf, "forb init -inf");

    // P1/P2 regressions: 1-step in-place, beta=1e-307/lp~1e308, P=20 refresh, F=1.
    std::vector<u8> ip(512), ipr(512);
    std::vector<double> ipl(32), iprl(32);
    for (sz k = 0; k < 32; ++k) {
        std::memcpy(ip.data() + k * 16, all58[k].data(), 16);
    }
    WfSwapBatchView vip{ip.data(), lps, nullptr, 1, 32, 4, 1, 1.0, 55, ipr.data(), iprl.data()};
    req(call_b(vip, 4), "ip ref");
    vip.out_alloc_u8 = ip.data(), vip.out_log_target_f64 = ipl.data();
    req(call_b(vip, 4) && ip == ipr && ipl == iprl, "ip 1-step");
    std::memcpy(io, iso, 12);
    req(call_b({io, nullptr, nullptr, 1, 1, 3, 1, 0.0, 9, io, ilt}) && !std::memcmp(io, iso, 12),
        "ip0");
    std::memcpy(io, fst.data(), 16);
    req(!call_b({io, lps, fb4, 1, 1, 4, 1, 1.0, 9, io, ilt}) && ilt[0] == -d::kInf, "ip forb");
    const u8 h2[8] = {1, 0, 0, 1, 0, 0, 0, 0}, h1[4] = {2, 1, 0, 3};
    const double lp_e[8] = {-.2e308, .9e308, .8e308, 1.2e308, 0, 0, 0, 0},
                 lp1[4] = {.1, .2, .3, .4};
    i32 acc_e = 0, acc1 = -1;
    req(call_b({h2, lp_e, nullptr, 1, 1, 2, 8, 1e-307, 42, io, ipl.data(), &acc_e}) && acc_e > 0,
        "e");
    for (sz p = 0; p < 8; ++p) {
        const double r = ref_lt(io + p * 8, lp_e, nullptr, 2, 1e-307);
        req(std::isfinite(ipl[p]) && std::abs(ipl[p] - r) < 1e-12, "ext lt");
    }
    req(call_b({h1, lp1, nullptr, 1, 1, 1, 4, 1.0, 5, io, ilt, &acc1}) && !acc1, "F=1");
    req(!std::memcmp(io + 12, h1, 4) && std::abs(ilt[3] - ref_lt(h1, lp1, nullptr, 1, 1.0)) < 1e-12,
        "F1");
    WfSwapBatchView v20{mi.data(), ml.data(), mf.data(), 1, 16, 34, 20, 0.85, 88};
    v20.out_alloc_u8 = o2.data(), v20.out_log_target_f64 = l2.data(), req(call_b(v20, 4), "P=20");
    for (sz c = 0; c < 16; ++c) {
        const u8 *hs = o2.data() + (c * 20 + 19) * 136, *h0 = mi.data() + c * 136;
        int s0[34]{}, sp[34]{};
        for (int i = 0; i < 136; ++i) {
            s0[i % 34] += h0[i], sp[i % 34] += hs[i];
        }
        const double r = ref_lt(hs, ml.data(), mf.data(), 34, 0.85);
        req(std::equal(sp, sp + 34, s0) && std::abs(l2[c * 20 + 19] - r) < 1e-12, "P=20 check");
    }
    using Clk = std::chrono::steady_clock;
    auto bench = [&](i32 nt, int n) {
        std::vector<double> ms;
        for (int i = -3; i < n; ++i) {
            vm.seed = std::uint64_t{1000} + static_cast<std::uint64_t>(i + 3);
            const auto t0 = Clk::now();
            req(call_b(vm, nt), "bench");
            if (i >= 0) {
                ms.push_back(std::chrono::duration<double, std::milli>(Clk::now() - t0).count());
            }
        }
        return std::sort(ms.begin(), ms.end()), ms[static_cast<sz>(n / 2)];
    };
    const double ms1 = bench(1, 11), msmt = bench(0, 21);
    std::printf("PASS db: fast=%.2e ls=%.2e f-ls=%.2e\n", rf.first, rls.first, mfl);
    std::printf("  fb=%.2e/%.2e b0=%.2e e17=%.2e\n", rfb1.first, rfb0.first, rb0.first, r17.first);
    std::printf("  lt=%.2e acc=%.3f 1T=%.3f MT=%.3f (%.2fx)\n", mlt, acc_r, ms1, msmt, ms1 / msmt);
    return 0;
}
