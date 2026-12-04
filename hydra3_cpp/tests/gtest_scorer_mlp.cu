#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels/scorer.cuh"

namespace {

using namespace hydra3::kernels;
using bf16 = __nv_bfloat16;
using vf = std::vector<float>;
using vbf = std::vector<bf16>;
using hydra3::cuda_check;
using hydra3::GpuArena;

constexpr std::size_t sz(int v) {
    return static_cast<std::size_t>(v);
}

constexpr std::size_t sz(std::uint32_t v) {
    return static_cast<std::size_t>(v);
}

void sync() {
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

template <typename T>
struct Buf {
    GpuArena arena;
    std::size_t n = 0U;
    T* d = nullptr;

    explicit Buf(std::size_t count = 0U) : arena(count * sizeof(T)), n(count), d(arena.at<T>(0U)) {}

    explicit Buf(const std::vector<T>& src) : Buf(src.size()) {
        if (!src.empty()) {
            cuda_check(
                cudaMemcpy(d, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
                "h2d"
            );
        }
    }

    operator T*() const noexcept {
        return d;
    }

    void zero() {
        if (n > 0U) {
            cuda_check(cudaMemset(d, 0, n * sizeof(T)), "zero");
        }
    }

    std::vector<T> get() const {
        std::vector<T> o(n);
        if (n > 0U) {
            cuda_check(cudaMemcpy(o.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
        }
        return o;
    }

    vf bf() const {
        const auto s = get();
        vf o(s.size());
        for (std::size_t i = 0; i < s.size(); ++i) {
            o[i] = __bfloat162float(s[i]);
        }
        return o;
    }
};

vf make_rand(std::mt19937_64& rng, std::size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    vf o(n);
    for (float& v : o) {
        v = dist(rng);
    }
    return o;
}

vbf to_bf16(const vf& s) {
    vbf o(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        o[i] = __float2bfloat16_rn(s[i]);
    }
    return o;
}

vf qbf(const vf& s) {
    vf o(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        o[i] = __bfloat162float(__float2bfloat16_rn(s[i]));
    }
    return o;
}

void chk(const char* name, const vf& got, const vf& ref, float atol, float rtol) {
    ASSERT_EQ(got.size(), ref.size()) << name;
    float worst = 0.0f;
    std::size_t wi = 0U;
    for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]) && std::isfinite(ref[i])) << name << " idx=" << i;
        const float ratio = std::fabs(got[i] - ref[i]) / (atol + rtol * std::fabs(ref[i]));
        if (ratio > worst) {
            worst = ratio;
            wi = i;
        }
    }
    EXPECT_LE(worst, 1.0f) << name << " idx=" << wi << " got=" << got[wi] << " ref=" << ref[wi];
}

vf mm_nt(const vf& a, const vf& w, const vf* b, int m, int n, int k) {
    vf o(sz(m) * sz(n), 0.0f);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            double s = (b != nullptr) ? static_cast<double>((*b)[sz(c)]) : 0.0;
            for (int j = 0; j < k; ++j) {
                s += static_cast<double>(a[sz(r) * sz(k) + sz(j)]) *
                    static_cast<double>(w[sz(c) * sz(k) + sz(j)]);
            }
            o[sz(r) * sz(n) + sz(c)] = static_cast<float>(s);
        }
    }
    return o;
}

vf ln_ref(const vf& x, const vf& g, const vf& bt, int m, int c, vf& mn, vf& rs) {
    mn.resize(sz(m));
    rs.resize(sz(m));
    vf o(sz(m) * sz(c));
    for (int r = 0; r < m; ++r) {
        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < c; ++j) {
            const double v = static_cast<double>(x[sz(r) * sz(c) + sz(j)]);
            s1 += v;
            s2 += v * v;
        }
        const double mu = s1 / static_cast<double>(c);
        const double iv =
            1.0 / std::sqrt(std::max(s2 / static_cast<double>(c) - mu * mu, 0.0) + 1e-5);
        mn[sz(r)] = static_cast<float>(mu);
        rs[sz(r)] = static_cast<float>(iv);
        for (int j = 0; j < c; ++j) {
            const auto idx = sz(r) * sz(c) + sz(j);
            o[idx] =
                static_cast<float>((static_cast<double>(x[idx]) - mu) * iv * g[sz(j)] + bt[sz(j)]);
        }
    }
    return o;
}

vf gelu_v(const vf& x) {
    vf o(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double v = static_cast<double>(x[i]);
        o[i] = static_cast<float>(0.5 * v * (1.0 + std::erf(v * 0.7071067811865475244)));
    }
    return o;
}

TEST(ScorerMlp, EditMlpAndCriticFwdBf16) {
    prepare_scorer_mlp_kernels();
    std::mt19937_64 rng(std::uint64_t{771});
    constexpr int D = 128;

    const int M = 197;
    const auto dhid = qbf(make_rand(rng, sz(M) * D, -0.5f, 0.5f)),
               dlhid = qbf(make_rand(rng, sz(M) * D, -0.5f, 0.5f));
    const auto dp2w = qbf(make_rand(rng, D * D, -0.2f, 0.2f)),
               dp2b = qbf(make_rand(rng, D, -0.1f, 0.1f)),
               e2w = qbf(make_rand(rng, D * D, -0.2f, 0.2f)),
               flnw = qbf(make_rand(rng, 2 * D, 0.8f, 1.2f)),
               flnb = qbf(make_rand(rng, 2 * D, -0.1f, 0.1f)),
               f1w = qbf(make_rand(rng, D * 2 * D, -0.15f, 0.15f)),
               f1b = qbf(make_rand(rng, D, -0.1f, 0.1f)),
               f3w = qbf(make_rand(rng, D * D, -0.2f, 0.2f)),
               f3b = qbf(make_rand(rng, D, -0.1f, 0.1f)), slnw = qbf(make_rand(rng, D, 0.8f, 1.2f)),
               slnb = qbf(make_rand(rng, D, -0.1f, 0.1f)),
               s1w = qbf(make_rand(rng, D * D, -0.2f, 0.2f)),
               s1b = qbf(make_rand(rng, D, -0.1f, 0.1f)), s3w = qbf(make_rand(rng, D, -0.3f, 0.3f)),
               s3b = qbf(make_rand(rng, 1U, -0.2f, 0.2f));
    const auto priv_r = qbf(mm_nt(dlhid, e2w, nullptr, M, D, D)),
               pub_r = qbf(mm_nt(dhid, dp2w, &dp2b, M, D, D));
    vf cat_r(sz(M) * 2 * D);
    for (int r = 0; r < M; ++r) {
        std::copy_n(priv_r.data() + sz(r) * D, D, cat_r.data() + sz(r) * 2 * D);
        std::copy_n(pub_r.data() + sz(r) * D, D, cat_r.data() + sz(r) * 2 * D + D);
    }
    vf fm_r, fr_r, sm_r, sr_r;
    const auto fln_r = qbf(ln_ref(cat_r, flnw, flnb, M, 2 * D, fm_r, fr_r));
    const auto fh1p_r = mm_nt(fln_r, f1w, &f1b, M, D, 2 * D);
    const auto fh1_r = qbf(gelu_v(fh1p_r));
    const auto fout_r = qbf(mm_nt(fh1_r, f3w, &f3b, M, D, D));
    const auto sln_r = qbf(ln_ref(fout_r, slnw, slnb, M, D, sm_r, sr_r));
    const auto sh1p_r = mm_nt(sln_r, s1w, &s1b, M, D, D);
    const auto sh1_r = qbf(gelu_v(sh1p_r));
    const auto log_r = mm_nt(sh1_r, s3w, &s3b, M, 1, D);

    Buf<bf16> d_dh(to_bf16(dhid)), d_dlh(to_bf16(dlhid)), d_dp2w(to_bf16(dp2w)),
        d_dp2b(to_bf16(dp2b)), d_e2w(to_bf16(e2w)), d_flnw(to_bf16(flnw)), d_flnb(to_bf16(flnb)),
        d_f1w(to_bf16(f1w)), d_f1b(to_bf16(f1b)), d_f3w(to_bf16(f3w)), d_f3b(to_bf16(f3b)),
        d_slnw(to_bf16(slnw)), d_slnb(to_bf16(slnb)), d_s1w(to_bf16(s1w)), d_s1b(to_bf16(s1b)),
        d_s3w(to_bf16(s3w)), d_s3b(to_bf16(s3b));
    Buf<bf16> o_priv(sz(M) * D), o_pub(sz(M) * D), o_fln(sz(M) * 2 * D), o_fh1p(sz(M) * D),
        o_fh1(sz(M) * D), o_fout(sz(M) * D), o_sln(sz(M) * D), o_sh1p(sz(M) * D), o_sh1(sz(M) * D);
    Buf<float> o_fm(sz(M)), o_fr(sz(M)), o_sm(sz(M)), o_sr(sz(M)), o_log0(sz(M)), o_log1(sz(M));
    ScorerEditMlpFwdParams sp{d_dh,   d_dlh,  d_dp2w, d_dp2b, d_e2w,  d_flnw, d_flnb, d_f1w,
                              d_f1b,  d_f3w,  d_f3b,  d_slnw, d_slnb, d_s1w,  d_s1b,  d_s3w,
                              d_s3b,  o_priv, o_pub,  o_fln,  o_fm,   o_fr,   o_fh1p, o_fh1,
                              o_fout, o_sln,  o_sm,   o_sr,   o_sh1p, o_sh1,  o_log0};
    launch_scorer_edit_mlp_fwd_bf16(sp, M, false, nullptr);
    sp.logits_f32 = o_log1;
    launch_scorer_edit_mlp_fwd_bf16(sp, M, true, nullptr);
    sync();
    EXPECT_EQ(o_log0.get(), o_log1.get());
    chk("scorer_logits", o_log1.get(), log_r, 3e-2f, 2e-2f);
    chk("scorer_priv", o_priv.bf(), priv_r, 2e-2f, 2e-2f);
    chk("scorer_pub", o_pub.bf(), pub_r, 2e-2f, 2e-2f);
    chk("scorer_fln", o_fln.bf(), fln_r, 4e-2f, 3e-2f);
    chk("scorer_fm", o_fm.get(), fm_r, 1e-2f, 1e-2f);
    chk("scorer_fr", o_fr.get(), fr_r, 3e-2f, 2e-2f);
    chk("scorer_fh1p", o_fh1p.bf(), fh1p_r, 4e-2f, 3e-2f);
    chk("scorer_fh1", o_fh1.bf(), fh1_r, 4e-2f, 3e-2f);
    chk("scorer_fout", o_fout.bf(), fout_r, 4e-2f, 3e-2f);
    chk("scorer_sln", o_sln.bf(), sln_r, 5e-2f, 3e-2f);
    chk("scorer_sm", o_sm.get(), sm_r, 1e-2f, 1e-2f);
    chk("scorer_sr", o_sr.get(), sr_r, 3e-2f, 2e-2f);
    chk("scorer_sh1p", o_sh1p.bf(), sh1p_r, 5e-2f, 3e-2f);
    chk("scorer_sh1", o_sh1.bf(), sh1_r, 5e-2f, 3e-2f);

    const int B = 131;
    const auto enc = qbf(make_rand(rng, sz(B) * hydra3::kTokenCount * D, -0.6f, 0.6f));
    const auto clnw = qbf(make_rand(rng, 2 * D, 0.8f, 1.2f)),
               clnb = qbf(make_rand(rng, 2 * D, -0.1f, 0.1f)),
               c1w = qbf(make_rand(rng, D * 2 * D, -0.15f, 0.15f)),
               c1b = qbf(make_rand(rng, D, -0.1f, 0.1f)), c3w = qbf(make_rand(rng, D, -0.3f, 0.3f)),
               c3b = qbf(make_rand(rng, 1U, -0.2f, 0.2f));
    vf pair_r(sz(B) * 2 * D);
    for (int b = 0; b < B; ++b) {
        std::copy_n(
            enc.data() + (sz(b) * hydra3::kTokenCount + 38U) * D,
            D,
            pair_r.data() + sz(b) * 2 * D
        );
        std::copy_n(
            enc.data() + (sz(b) * hydra3::kTokenCount + 34U) * D,
            D,
            pair_r.data() + sz(b) * 2 * D + D
        );
    }
    vf cm_r, cr_r;
    const auto cln_r = qbf(ln_ref(pair_r, clnw, clnb, B, 2 * D, cm_r, cr_r));
    const auto ch1p_r = mm_nt(cln_r, c1w, &c1b, B, D, 2 * D);
    const auto ch1_r = qbf(gelu_v(ch1p_r));
    const auto val_r = mm_nt(ch1_r, c3w, &c3b, B, 1, D);

    Buf<bf16> d_enc(to_bf16(enc)), d_clnw(to_bf16(clnw)), d_clnb(to_bf16(clnb)),
        d_c1w(to_bf16(c1w)), d_c1b(to_bf16(c1b)), d_c3w(to_bf16(c3w)), d_c3b(to_bf16(c3b));
    Buf<bf16> o_cln(sz(B) * 2 * D), o_ch1p(sz(B) * D), o_ch1(sz(B) * D);
    Buf<float> o_cm(sz(B)), o_cr(sz(B)), o_v0(sz(B)), o_v1(sz(B));
    CriticFwdParams cp{
        d_enc,
        d_clnw,
        d_clnb,
        d_c1w,
        d_c1b,
        d_c3w,
        d_c3b,
        o_cln,
        o_cm,
        o_cr,
        o_ch1p,
        o_ch1,
        o_v0,
        38,
        34
    };
    launch_critic_fwd_bf16(cp, B, false, nullptr);
    cp.values_f32 = o_v1;
    launch_critic_fwd_bf16(cp, B, true, nullptr);
    sync();
    EXPECT_EQ(o_v0.get(), o_v1.get());
    chk("critic_val", o_v1.get(), val_r, 3e-2f, 2e-2f);
    chk("critic_cln", o_cln.bf(), cln_r, 3e-2f, 2e-2f);
    chk("critic_cm", o_cm.get(), cm_r, 1e-2f, 1e-2f);
    chk("critic_cr", o_cr.get(), cr_r, 3e-2f, 2e-2f);
    chk("critic_ch1p", o_ch1p.bf(), ch1p_r, 4e-2f, 3e-2f);
    chk("critic_ch1", o_ch1.bf(), ch1_r, 4e-2f, 3e-2f);
}

TEST(ScorerMlp, PersistentDescEditBwdD128Parity) {
    std::mt19937_64 rng(std::uint64_t{881});
    constexpr int D = 128;
    constexpr int B = 256;  // > 192 persistent CTAs so grid-stride loop executes multiple passes
    std::vector<std::uint8_t> lc_h(sz(B));
    std::vector<std::uint32_t> off_h(sz(B));
    std::uint32_t tot = 0U;
    for (int b = 0; b < B; ++b) {
        lc_h[sz(b)] = (b == 17) ? 0U : static_cast<std::uint8_t>(1 + (b % 7));
        off_h[sz(b)] = tot;
        tot += lc_h[sz(b)];
    }
    std::vector<std::int8_t> desc_h(sz(tot) * hydra3::kActionWidth, -1);
    std::uniform_int_distribution<int> kind_d(0, hydra3::kActionKindCount - 1);
    std::uniform_int_distribution<int> seat_d(-1, hydra3::kSeatTokens - 1);
    std::uniform_int_distribution<int> tile_d(-1, hydra3::kTileFaces - 1);
    std::uniform_int_distribution<int> bit_d(0, 1);
    for (std::uint32_t r = 0; r < tot; ++r) {
        auto* row = desc_h.data() + static_cast<std::size_t>(r) * hydra3::kActionWidth;
        row[1] = static_cast<std::int8_t>(kind_d(rng));
        row[2] = static_cast<std::int8_t>(seat_d(rng));
        row[3] = static_cast<std::int8_t>(tile_d(rng));
        row[4] = static_cast<std::int8_t>(bit_d(rng));
        row[5] = static_cast<std::int8_t>(bit_d(rng));
        row[6] = static_cast<std::int8_t>(bit_d(rng));
        for (int j = 0; j < 4; ++j) {
            row[7 + j] = static_cast<std::int8_t>(tile_d(rng));
            row[11 + j] = static_cast<std::int8_t>(bit_d(rng));
        }
        row[15] = static_cast<std::int8_t>(bit_d(rng));
    }

    for (bool is_edit : {true, false}) {
        const int tcols = is_edit ? (3 * D) : (2 * D);
        const auto tok =
            qbf(make_rand(rng, sz(B) * hydra3::kTokenCount * hydra3::kTokenWidth, 0.0f, 3.0f));
        const auto tall = qbf(make_rand(rng, sz(B) * hydra3::kTileFaces * sz(tcols), -0.4f, 0.4f));
        const auto wc = qbf(make_rand(rng, D, -0.3f, 0.3f)),
                   wr = qbf(make_rand(rng, D, -0.3f, 0.3f)),
                   be = qbf(make_rand(rng, D, -0.3f, 0.3f));
        const auto dpre = qbf(make_rand(rng, sz(tot) * D, -1.0f, 1.0f)),
                   ddh = qbf(make_rand(rng, sz(tot) * D, -0.3f, 0.3f)),
                   ddl = qbf(make_rand(rng, sz(tot) * D, -0.3f, 0.3f));

        Buf<std::int8_t> d_desc(desc_h);
        Buf<std::uint32_t> d_off(off_h);
        Buf<std::uint8_t> d_lc(lc_h);
        Buf<bf16> b_tok(to_bf16(tok)), b_tall(to_bf16(tall)), b_wc(to_bf16(wc)), b_wr(to_bf16(wr)),
            b_be(to_bf16(be)), b_dpre(to_bf16(dpre)), b_ddh(to_bf16(ddh)), b_ddl(to_bf16(ddl));
        Buf<bf16> b_dt(tall.size()), b_ds(sz(B) * hydra3::kSeatTokens * D), b_dg(sz(B) * D);
        Buf<float> f_tok(tok), f_tall(tall), f_wc(wc), f_wr(wr), f_be(be), f_dpre(dpre), f_ddh(ddh),
            f_ddl(ddl);
        Buf<float> f_dt(tall.size()), f_ds(sz(B) * hydra3::kSeatTokens * D), f_dg(sz(B) * D);

        auto make_sg = [&]() {
            struct SgHolder {
                Buf<float> kt, ns, np, sc, wc, wr, be;
                SgHolder()
                    : kt(hydra3::kActionKindCount * D),
                      ns(D),
                      np(D),
                      sc(14 * D),
                      wc(D),
                      wr(D),
                      be(D) {
                    kt.zero();
                    ns.zero();
                    np.zero();
                    sc.zero();
                    wc.zero();
                    wr.zero();
                    be.zero();
                }
                PackedScorerGradsF32 view() {
                    PackedScorerGradsF32 g{};
                    g.d_kind_table = kt;
                    g.d_null_seat_proj = ns;
                    g.d_null_prim = np;
                    g.d_w_scal_t = sc;
                    g.d_w_count = wc;
                    g.d_w_red = wr;
                    g.d_b_edit = be;
                    return g;
                }
            };
            return SgHolder{};
        };
        auto sg_b = make_sg();
        auto sg_f = make_sg();
        launch_fused_desc_edit_bwd_bf16(
            d_desc,
            d_off,
            d_lc,
            b_tok,
            b_tall,
            b_wc,
            b_wr,
            b_be,
            b_dpre,
            b_ddh,
            b_ddl,
            b_dt,
            b_ds,
            b_dg,
            sg_b.view(),
            is_edit,
            B,
            D,
            nullptr
        );
        launch_fused_desc_edit_bwd_fp32(
            d_desc,
            d_off,
            d_lc,
            f_tok,
            f_tall,
            f_wc,
            f_wr,
            f_be,
            f_dpre,
            f_ddh,
            f_ddl,
            f_dt,
            f_ds,
            f_dg,
            sg_f.view(),
            is_edit,
            B,
            D,
            nullptr
        );
        sync();
        chk("bwd_d_tile", b_dt.bf(), f_dt.get(), 2e-2f, 2e-2f);
        chk("bwd_d_seat", b_ds.bf(), f_ds.get(), 2e-2f, 2e-2f);
        chk("bwd_d_glob", b_dg.bf(), f_dg.get(), 2e-2f, 2e-2f);
        chk("bwd_kind", sg_b.kt.get(), sg_f.kt.get(), 5e-2f, 2e-2f);
        chk("bwd_scal", sg_b.sc.get(), sg_f.sc.get(), 5e-2f, 2e-2f);
        if (is_edit) {
            chk("bwd_wc", sg_b.wc.get(), sg_f.wc.get(), 5e-2f, 2e-2f);
            chk("bwd_wr", sg_b.wr.get(), sg_f.wr.get(), 5e-2f, 2e-2f);
            chk("bwd_be", sg_b.be.get(), sg_f.be.get(), 5e-2f, 2e-2f);
        }
    }
}

}  // namespace
