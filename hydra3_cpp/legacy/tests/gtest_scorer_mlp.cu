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
#include "hydra3/kernels/loss_opt.cuh"
#include "hydra3/kernels/scorer.cuh"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"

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

TEST(ScorerMlp, Bf16DwSplitKParity) {
    prepare_scorer_mlp_kernels();
    std::mt19937_64 rng(std::uint64_t{991});
    for (auto [K, M, N] :
         std::vector<std::tuple<int, int, int>>{{137, 128, 128}, {509, 128, 256}, {64, 128, 128}}) {
        const auto a_h = qbf(make_rand(rng, sz(K) * sz(M), -0.5f, 0.5f));
        const auto b_h = qbf(make_rand(rng, sz(K) * sz(N), -0.5f, 0.5f));
        const auto init_h = make_rand(rng, sz(M) * sz(N), -1.0f, 1.0f);
        vf ref(sz(M) * sz(N), 0.0f);
        for (int k = 0; k < K; ++k) {
            for (int m = 0; m < M; ++m) {
                const double av = static_cast<double>(a_h[sz(k) * sz(M) + sz(m)]);
                for (int n = 0; n < N; ++n) {
                    ref[sz(m) * sz(N) + sz(n)] +=
                        static_cast<float>(av * static_cast<double>(b_h[sz(k) * sz(N) + sz(n)]));
                }
            }
        }
        vf ref_acc(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) {
            ref_acc[i] = init_h[i] + ref[i];
        }
        Buf<bf16> d_a(to_bf16(a_h)), d_b(to_bf16(b_h));
        Buf<float> d_c(init_h);
        launch_bf16_dw_fp32(d_a, d_b, d_c, K, M, N, false, nullptr);
        sync();
        chk("bf16_dw_ovw", d_c.get(), ref, 2e-2f, 1e-2f);
        Buf<float> d_ca(init_h);
        launch_bf16_dw_fp32(d_a, d_b, d_ca, K, M, N, true, nullptr);
        sync();
        chk("bf16_dw_acc", d_ca.get(), ref_acc, 2e-2f, 1e-2f);
    }
}

TEST(ScorerMlp, EditMlpBwdBf16InPlaceParity) {
    prepare_scorer_mlp_kernels();
    std::mt19937_64 rng(std::uint64_t{1021});
    constexpr int D = 128;
    const int M = 197;
    auto dgelu_f = [](double x) {
        constexpr double kS = 0.7978845608028654;
        const double x2 = x * x;
        const double th = std::tanh(kS * x * (1.0 + 0.044715 * x2));
        return 0.5 * (1.0 + th + x * (1.0 - th * th) * kS * (1.0 + 3.0 * 0.044715 * x2));
    };
    auto mm_nn = [&](const vf& a, const vf& w, int m, int k, int n) {
        vf o(sz(m) * sz(n), 0.0f);
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < n; ++c) {
                double s = 0.0;
                for (int j = 0; j < k; ++j) {
                    s += static_cast<double>(a[sz(r) * sz(k) + sz(j)]) *
                        static_cast<double>(w[sz(j) * sz(n) + sz(c)]);
                }
                o[sz(r) * sz(n) + sz(c)] = static_cast<float>(s);
            }
        }
        return o;
    };
    auto ln_bwd_ref = [&](const vf& dy,
                          const vf& x,
                          const vf& g,
                          const vf& mn,
                          const vf& rs,
                          int m,
                          int c,
                          vf& dg,
                          vf& db) {
        dg.assign(sz(c), 0.0f);
        db.assign(sz(c), 0.0f);
        vf dx(sz(m) * sz(c), 0.0f);
        for (int r = 0; r < m; ++r) {
            double s1 = 0.0, s2 = 0.0;
            const double mu = mn[sz(r)], iv = rs[sz(r)];
            for (int j = 0; j < c; ++j) {
                const auto idx = sz(r) * sz(c) + sz(j);
                const double xh = (static_cast<double>(x[idx]) - mu) * iv;
                const double d = static_cast<double>(dy[idx]);
                dg[sz(j)] += static_cast<float>(d * xh);
                db[sz(j)] += static_cast<float>(d);
                s1 += d * static_cast<double>(g[sz(j)]);
                s2 += d * static_cast<double>(g[sz(j)]) * xh;
            }
            s1 /= static_cast<double>(c);
            s2 /= static_cast<double>(c);
            for (int j = 0; j < c; ++j) {
                const auto idx = sz(r) * sz(c) + sz(j);
                const double xh = (static_cast<double>(x[idx]) - mu) * iv;
                dx[idx] = static_cast<float>(
                    iv *
                    (static_cast<double>(dy[idx]) * static_cast<double>(g[sz(j)]) - s1 - xh * s2)
                );
            }
        }
        return dx;
    };

    // Run fused forward to get self-consistent saved activations, then verify backward + aliasing.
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
               s3b = qbf(make_rand(rng, 1U, -0.2f, 0.2f)),
               dlog = make_rand(rng, sz(M), -0.5f, 0.5f);

    Buf<bf16> d_dh(to_bf16(dhid)), d_dlh(to_bf16(dlhid)), d_dp2w(to_bf16(dp2w)),
        d_dp2b(to_bf16(dp2b)), d_e2w(to_bf16(e2w)), d_flnw(to_bf16(flnw)), d_flnb(to_bf16(flnb)),
        d_f1w(to_bf16(f1w)), d_f1b(to_bf16(f1b)), d_f3w(to_bf16(f3w)), d_f3b(to_bf16(f3b)),
        d_slnw(to_bf16(slnw)), d_slnb(to_bf16(slnb)), d_s1w(to_bf16(s1w)), d_s1b(to_bf16(s1b)),
        d_s3w(to_bf16(s3w)), d_s3b(to_bf16(s3b));
    Buf<bf16> o_priv(sz(M) * D), o_pub(sz(M) * D), o_fln(sz(M) * 2 * D), o_fh1p(sz(M) * D),
        o_fh1(sz(M) * D), o_fout(sz(M) * D), o_sln(sz(M) * D), o_sh1p(sz(M) * D), o_sh1(sz(M) * D);
    Buf<float> o_fm(sz(M)), o_fr(sz(M)), o_sm(sz(M)), o_sr(sz(M)), o_log(sz(M));
    ScorerEditMlpFwdParams fp{d_dh,   d_dlh,  d_dp2w, d_dp2b, d_e2w,  d_flnw, d_flnb, d_f1w,
                              d_f1b,  d_f3w,  d_f3b,  d_slnw, d_slnb, d_s1w,  d_s1b,  d_s3w,
                              d_s3b,  o_priv, o_pub,  o_fln,  o_fm,   o_fr,   o_fh1p, o_fh1,
                              o_fout, o_sln,  o_sm,   o_sr,   o_sh1p, o_sh1,  o_log};
    launch_scorer_edit_mlp_fwd_bf16(fp, M, true, nullptr);
    sync();
    const vf sh1_h = o_sh1.bf(), sh1p_h = o_sh1p.bf(), fout_h = o_fout.bf(), fh1p_h = o_fh1p.bf(),
             priv_h = o_priv.bf(), pub_h = o_pub.bf(), sm_h = o_sm.get(), sr_h = o_sr.get(),
             fm_h = o_fm.get(), fr_h = o_fr.get();

    // Exact FP32 CPU backward reference.
    vf ds3w_r(D, 0.0f), ds1b_r(D, 0.0f), ds1p_r(sz(M) * D, 0.0f);
    float ds3b_r = 0.0f;
    for (int r = 0; r < M; ++r) {
        ds3b_r += dlog[sz(r)];
        for (int c = 0; c < D; ++c) {
            const auto i = sz(r) * D + sz(c);
            ds3w_r[sz(c)] += dlog[sz(r)] * sh1_h[i];
            const float g = static_cast<float>(
                static_cast<double>(dlog[sz(r)] * s3w[sz(c)]) * dgelu_f(sh1p_h[i])
            );
            ds1b_r[sz(c)] += g;
            ds1p_r[i] = g;
        }
    }
    const vf dsln_r = mm_nn(qbf(ds1p_r), s1w, M, D, D);
    vf dslnw_r, dslnb_r;
    const vf dfout_r = ln_bwd_ref(dsln_r, fout_h, slnw, sm_h, sr_h, M, D, dslnw_r, dslnb_r);
    vf df3b_r(D, 0.0f);
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < D; ++c)
            df3b_r[sz(c)] += dfout_r[sz(r) * D + sz(c)];
    const vf dfh1_r = mm_nn(qbf(dfout_r), f3w, M, D, D);
    vf df1b_r(D, 0.0f), df1p_r(sz(M) * D, 0.0f);
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < D; ++c) {
            const auto i = sz(r) * D + sz(c);
            const float g = static_cast<float>(static_cast<double>(dfh1_r[i]) * dgelu_f(fh1p_h[i]));
            df1b_r[sz(c)] += g;
            df1p_r[i] = g;
        }
    }
    const vf dfln_r = mm_nn(qbf(df1p_r), f1w, M, D, 2 * D);
    vf cat_h(sz(M) * 2 * D);
    for (int r = 0; r < M; ++r) {
        std::copy_n(priv_h.data() + sz(r) * D, D, cat_h.data() + sz(r) * 2 * D);
        std::copy_n(pub_h.data() + sz(r) * D, D, cat_h.data() + sz(r) * 2 * D + D);
    }
    vf dflnw_r, dflnb_r;
    const vf dcat_r = ln_bwd_ref(dfln_r, cat_h, flnw, fm_h, fr_h, M, 2 * D, dflnw_r, dflnb_r);
    vf dpriv_r(sz(M) * D), dpub_r(sz(M) * D), ddp2b_r(D, 0.0f);
    for (int r = 0; r < M; ++r) {
        std::copy_n(dcat_r.data() + sz(r) * 2 * D, D, dpriv_r.data() + sz(r) * D);
        std::copy_n(dcat_r.data() + sz(r) * 2 * D + D, D, dpub_r.data() + sz(r) * D);
        for (int c = 0; c < D; ++c)
            ddp2b_r[sz(c)] += dpub_r[sz(r) * D + sz(c)];
    }
    const vf ddelta_r = mm_nn(qbf(dpriv_r), e2w, M, D, D);
    const vf ddesc_r = mm_nn(qbf(dpub_r), dp2w, M, D, D);

    // Run fused backward WITH in-place aliasing on all 5 pre-GEMM buffers.
    Buf<float> d_dlog(dlog), g_s3w(D), g_s3b(1U), g_s1b(D), g_slnw(D), g_slnb(D), g_f3b(D),
        g_f1b(D), g_flnw(2 * D), g_flnb(2 * D), g_dp2b(D);
    g_s3w.zero();
    g_s3b.zero();
    g_s1b.zero();
    g_slnw.zero();
    g_slnb.zero();
    g_f3b.zero();
    g_f1b.zero();
    g_flnw.zero();
    g_flnb.zero();
    g_dp2b.zero();
    Buf<bf16> o_ddelta(sz(M) * D), o_ddesc(sz(M) * D);
    ScorerEditMlpBwdParams bp{d_dlog,   o_sh1,   o_sh1p, o_fout, o_sm,   o_sr,   o_fh1p, o_priv,
                              o_pub,    o_fm,    o_fr,   d_s3w,  d_s1w,  d_slnw, d_f3w,  d_f1w,
                              d_flnw,   d_e2w,   d_dp2w, o_sh1p, o_fout, o_fh1p, o_priv, o_pub,
                              o_ddelta, o_ddesc, g_s3w,  g_s3b,  g_s1b,  g_slnw, g_slnb, g_f3b,
                              g_f1b,    g_flnw,  g_flnb, g_dp2b};
    launch_scorer_edit_mlp_bwd_bf16(bp, M, nullptr);
    sync();

    chk("bwd_d_score1_pre", o_sh1p.bf(), ds1p_r, 1e-2f, 2e-2f);
    chk("bwd_d_fuse_out", o_fout.bf(), dfout_r, 2e-2f, 2e-2f);
    chk("bwd_d_fuse1_pre", o_fh1p.bf(), df1p_r, 2e-2f, 2e-2f);
    chk("bwd_d_priv", o_priv.bf(), dpriv_r, 3e-2f, 3e-2f);
    chk("bwd_d_pub", o_pub.bf(), dpub_r, 3e-2f, 3e-2f);
    chk("bwd_d_delta_hid", o_ddelta.bf(), ddelta_r, 3e-2f, 3e-2f);
    chk("bwd_d_desc_hid", o_ddesc.bf(), ddesc_r, 3e-2f, 3e-2f);
    chk("bwd_g_s3w", g_s3w.get(), ds3w_r, 2e-2f, 2e-2f);
    EXPECT_NEAR(g_s3b.get()[0], ds3b_r, 1e-2f);
    chk("bwd_g_s1b", g_s1b.get(), ds1b_r, 2e-2f, 2e-2f);
    chk("bwd_g_slnw", g_slnw.get(), dslnw_r, 5e-2f, 3e-2f);
    chk("bwd_g_slnb", g_slnb.get(), dslnb_r, 5e-2f, 3e-2f);
    chk("bwd_g_f3b", g_f3b.get(), df3b_r, 5e-2f, 3e-2f);
    chk("bwd_g_f1b", g_f1b.get(), df1b_r, 5e-2f, 3e-2f);
    chk("bwd_g_flnw", g_flnw.get(), dflnw_r, 8e-2f, 4e-2f);
    chk("bwd_g_flnb", g_flnb.get(), dflnb_r, 8e-2f, 4e-2f);
    chk("bwd_g_dp2b", g_dp2b.get(), ddp2b_r, 8e-2f, 4e-2f);
}

TEST(ScorerMlp, PackedArchiveRoundTripBitExactOnRealMahcu) {
    mahcu::TableSet tables{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tables, err)) << err;

    using u8 = std::uint8_t;
    using i8 = std::int8_t;
    using u16 = std::uint16_t;
    using u32 = std::uint32_t;
    using i32 = std::int32_t;
    using u64 = std::uint64_t;
    constexpr int kGames = 64, kTurns = 120, kMb = 512;
    constexpr u32 kCapDec = 10000U, kCapAct = 100000U;
    constexpr std::size_t kTokElems = sz(hydra3::kTokenCount) * sz(hydra3::kTokenWidth);
    constexpr std::size_t kActW = sz(hydra3::kActionWidth);

    mahcu::CudaBatch batch(tables.view, mahcu::EngineConfig{}, kGames, 20261204ULL);
    std::vector<u64> lane_seeds(sz(kGames));
    for (int g = 0; g < kGames; ++g) {
        lane_seeds[sz(g)] = u64{20261204} + static_cast<u64>(g) * u64{0x9E3779B97F4A7C15};
    }
    batch.reset_with_host_seeds(lane_seeds.data());
    auto views = batch.device_views();
    auto stream = static_cast<cudaStream_t>(views.stream);

    Buf<u16> t_tok(sz(kGames) * kTokElems), t_slot(sz(kGames));
    Buf<i8> t_desc(sz(kGames) * 16U * kActW);
    Buf<u32> t_off(sz(kGames)), t_dec(1U), t_act(1U), t_active(1U);
    Buf<u32> d_step(std::vector<u32>{0U});
    Buf<u8> t_lc(sz(kGames)), t_seat(sz(kGames)), t_rid(sz(kGames)), t_sf(sz(kGames)),
        t_mr(sz(kGames)), t_ch(sz(kGames));
    Buf<i32> t_dmap(sz(kGames));
    Buf<float> t_logits(sz(kGames) * 16U), t_logp(sz(kGames)), t_val(sz(kGames));
    Buf<u64> d_seed(std::vector<u64>{987654321ULL});
    t_logits.zero();
    t_val.zero();

    mahcu::CompactArchiveViews tv{
        t_tok,
        t_desc,
        t_off,
        t_lc,
        t_slot,
        t_seat,
        t_rid,
        t_sf,
        t_mr,
        t_dmap,
        t_dec,
        t_act,
        t_active,
        static_cast<u32>(kGames),
        static_cast<u32>(kGames * 16)
    };
    TurnStageViews src{
        t_tok,
        t_desc,
        t_off,
        t_lc,
        t_slot,
        t_seat,
        nullptr,
        nullptr,
        nullptr,
        t_ch,
        t_logp,
        t_val,
        t_dec,
        t_act
    };

    Buf<u16> r_tok(sz(kCapDec) * kTokElems), a_sl_r(kCapDec), a_sl_p(kCapDec);
    Buf<u8> p_tok(sz(kCapDec) * kPackedTokenBytes), a_lc_r(kCapDec), a_lc_p(kCapDec),
        a_ch_r(kCapDec), a_ch_p(kCapDec), a_se_r(kCapDec), a_se_p(kCapDec);
    Buf<i8> a_desc_r(sz(kCapAct) * kActW), a_desc_p(sz(kCapAct) * kActW);
    Buf<u32> a_off_r(kCapDec), a_off_p(kCapDec), a_cur_r(4U), a_cur_p(4U);
    Buf<float> a_lp_r(kCapDec), a_lp_p(kCapDec), a_v_r(kCapDec), a_v_p(kCapDec);
    a_cur_r.zero();
    a_cur_p.zero();
    r_tok.zero();
    p_tok.zero();

    EpisodeAppendViews ep_r{
        r_tok.d,
        nullptr,
        a_desc_r,
        a_off_r,
        a_lc_r,
        a_sl_r,
        a_se_r,
        nullptr,
        nullptr,
        nullptr,
        a_ch_r,
        a_lp_r,
        a_v_r,
        a_cur_r.d,
        a_cur_r.d + 1,
        a_cur_r.d + 2,
        kCapDec,
        kCapAct
    };
    EpisodeAppendViews ep_p{
        nullptr,
        p_tok.d,
        a_desc_p,
        a_off_p,
        a_lc_p,
        a_sl_p,
        a_se_p,
        nullptr,
        nullptr,
        nullptr,
        a_ch_p,
        a_lp_p,
        a_v_p,
        a_cur_p.d,
        a_cur_p.d + 1,
        a_cur_p.d + 2,
        kCapDec,
        kCapAct
    };
    for (int t = 0; t < kTurns; ++t) {
        launch_reset_turn_stage(t_dec, t_act, t_active, t_lc, kGames, stream);
        batch.encode_packet_compact_async(tv, stream);
        launch_ragged_sample_or_argmax_f32(
            t_logits,
            t_val,
            t_desc,
            t_off,
            t_lc,
            t_dmap,
            views.ext_actions,
            t_ch,
            t_logp,
            t_val,
            d_seed,
            d_step,
            false,
            kGames,
            stream
        );
        launch_append_turn_to_archive(src, ep_r, kGames, kGames * 16, stream);
        launch_append_turn_to_archive(src, ep_p, kGames, kGames * 16, stream);
        batch.step_cohort_async(views.ext_actions, stream);
    }
    cuda_check(cudaStreamSynchronize(stream), "pack archive rollout sync");

    const u32 n_dec = a_cur_r.get()[0];
    ASSERT_GT(n_dec, 1000U);
    ASSERT_EQ(a_cur_p.get()[0], n_dec);
    std::vector<u32> idx_h(sz(kMb));
    std::mt19937_64 rng(777ULL);
    std::uniform_int_distribution<u32> pick(0U, n_dec - 1U);
    for (u32& v : idx_h) {
        v = pick(rng);
    }
    Buf<u32> d_idx(idx_h), mo_r(sz(kMb)), mo_p(sz(kMb)), mtc_r(1U), mtc_p(1U);
    Buf<u16> mt_r(sz(kMb) * kTokElems), mt_p(sz(kMb) * kTokElems);
    Buf<i8> md_r(sz(kMb) * 16U * kActW), md_p(sz(kMb) * 16U * kActW);
    Buf<u8> ml_r(sz(kMb)), ml_p(sz(kMb)), mc_r(sz(kMb)), mc_p(sz(kMb));
    Buf<float> mlp_r(sz(kMb)), mlp_p(sz(kMb)), mv_r(sz(kMb)), mv_p(sz(kMb));

    ArchiveGatherSrc
        gr{r_tok.d, nullptr, a_desc_r, a_off_r, a_lc_r, a_ch_r, nullptr, a_lp_r, a_v_r};
    ArchiveGatherSrc
        gp{nullptr, p_tok.d, a_desc_p, a_off_p, a_lc_p, a_ch_p, nullptr, a_lp_p, a_v_p};
    MinibatchDst dr{mt_r, md_r, mo_r, ml_r, mc_r, nullptr, mlp_r, mv_r, mtc_r};
    MinibatchDst dp{mt_p, md_p, mo_p, ml_p, mc_p, nullptr, mlp_p, mv_p, mtc_p};
    launch_gather_minibatch_bf16(gr, d_idx, dr, kMb, kMb * 16, stream);
    launch_gather_minibatch_bf16(gp, d_idx, dp, kMb, kMb * 16, stream);
    cuda_check(cudaStreamSynchronize(stream), "pack archive gather sync");

    const auto tok_r = mt_r.get(), tok_p = mt_p.get();
    ASSERT_EQ(tok_r.size(), tok_p.size());
    int mismatches = 0;
    for (std::size_t i = 0; i < tok_r.size(); ++i) {
        if (tok_r[i] != tok_p[i]) {
            if (mismatches < 5) {
                ADD_FAILURE() << "BF16 mismatch dec=" << (i / kTokElems)
                              << " r=" << ((i % kTokElems) / 48U)
                              << " c=" << ((i % kTokElems) % 48U) << " raw=0x" << std::hex
                              << tok_r[i] << " pack=0x" << tok_p[i] << std::dec;
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0);
    EXPECT_EQ(mtc_r.get()[0], mtc_p.get()[0]);
    EXPECT_EQ(ml_r.get(), ml_p.get());
    EXPECT_EQ(mc_r.get(), mc_p.get());
}

}  // namespace
