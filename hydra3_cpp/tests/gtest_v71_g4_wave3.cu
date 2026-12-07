#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/g4_opt.cuh"

namespace {

using namespace hydra3;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
using Bf16 = __nv_bfloat16;
using i8 = std::int8_t;
using u8 = std::uint8_t;
using Vf = std::vector<float>;
using Rng = std::mt19937_64;
using Sz = std::size_t;

constexpr PrecisionMode kBf = PrecisionMode::Bf16Sr;

Sz sz(int n) noexcept {
    return static_cast<Sz>(n);
}

void sync_s(cudaStream_t s = nullptr) {
    cuda_check(s != nullptr ? cudaStreamSynchronize(s) : cudaDeviceSynchronize(), "sync");
}

template <typename T>
void h2d(T* d, const std::vector<T>& v, cudaStream_t s = nullptr) {
    const Sz nb = v.size() * sizeof(T);
    cuda_check(cudaMemcpyAsync(d, v.data(), nb, cudaMemcpyHostToDevice, s), "h2d");
}

template <typename T>
std::vector<T> d2h(const T* p, Sz n, cudaStream_t s = nullptr) {
    std::vector<T> o(n);
    cuda_check(cudaMemcpyAsync(o.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s), "d2h");
    sync_s(s);
    return o;
}

template <typename T>
struct Dev {
    GpuArena buf;
    Sz n = 0U;

    explicit Dev(Sz c) : buf(std::max<Sz>(c, 1U) * sizeof(T)), n(c) {
        buf.zero_async(nullptr);
        sync_s();
    }

    explicit Dev(const std::vector<T>& h) : Dev(h.size()) {
        h2d(buf.at<T>(0U), h);
        sync_s();
    }

    std::vector<T> host() const {
        return d2h<T>(buf.at<T>(0U), n);
    }

    operator T*() const noexcept {
        return buf.at<T>(0U);
    }
};

using Df = Dev<float>;

struct ScopedForceG4 {
    std::optional<std::string> prev;
    cudaStream_t s = nullptr;

    ScopedForceG4() {
        if (const char* cur = std::getenv("HYDRA3_FORCE_G4_PROFILE"); cur != nullptr) {
            prev = cur;
        }
        (void)setenv("HYDRA3_FORCE_G4_PROFILE", "1", 1);
        cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    }

    ~ScopedForceG4() {
        (void)cudaStreamDestroy(s);
        (void)(prev ? setenv("HYDRA3_FORCE_G4_PROFILE", prev->c_str(), 1)
                    : unsetenv("HYDRA3_FORCE_G4_PROFILE"));
    }

    ScopedForceG4(const ScopedForceG4&) = delete;
    ScopedForceG4& operator=(const ScopedForceG4&) = delete;
};

Vf mrand(Rng& rng, Sz n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    Vf out(n);
    for (float& x : out) {
        x = dist(rng);
    }
    return out;
}

Vf bf_host(const Dev<Bf16>& d) {
    const auto h = d.host();
    Vf out(h.size());
    for (Sz i = 0U; i < h.size(); ++i) {
        out[i] = __bfloat162float(h[i]);
    }
    return out;
}

struct Cmp {
    float mx = 0.0F;
    double cs = 1.0, rl2 = 0.0, rn = 0.0;
};

Cmp cmp_vec(const Vf& a, const Vf& b) {
    EXPECT_EQ(a.size(), b.size());
    float mx = 0.0F;
    double dot = 0.0, na = 0.0, nb = 0.0, d2 = 0.0;
    for (Sz i = 0U; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]), vb = static_cast<double>(b[i]);
        EXPECT_TRUE(std::isfinite(va) && std::isfinite(vb)) << "i=" << i;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        d2 += (va - vb) * (va - vb);
    }
    const double den = std::sqrt(na) * std::sqrt(nb), rn = std::sqrt(nb);
    const double cs = (den > 0.0) ? (dot / den) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0);
    return {mx, cs, (rn > 0.0) ? (std::sqrt(d2) / rn) : std::sqrt(d2), rn};
}

void chk_abs(const Vf& g, const Vf& r, double mc, float me, const char* tag) {
    const Cmp c = cmp_vec(g, r);
    EXPECT_TRUE(c.cs > mc && c.mx < me) << tag << " cos=" << c.cs << " max=" << c.mx;
}

void chk_rel(const Vf& g, const Vf& r, double mc, double ml2, const char* tag) {
    const Cmp c = cmp_vec(g, r);
    EXPECT_TRUE(c.rn > 0.0 && c.cs > mc && c.rl2 < ml2) << tag << " rl2=" << c.rl2;
}

void check_bf16_eq(const Dev<Bf16>& a, const Dev<Bf16>& b, const char* tag) {
    const auto ha = a.host(), hb = b.host();
    ASSERT_EQ(ha.size(), hb.size()) << tag;
    for (Sz i = 0U; i < ha.size(); ++i) {
        ASSERT_EQ(__bfloat16_as_ushort(ha[i]), __bfloat16_as_ushort(hb[i])) << tag << " i=" << i;
    }
}

void check_bf16_cast(const Dev<Bf16>& got_d, const Vf& src_h, const char* tag) {
    const auto g = got_d.host();
    ASSERT_EQ(g.size(), src_h.size()) << tag;
    for (Sz i = 0U; i < g.size(); ++i) {
        const auto exp = __bfloat16_as_ushort(__float2bfloat16_rn(src_h[i]));
        ASSERT_EQ(__bfloat16_as_ushort(g[i]), exp) << tag << " i=" << i;
    }
}

void init_params(V71PolicyParams& p, std::uint64_t seed, V71PolicyParams* dst = nullptr) {
    Rng rng(seed);
    p.init_seeded(seed, nullptr);
    const int qid = p.ids().attnres_q;
    const Vf qh = mrand(rng, p.specs()[sz(qid)].numel, -0.2F, 0.2F);
    h2d(p.f32_ptr(qid), qh);
    sync_s();
    if (p.precision() == kBf) {
        p.sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
    }
    if (dst != nullptr) {
        Vf wh;
        p.copy_f32_to_host(wh, nullptr);
        dst->copy_f32_from_host(wh, nullptr);
        dst->sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
        sync_s();
    }
}

struct GpuBcBufs {
    struct Refs {
        const V71PolicyParams* p;
        V71PolicyTrainer* tr;
        V71TrainWorkspace* w;
        V71OptimState* opt;
    };

    GpuArena arena;
    float *tok, *st4, *aw, *b3d, *dl, *dv4, *db1, *db2a, *db2b, *db3h, *db3c, *dls;
    i8* desc;
    std::uint32_t* off;
    u8 *lc, *ch, *b1, *b2a, *b3c;
    std::uint64_t* b2b;
    int B, mc;

    GpuBcBufs(const V71ModelConfig& cfg, int b, int m) : arena(512U * 1024U), B(b), mc(m) {
        arena.zero_async(nullptr);
        sync_s();
        auto* p = arena.at<std::byte>(0U);
        auto bm = [&]<typename T>(T*& dst, Sz n) noexcept {
            dst = reinterpret_cast<T*>(p);
            p += (n * sizeof(T) + 63U) & ~Sz{63U};
        };
        bm(tok, sz(B * kTokenCount * cfg.token_width));
        bm(desc, sz(mc * kActionWidth));
        bm(off, sz(B));
        bm(lc, sz(B));
        bm(ch, sz(B));
        bm(st4, sz(B * 4));
        bm(aw, sz(B));
        bm(b1, sz(B * kTileFaces));
        bm(b2a, sz(B * 3));
        bm(b2b, sz(B * 3));
        bm(b3d, sz(B));
        bm(b3c, sz(B));
        bm(dl, sz(mc));
        bm(dv4, sz(B * 4));
        bm(db1, sz(B * kTileFaces * 4));
        bm(db2a, sz(B * 3));
        bm(db2b, sz(B * 3 * kTileFaces));
        bm(db3h, sz(B * cfg.hl_gauss_bins));
        bm(db3c, sz(B * cfg.b3_outcome_classes));
        bm(dls, 10U);
        EXPECT_LE(static_cast<Sz>(p - arena.at<std::byte>(0U)), arena.bytes());
    }

    void upload_synth(int ac, int tw, std::uint64_t seed, cudaStream_t s) const {
        Rng rng(seed);
        const Sz bs = sz(B), bf = sz(B * kTileFaces), b3 = sz(B * 3);
        std::vector<std::uint32_t> hoff(bs);
        std::vector<u8> hlc(bs), hch(bs), hb1(bf), hb2a(b3), hb3c(bs);
        std::vector<std::uint64_t> hb2b(b3);
        Vf htok = mrand(rng, sz(B * kTokenCount * tw), -0.35F, 0.35F), hst4(sz(B * 4));
        Vf haw = mrand(rng, bs, 0.6F, 1.8F), hb3d = mrand(rng, bs, -0.8F, 0.8F);
        constexpr std::array<float, 4U> kP{0.4F, 0.3F, 0.2F, 0.1F};
        for (int b = 0, cur = 0; b < B; ++b) {
            const int c = (ac / B) + (b < (ac % B) ? 1 : 0);
            hoff[sz(b)] = static_cast<std::uint32_t>(cur);
            hlc[sz(b)] = static_cast<u8>(c);
            hch[sz(b)] = static_cast<u8>((b * 3 + 1) % std::max(c, 1));
            hb3c[sz(b)] = static_cast<u8>(b % 4);
            cur += c;
            for (int k = 0; k < 4; ++k) {
                hst4[sz(b * 4 + k)] = kP[sz((b + k) & 3)];
            }
            for (int t = 0; t < kTileFaces; ++t) {
                const Sz pt = sz((b * kTokenCount + t) * tw), bi = sz(b * kTileFaces + t);
                htok[pt] = static_cast<float>((b + t) % 5);
                htok[pt + 1U] = (((b + t) % 5) > 0 && ((b + t) & 1) != 0) ? 1.0F : 0.0F;
                hb1[bi] = static_cast<u8>((bi % 9U == 0U) ? 255U : (bi % 4U));
            }
        }
        for (Sz oi = 0U; oi < b3; ++oi) {
            hb2a[oi] = static_cast<u8>(oi & 1U);
            hb2b[oi] = (1ULL << (oi % 34U)) | (1ULL << ((oi * 7U + 3U) % 34U));
        }
        std::vector<i8> hdesc(sz(mc * kActionWidth), static_cast<i8>(127));
        for (int r = 0; r < ac; ++r) {
            i8* d = hdesc.data() + sz(r * kActionWidth);
            std::fill(d, d + kActionWidth, static_cast<i8>(-1));
            d[0] = static_cast<i8>(r % kNumActionsV71);
            d[1] = static_cast<i8>(r % kActionKindCount);
            d[2] = static_cast<i8>((r % 5 == 4) ? -1 : (r % 4));
            d[3] = static_cast<i8>((r % 7 == 0) ? -1 : ((r * 7) % kTileFaces));
            d[4] = d[11] = static_cast<i8>(r & 1);
            d[5] = static_cast<i8>((r >> 1) & 1);
            d[6] = static_cast<i8>((r % 3 == 0) ? 1 : 0);
            d[7] = static_cast<i8>((r * 5 + 1) % kTileFaces);
            d[8] = static_cast<i8>((r * 3 + 2) % kTileFaces);
            d[15] = static_cast<i8>((r >> 2) & 1);
        }
        h2d(tok, htok, s);
        h2d(desc, hdesc, s);
        h2d(off, hoff, s);
        h2d(lc, hlc, s);
        h2d(ch, hch, s);
        h2d(st4, hst4, s);
        h2d(aw, haw, s);
        h2d(b1, hb1, s);
        h2d(b2a, hb2a, s);
        h2d(b2b, hb2b, s);
        h2d(b3d, hb3d, s);
        h2d(b3c, hb3c, s);
        sync_s(s);
    }

    V71BcGraphMicroArgs args(Refs r, int ac, bool zgf) const noexcept {
        return {r.p, r.tr, r.w, r.opt, tok,  desc, off,  lc,   ch,  st4, aw, b1, b2a,  b2b, b3d,
                b3c, dl,   dv4, db1,   db2a, db2b, db3h, db3c, dls, B,   ac, mc, true, zgf};
    }

    void run_eager(Refs r, int ac, bool zgf, cudaStream_t s) const {
        const V71ModelConfig& c = r.p->config();
        V71TrainWorkspace& w = *r.w;
        const V71ForwardInputs fi{tok, desc, off, lc, nullptr, B, ac, mc};
        r.tr->forward(*r.p, w, fi, s);
        const float *wl = w.logits, *wv = w.value_4c, *wbc = w.b3_cls_logits;
        const BcV71LossViews lv{wl, desc, off, lc, ch, aw, wv, st4, wbc, b3c, dl, dv4, db3c, dls};
        launch_v71_bc_loss_bwd({B, ac, mc}, lv, s);
        const BeliefV71Config bcfg{B, c.belief_rank, 0.10F, 0.05F, 0.10F};
        const float *wb1 = w.b1_logits, *w2a = w.b2a_logits, *w2b = w.b2b_logits;
        float *dl6 = dls + 6, *dl9 = dls + 9;
        const BeliefV71LossViews bv{wb1, b1, w2a, b2a, w2b, b2b, nullptr, db1, db2a, db2b, dl6};
        launch_v71_belief_loss_bwd(bcfg, bv, s);
        cuda_check(cudaMemsetAsync(dl9, 0, sizeof(float), s), "zero hl");
        const HlGaussV71Config hlc{B, c.hl_gauss_bins, -1.0F, 1.0F, 0.075F, 0.15F};
        launch_v71_hl_gauss_loss_bwd(hlc, {w.b3_hl_logits, b3d, nullptr, db3h, dl9, nullptr}, s);
        const V71BackwardGrads bg{dl, dv4, nullptr, db1, db2a, db2b, db3h, db3c, false, zgf};
        r.tr->backward(*r.p, w, *r.opt, fi, bg, s);
    }
};

TEST(V71G4Wave3Test, AttnResRmsNormFwdBf16G4MatchesFp32) {
    constexpr int kR = 78, kW = 512, kQ = 17;
    const Sz re = sz(kR * kW), aq_n = sz(kR * kQ);
    Rng rng(0x713A01ULL);
    Df vr(mrand(rng, sz(kQ) * re, -0.8F, 0.8F)), vq(vr.n);
    Dev<Bf16> vb(vr.n), lbf(re), lbf_o(re);
    launch_v71_cast_f32_to_bf16(vr, vb, vr.n, false, 0ULL, 0U, nullptr);
    launch_v71_cast_bf16_to_f32(vb, vq, vr.n, nullptr);
    Df q(mrand(rng, sz(kW), -0.4F, 0.4F)), g(mrand(rng, sz(kW), 0.5F, 1.1F));
    Df xr(re), lnr(re), lrr(sz(kR)), ar(aq_n), rr(aq_n);
    Df xq(re), lnq(re), lrq(sz(kR)), aq(aq_n), rq(aq_n);
    Df xg(re), lng(re), lrg(sz(kR)), ag(aq_n), rg(aq_n), lro(sz(kR)), ao(aq_n), ro(aq_n);
    const RmsNormConfig rc{kR, kW, 1.0e-6F, false};
    auto chk2 = [](const Df& g0, const Df& r0, const Df& q0, const char* tag) {
        const Vf gh = g0.host();
        chk_abs(gh, r0.host(), 0.9999, 3.0e-2F, tag);
        chk_abs(gh, q0.host(), 0.9999, 5.0e-3F, tag);
    };
    for (const int ns : {1, 8, 17}) {
        const SublayerAttnResConfig ac{kR, kW, ns, kQ, 1.0e-6F};
        launch_v71_sublayer_attnres_fwd(ac, {vr, q, xr, ar, rr}, nullptr);
        launch_v71_rmsnorm_fwd(rc, {xr, g, lnr, lrr}, nullptr);
        launch_v71_sublayer_attnres_fwd(ac, {vq, q, xq, aq, rq}, nullptr);
        launch_v71_rmsnorm_fwd(rc, {xq, g, lnq, lrq}, nullptr);
        const AttnResRmsNormBf16G4FwdViews vfull{vb, q, g, xg, lng, lbf, lrg, ag, rg},
            vonly{vb, q, g, nullptr, nullptr, lbf_o, lro, ao, ro};
        launch_v71_attnres_rmsnorm_fwd_bf16_g4(ac, vfull, nullptr);
        launch_v71_attnres_rmsnorm_fwd_bf16_g4(ac, vonly, nullptr);
        sync_s();
        chk2(xg, xr, xq, "x_in");
        chk2(lng, lnr, lnq, "ln_f32");
        chk2(lrg, lrr, lrq, "ln_rstd");
        chk2(ag, ar, aq, "alpha");
        chk2(rg, rr, rq, "rstd");
        check_bf16_cast(lbf, lng.host(), "ln_bf16_cast");
        const Vf lbf_h = bf_host(lbf);
        chk_abs(lbf_h, lnr.host(), 0.9999, 3.0e-2F, "ln_bf_raw");
        chk_abs(lbf_h, lnq.host(), 0.9999, 2.0e-2F, "ln_bf_q");
        check_bf16_eq(lbf_o, lbf, "ln_bf_only");
        EXPECT_LT(cmp_vec(lro.host(), lrg.host()).mx, 1.0e-6F);
        EXPECT_LT(cmp_vec(ao.host(), ag.host()).mx, 1.0e-6F);
        EXPECT_LT(cmp_vec(ro.host(), rg.host()).mx, 1.0e-6F);
    }
}

TEST(V71G4Wave3Test, AttnResPullPostNormBwdBf16G4MatchesFp32) {
    constexpr int kR = 78, kW = 512, kQ = 17;
    const Sz re = sz(kR * kW), aq_n = sz(kR * kQ);
    Rng rng(0x713B02ULL);
    Df vf(mrand(rng, sz(kQ) * re, -0.8F, 0.8F));
    Dev<Bf16> vb(vf.n), dyb(sz(kQ) * re), dxb(re), dxb_o(re);
    launch_v71_cast_f32_to_bf16(vf, vb, vf.n, false, 0ULL, 0U, nullptr);
    Df qa(mrand(rng, sz(kQ * kW), -0.4F, 0.4F)), gp(mrand(rng, sz(kQ * kW), 0.5F, 1.5F));
    Df dln(mrand(rng, sz(kQ) * re, -0.6F, 0.6F)), ab(sz(kQ) * aq_n), rb(sz(kQ) * aq_n);
    Df dyf(sz(kQ) * re), mr(sz(kQ * kR)), mg(sz(kQ * kR)), xq(re), lnt(re), lrq(sz(kR));
    const RmsNormConfig rc{kR, kW, 1.0e-6F, false};
    for (int q = 0; q < kQ; ++q) {
        const SublayerAttnResConfig fc{kR, kW, q + 1, kQ, 1.0e-6F};
        const Sz qo = sz(q) * re, qk = sz(q * kR);
        const float *qp = qa + sz(q * kW), *gqp = gp + sz(q * kW), *dl = dln + qo;
        const SublayerAttnResFwdViews fv{vf, qp, xq, ab + sz(q) * aq_n, rb + sz(q) * aq_n};
        launch_v71_sublayer_attnres_fwd(fc, fv, nullptr);
        launch_v71_rmsnorm_fwd(rc, {xq, gqp, lnt, lrq}, nullptr);
        const RmsNormBwdViews rrv{xq, gqp, lrq, dl, dyf + qo, nullptr, mr + qk};
        const RmsNormBf16G4BwdViews rgv{xq, gqp, lrq, dl, nullptr, dyb + qo, nullptr, mg + qk};
        launch_v71_rmsnorm_bwd(rc, rrv, nullptr);
        launch_v71_rmsnorm_bwd_bf16_g4(rc, rgv, nullptr);
    }
    sync_s();
    EXPECT_LT(cmp_vec(mg.host(), mr.host()).mx, 1.0e-5F);

    Df px(mrand(rng, re, -1.0F, 1.0F)), pg(mrand(rng, sz(kW), 0.5F, 1.5F)), py(re), pr(sz(kR));
    launch_v71_rmsnorm_fwd(rc, {px, pg, py, pr}, nullptr);
    Df dvr(sz(kQ) * re), dxr(re), dgr(sz(kW)), dqr(sz(kQ * kW));
    Df dxg(re), dgg(sz(kW)), dqg(sz(kQ * kW)), dgo(sz(kW)), dqo(sz(kQ * kW));
    const SublayerAttnResConfig pc{kR, kW, kQ, kQ, 1.0e-6F};
    for (const int sk : {0, 4, 16}) {
        for (Df* d : {&dqr, &dgr, &dqg, &dgg, &dqo, &dgo}) {
            d->buf.zero_async(nullptr);
        }
        const SublayerAttnResBwdViews pv{vf, qa, dyf, ab, rb, dvr, dqr, sk, kQ, false, mr};
        launch_v71_sublayer_attnres_pull_bwd(pc, pv, nullptr);
        launch_v71_rmsnorm_bwd(rc, {px, pg, pr, dvr + sz(sk) * re, dxr, dgr, nullptr}, nullptr);
        const AttnResPullPostNormBf16G4BwdViews
            gv{vb, qa, dyb, ab, rb, mg, dqg, sk, kQ, px, pg, pr, dxg, dxb, dgg},
            go{vb, qa, dyb, ab, rb, mg, dqo, sk, kQ, px, pg, pr, nullptr, dxb_o, dgo};
        launch_v71_attnres_pull_postnorm_bwd_bf16_g4(pc, gv, nullptr);
        launch_v71_attnres_pull_postnorm_bwd_bf16_g4(pc, go, nullptr);
        sync_s();
        const Vf dxr_h = dxr.host(), dxg_h = dxg.host();
        chk_rel(dxg_h, dxr_h, 0.999, 2.0e-2, "pull_dx_f32");
        chk_rel(bf_host(dxb), dxr_h, 0.999, 2.0e-2, "pull_dx_bf16");
        check_bf16_cast(dxb, dxg_h, "pull_dx_bf16_cast");
        chk_rel(dgg.host(), dgr.host(), 0.999, 2.0e-2, "pull_dgamma_post");
        chk_rel(dqg.host(), dqr.host(), 0.999, 2.0e-2, "pull_dq_bank");
        check_bf16_eq(dxb_o, dxb, "pull_dx_bf16_only");
        EXPECT_LT(cmp_vec(dgo.host(), dgg.host()).mx, 5.0e-5F);
        EXPECT_LT(cmp_vec(dqo.host(), dqg.host()).mx, 5.0e-5F);
    }
}

TEST(V71G4Wave3Test, QkRmsNormBwdBf16G4MatchesFp32) {
    constexpr int kR = 156, kH = 8, kHd = 64, kW = kH * kHd, kS = 4 * kW;
    Rng rng(0x713C03ULL);
    Df qgkv(mrand(rng, sz(kR * kS), -1.0F, 1.0F));
    Df qg(mrand(rng, sz(kW), 0.5F, 1.5F)), kg(mrand(rng, sz(kW), 0.5F, 1.5F));
    Df qn(sz(kR * kW)), kn(sz(kR * kW)), qr(sz(kR * kH)), kr(sz(kR * kH));
    const QkRmsNormConfig cfg{kR, kH, kHd, kS, 1.0e-6F};
    launch_v71_qk_rmsnorm_fwd(cfg, {qgkv, qg, kg, qn, kn, qr, kr}, nullptr);
    Df dqn(mrand(rng, sz(kR * kW), -0.6F, 0.6F)), dkn(mrand(rng, sz(kR * kW), -0.6F, 0.6F));
    Vf hgv = mrand(rng, sz(kR * kS), -0.8F, 0.8F);
    for (int r = 0; r < kR; ++r) {
        std::fill_n(hgv.data() + sz(r * kS), kW, 9.5F);
        std::fill_n(hgv.data() + sz(r * kS + 2 * kW), kW, -9.5F);
    }
    Df gi(hgv), dref(hgv), dqgr(sz(kW)), dkgr(sz(kW)), dqg(sz(kW)), dkg(sz(kW));
    Dev<Bf16> dbf(sz(kR * kS));
    const QkRmsNormBwdViews rv{qgkv, qg, kg, qr, kr, dqn, dkn, dref, dqgr, dkgr};
    const QkRmsNormBf16G4BwdViews gv{qgkv, qg, kg, qr, kr, dqn, dkn, gi, nullptr, dbf, dqg, dkg};
    launch_v71_qk_rmsnorm_bwd(cfg, rv, nullptr);
    launch_v71_qk_rmsnorm_bwd_bf16_g4(cfg, gv, nullptr);
    sync_s();
    const Vf ref_h = dref.host(), got_h = bf_host(dbf);
    constexpr std::array<const char*, 4U> kSlice{"dQ", "dG", "dK", "dV"};
    Vf gs(sz(kR * kW)), rs(sz(kR * kW));
    for (int s = 0; s < 4; ++s) {
        for (int i = 0; i < kR * kW; ++i) {
            const Sz src_i = sz((i / kW) * kS + s * kW + (i % kW));
            gs[sz(i)] = got_h[src_i];
            rs[sz(i)] = ref_h[src_i];
        }
        chk_rel(gs, rs, 0.9995, 1.0e-2, kSlice[sz(s)]);
    }
    chk_rel(dqg.host(), dqgr.host(), 0.9999, 1.0e-3, "dq_gamma");
    chk_rel(dkg.host(), dkgr.host(), 0.9999, 1.0e-3, "dk_gamma");
}

TEST(V71G4Wave3Test, FullModelWave3DualStreamParity) {
    ScopedForceG4 g4;
    ASSERT_TRUE(query_device_profile().is_g4);
    const V71ModelConfig cfg{512, 2, 8, 1024};
    constexpr int kB = 4, kTc = kB * 10, kCap = kB * 12, kBT = kB * kTokenCount;
    V71PolicyParams p_ref(cfg, PrecisionMode::Fp32), p_g4(cfg, kBf);
    init_params(p_ref, 0x713D01ULL, &p_g4);
    GpuBcBufs bufs(cfg, kB, kCap);
    bufs.upload_synth(kTc, cfg.token_width, 0x713D02ULL, g4.s);
    const Sz ws_b = query_device_profile().cublas_ws_bytes, np = p_g4.total_numel();
    V71ForwardWorkspace fw_g(cfg, kB, kCap, kBf);
    V71TrainWorkspace tw_r(cfg, kB, kCap, PrecisionMode::Fp32), tw_g(cfg, kB, kCap, kBf);
    V71OptimState op_r(p_ref), op_g(p_g4);
    V71PolicyRunner runner(ws_b, false);
    V71PolicyTrainer tr_r(32U * 1024U * 1024U, false), tr_g(ws_b, false);
    Df r_log(sz(kCap)), r_v4(sz(kB * 4)), r_vhl(sz(kB * cfg.hl_gauss_bins)), r_enc(sz(kBT * 512));
    const V71ForwardInputs fi{bufs.tok, bufs.desc, bufs.off, bufs.lc, nullptr, kB, kTc, kCap};
    runner.forward(p_g4, fw_g, fi, {r_log, r_v4, r_vhl, r_enc}, g4.s);
    tr_g.forward(p_g4, tw_g, fi, g4.s);
    auto chk = [&](const float* g, const float* r, Sz n, bool exact, const char* tag) {
        const Cmp c = cmp_vec(d2h(g, n, g4.s), d2h(r, n, g4.s));
        EXPECT_TRUE(exact ? (c.mx == 0.0F) : (c.cs > 0.998)) << tag << " cos=" << c.cs;
    };
    chk(r_log, tw_g.logits, sz(kCap), true, "runner_logits");
    chk(r_v4, tw_g.value_4c, sz(kB * 4), true, "runner_v4");
    chk(r_vhl, tw_g.value_hl, sz(kB * cfg.hl_gauss_bins), true, "runner_vhl");
    chk(r_enc, tw_g.enc_final, sz(kBT * 512), true, "runner_enc");

    bufs.run_eager({&p_ref, &tr_r, &tw_r, &op_r}, kTc, true, g4.s);
    bufs.run_eager({&p_g4, &tr_g, &tw_g, &op_g}, kTc, true, g4.s);
    chk(tw_g.logits, tw_r.logits, sz(kTc), false, "logits");
    chk(tw_g.value_4c, tw_r.value_4c, sz(kB * 4), false, "value_4c");
    chk(tw_g.value_hl, tw_r.value_hl, sz(kB * cfg.hl_gauss_bins), false, "value_hl");
    chk(tw_g.b1_logits, tw_r.b1_logits, sz(kB * kTileFaces * 4), false, "b1_logits");
    chk(tw_g.b2a_logits, tw_r.b2a_logits, sz(kB * 3), false, "b2a_logits");
    chk(tw_g.b2b_logits, tw_r.b2b_logits, sz(kB * 3 * kTileFaces), false, "b2b_logits");
    chk(tw_g.b3_hl_logits, tw_r.b3_hl_logits, sz(kB * cfg.hl_gauss_bins), false, "b3_hl_logits");
    chk(tw_g.b3_cls_logits, tw_r.b3_cls_logits, sz(kB * cfg.b3_outcome_classes), false, "b3_cls");
    const Cmp gs = cmp_vec(d2h(op_g.grad_base(), np, g4.s), d2h(op_r.grad_base(), np, g4.s));
    EXPECT_TRUE(gs.rn > 0.0 && gs.cs > 0.998) << "grad cos=" << gs.cs;
}

TEST(V71G4Wave3Test, FullModelWave3GraphReplayParity) {
    ScopedForceG4 g4;
    ASSERT_TRUE(query_device_profile().is_g4);
    const V71ModelConfig cfg{512, 2, 8, 1024};
    constexpr int kB = 4, kAc = kB * 10, kMc = kB * 12;
    V71PolicyParams params(cfg, kBf);
    init_params(params, 0x713E01ULL);
    GpuBcBufs bufs(cfg, kB, kMc);
    const Sz ws_b = query_device_profile().cublas_ws_bytes, np = params.total_numel();
    V71TrainWorkspace tw_e(cfg, kB, kMc, kBf), tw_g(cfg, kB, kMc, kBf);
    V71OptimState op_e(params), op_g(params);
    V71PolicyTrainer tr_e(ws_b, false), tr_g(ws_b, false);
    const GpuBcBufs::Refs re{&params, &tr_e, &tw_e, &op_e}, rg{&params, &tr_g, &tw_g, &op_g};
    bufs.upload_synth(kAc, cfg.token_width, 0x713E02ULL, g4.s);
    bufs.run_eager(re, kAc, true, g4.s);
    const Vf e_los = d2h(bufs.dls, 10U, g4.s), e_grad = d2h(op_e.grad_base(), np, g4.s);
    const Vf nan_e(sz(kMc * 6 * cfg.width), std::numeric_limits<float>::quiet_NaN());
    const Vf nan_d(sz(kMc * 4 * cfg.width), nan_e[0]);
    h2d(tw_g.edit_in, nan_e, g4.s);
    h2d(tw_g.desc_in, nan_d, g4.s);
    sync_s(g4.s);
    V71BcGraphRunnerG4 runner;
    Vf w_los, w_grad;
    for (int round = 0; round < 3; ++round) {
        bufs.upload_synth(kAc, cfg.token_width, 0x713E02ULL, g4.s);
        runner.run_microbatch(bufs.args(rg, kAc, true), g4.s);
        const Vf gl = d2h(bufs.dls, 10U, g4.s), gg = d2h(op_g.grad_base(), np, g4.s);
        EXPECT_LT(cmp_vec(gl, e_los).mx, 3.0e-3F) << "r=" << round;
        const Cmp ce = cmp_vec(gg, e_grad);
        EXPECT_TRUE(ce.rn > 0.0 && ce.cs > 0.9999) << "r=" << round;
        if (round == 0) {
            w_los = gl;
            w_grad = gg;
        } else {
            EXPECT_LT(cmp_vec(gl, w_los).mx, 1.0e-5F) << "r=" << round;
            chk_abs(gg, w_grad, 0.999999, 1.0e-5F, "graph_vs_warmup");
        }
    }
    EXPECT_TRUE(runner.graph_replays() == 2U && runner.eager_fallbacks() <= 1U);
}

}  // namespace
