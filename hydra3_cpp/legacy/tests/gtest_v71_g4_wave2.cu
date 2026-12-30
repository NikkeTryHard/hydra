#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/g4_opt.cuh"

namespace {

using hydra3::cuda_check;
using hydra3::GpuArena;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
using Bf16 = __nv_bfloat16;
using i8 = std::int8_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Vf = std::vector<float>;
using Rng = std::mt19937_64;
using Sz = std::size_t;

Sz sz(int n) noexcept {
    return static_cast<Sz>(n);
}

void sync_s(cudaStream_t s = nullptr) {
    cuda_check(s != nullptr ? cudaStreamSynchronize(s) : cudaDeviceSynchronize(), "sync");
}

template <typename T>
void h2d(T* d, const std::vector<T>& v, cudaStream_t s = nullptr) {
    if (!v.empty()) {
        const Sz nb = v.size() * sizeof(T);
        cuda_check(cudaMemcpyAsync(d, v.data(), nb, cudaMemcpyHostToDevice, s), "h2d");
    }
}

template <typename T>
std::vector<T> d2h(const T* p, Sz n, cudaStream_t s = nullptr) {
    std::vector<T> o(n);
    if (n > 0U) {
        cuda_check(cudaMemcpyAsync(o.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s), "d2h");
        sync_s(s);
    }
    return o;
}

template <typename T>
struct Dev {
    GpuArena buf;
    Sz n = 0U;

    explicit Dev(Sz c) : buf(std::max<Sz>(c, 1U) * sizeof(T)), n(c) {
        buf.zero_async(nullptr);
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

struct StreamGuard {
    cudaStream_t s = nullptr;

    StreamGuard() {
        cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    }

    ~StreamGuard() {
        if (s != nullptr) {
            (void)cudaStreamDestroy(s);
        }
    }

    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
};

using Df = Dev<float>;

Vf mrand(Rng& rng, Sz n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    Vf out(n);
    for (float& x : out) {
        x = dist(rng);
    }
    return out;
}

std::pair<float, double> cmp_vec(const Vf& a, const Vf& b) {
    EXPECT_EQ(a.size(), b.size());
    float mx = 0.0F;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (Sz i = 0U; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]), vb = static_cast<double>(b[i]);
        EXPECT_TRUE(std::isfinite(va) && std::isfinite(vb)) << "i=" << i;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return {mx, (den > 0.0) ? (dot / den) : ((na == 0.0 && nb == 0.0) ? 1.0 : 0.0)};
}

void check_pair(const Vf& got, const Vf& ref, double min_c, float max_e, const char* tag) {
    const auto [me, cs] = cmp_vec(got, ref);
    EXPECT_GT(cs, min_c) << tag;
    EXPECT_LT(me, max_e) << tag;
}

void check_bf16_cast(const Dev<Bf16>& got_d, const Df& src_d, const char* tag) {
    Dev<Bf16> ref_d(src_d.n);
    launch_v71_cast_f32_to_bf16(src_d, ref_d, src_d.n, false, 0ULL, 0U, nullptr);
    sync_s();
    const auto g = got_d.host(), r = ref_d.host();
    ASSERT_EQ(g.size(), r.size()) << tag;
    for (Sz i = 0U; i < g.size(); ++i) {
        ASSERT_EQ(__bfloat16_as_ushort(g[i]), __bfloat16_as_ushort(r[i])) << tag << " i=" << i;
    }
}

Vf slice_4w(const Vf& src, int rows, int w, int slot) {
    Vf out(sz(rows * w));
    for (int i = 0; i < rows * w; ++i) {
        out[sz(i)] = src[sz((i / w) * 4 * w + slot * w + (i % w))];
    }
    return out;
}

void init_params(V71PolicyParams& p, u64 seed) {
    Rng rng(seed);
    p.init_seeded(seed, nullptr);
    const int qid = p.ids().attnres_q;
    h2d(p.f32_ptr(qid), mrand(rng, p.specs()[sz(qid)].numel, -0.2F, 0.2F));
    sync_s();
    if (p.precision() == PrecisionMode::Bf16Sr) {
        p.sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
    }
}

template <typename T>
T* bump(std::byte*& p, std::size_t n) noexcept {
    auto* out = reinterpret_cast<T*>(p);
    p += (n * sizeof(T) + 63U) & ~std::size_t{63U};
    return out;
}

struct RunRefs {
    const V71PolicyParams* p;
    V71PolicyTrainer* tr;
    V71TrainWorkspace* w;
    V71OptimState* opt;
};

struct GpuBcBufs {
    GpuArena arena;
    float *tok, *st4, *aw, *b3d, *d_logits, *d_val4, *d_b1, *d_b2a, *d_b2b, *d_b3_hl, *d_b3_cls,
        *d_losses;
    i8* desc;
    u32* off;
    u8 *lc, *ch, *b1, *b2a, *b3c;
    u64* b2b;
    int B, mc;

    GpuBcBufs(const V71ModelConfig& cfg, int b_in, int mc_in)
        : arena(512U * 1024U), B(b_in), mc(mc_in) {
        arena.zero_async(nullptr);
        sync_s();
        auto* p = arena.at<std::byte>(0U);
        tok = bump<float>(p, sz(B * kTokenCount * cfg.token_width));
        desc = bump<i8>(p, sz(mc * kActionWidth));
        off = bump<u32>(p, sz(B));
        lc = bump<u8>(p, sz(B));
        ch = bump<u8>(p, sz(B));
        st4 = bump<float>(p, sz(B * 4));
        aw = bump<float>(p, sz(B));
        b1 = bump<u8>(p, sz(B * kTileFaces));
        b2a = bump<u8>(p, sz(B * 3));
        b2b = bump<u64>(p, sz(B * 3));
        b3d = bump<float>(p, sz(B));
        b3c = bump<u8>(p, sz(B));
        d_logits = bump<float>(p, sz(mc));
        d_val4 = bump<float>(p, sz(B * 4));
        d_b1 = bump<float>(p, sz(B * kTileFaces * 4));
        d_b2a = bump<float>(p, sz(B * 3));
        d_b2b = bump<float>(p, sz(B * 3 * kTileFaces));
        d_b3_hl = bump<float>(p, sz(B * cfg.hl_gauss_bins));
        d_b3_cls = bump<float>(p, sz(B * cfg.b3_outcome_classes));
        d_losses = bump<float>(p, 10U);
        EXPECT_LE(static_cast<Sz>(p - arena.at<std::byte>(0U)), arena.bytes());
    }

    void upload_synth(int ac, int tw, u64 seed, cudaStream_t s) const {
        Rng rng(seed);
        std::vector<u32> hoff(sz(B));
        std::vector<u8> hlc(sz(B)), hch(sz(B)), hb1(sz(B * kTileFaces)), hb2a(sz(B * 3)),
            hb3c(sz(B));
        std::vector<u64> hb2b(sz(B * 3));
        Vf htok = mrand(rng, sz(B * kTokenCount * tw), -0.35F, 0.35F);
        Vf hst4(sz(B * 4)), haw = mrand(rng, sz(B), 0.6F, 1.8F),
                            hb3d = mrand(rng, sz(B), -0.8F, 0.8F);
        constexpr std::array<float, 4U> kP{0.4F, 0.3F, 0.2F, 0.1F};
        int cur = 0;
        for (int b = 0; b < B; ++b) {
            const int c = (ac / B) + (b < (ac % B) ? 1 : 0);
            hoff[sz(b)] = static_cast<u32>(cur);
            hlc[sz(b)] = static_cast<u8>(c);
            hch[sz(b)] = static_cast<u8>((b * 3 + 1) % std::max(c, 1));
            hb3c[sz(b)] = static_cast<u8>(b % 4);
            cur += c;
            for (int k = 0; k < 4; ++k) {
                hst4[sz(b * 4 + k)] = kP[sz((b + k) & 3)];
            }
            for (int t = 0; t < kTileFaces; ++t) {
                const Sz pt = sz((b * kTokenCount + t) * tw), bi = sz(b * kTileFaces + t);
                const int own = (b + t) % 5;
                htok[pt] = static_cast<float>(own);
                htok[pt + 1U] = (own > 0 && ((b + t) & 1) != 0) ? 1.0F : 0.0F;
                hb1[bi] = static_cast<u8>((bi % 9U == 0U) ? 255U : (bi % 4U));
            }
            for (int o = 0; o < 3; ++o) {
                const Sz oi = sz(b * 3 + o);
                hb2a[oi] = static_cast<u8>(oi & 1U);
                hb2b[oi] = (1ULL << (oi % 34U)) | (1ULL << ((oi * 7U + 3U) % 34U));
            }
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

    V71BcGraphMicroArgs args(RunRefs r, int ac, bool zgf) const noexcept {
        const V71BcGraphMicroArgs a{r.p,    r.tr,  r.w,   r.opt,   tok,      desc,
                                    off,    lc,    ch,    st4,     aw,       b1,
                                    b2a,    b2b,   b3d,   b3c,     d_logits, d_val4,
                                    d_b1,   d_b2a, d_b2b, d_b3_hl, d_b3_cls, d_losses,
                                    B,      ac,    mc,    true,    zgf,      0.5F,
                                    0.015F, 0.10F, 0.05F, 0.10F,   0.15F,    0.10F};
        return a;
    }

    void run_eager(RunRefs r, int ac, bool zgf, cudaStream_t s) const {
        const V71ModelConfig& c = r.p->config();
        V71TrainWorkspace& w = *r.w;
        const V71ForwardInputs fi{tok, desc, off, lc, nullptr, B, ac, mc};
        r.tr->forward(*r.p, w, fi, s);
        BcV71LossConfig lcfg{B, ac, mc, 0.5F, 0.015F};
        lcfg.w_b3_cls = 0.10F;
        lcfg.b3_classes = c.b3_outcome_classes;
        const float *wl = w.logits, *wv = w.value_4c, *wbc = w.b3_cls_logits;
        const BcV71LossViews
            lv{wl, desc, off, lc, ch, aw, wv, st4, wbc, b3c, d_logits, d_val4, d_b3_cls, d_losses};
        launch_v71_bc_loss_bwd(lcfg, lv, s);
        const BeliefV71Config bcfg{B, c.belief_rank, 0.10F, 0.05F, 0.10F};
        const float *wb1 = w.b1_logits, *w2a = w.b2a_logits, *w2b = w.b2b_logits;
        float *dl6 = d_losses + 6, *dl9 = d_losses + 9;
        const BeliefV71LossViews bv{wb1, b1, w2a, b2a, w2b, b2b, nullptr, d_b1, d_b2a, d_b2b, dl6};
        launch_v71_belief_loss_bwd(bcfg, bv, s);
        cuda_check(cudaMemsetAsync(dl9, 0, sizeof(float), s), "zero hl");
        const HlGaussV71Config hlc{B, c.hl_gauss_bins, -1.0F, 1.0F, 0.075F, 0.15F};
        launch_v71_hl_gauss_loss_bwd(hlc, {w.b3_hl_logits, b3d, nullptr, d_b3_hl, dl9, nullptr}, s);
        const V71BackwardGrads
            bg{d_logits, d_val4, nullptr, d_b1, d_b2a, d_b2b, d_b3_hl, d_b3_cls, false, zgf};
        r.tr->backward(*r.p, w, *r.opt, fi, bg, s);
    }
};

TEST(V71G4Wave2Test, AttnG1TcG4FwdBwdParity) {
    constexpr int kB = 4, kT = 39, kH = 8, kHD = 64, kW = kH * kHD, kBT = kB * kT;
    const Sz n_w = sz(kBT * kW), n_4w = sz(kBT * 4 * kW), n_lse = sz(kB * kH * kT);
    Rng rng(0x71A771ULL);
    Vf hqgkv = mrand(rng, n_4w, -0.8F, 0.8F);
    for (int i = 0; i < kBT * kW; ++i) {
        float& g = hqgkv[sz((i / kW) * 4 * kW + kW + (i % kW))];
        g = ((i % 17) == 0) ? -4.0F : (((i % 19) == 0) ? 4.0F : g);
    }
    Df q(mrand(rng, n_w, -0.6F, 0.6F)), k(mrand(rng, n_w, -0.6F, 0.6F)), qgkv(hqgkv),
        dout(mrand(rng, n_w, -0.6F, 0.6F));
    Df out_r(n_w), raw_r(n_w), lse_r(n_lse), st_r(sz(kH * 4));
    Df out_g(n_w), raw_g(n_w), lse_g(n_lse), st_g(sz(kH * 4));
    Dev<Bf16> out_bf(n_w);
    const AttnG1Config fcfg{kB, kT, kH, kHD, true}, bcfg{kB, kT, kH, kHD, false};
    launch_v71_attn_g1_fwd(fcfg, {q, k, qgkv, out_r, lse_r, raw_r, st_r}, nullptr);
    launch_v71_attn_g1_fwd_tc_g4(fcfg, {q, k, qgkv, out_g, out_bf, lse_g, raw_g, st_g}, nullptr);
    sync_s();
    const Vf ho_g = out_g.host(), hs_r = st_r.host();
    check_pair(ho_g, out_r.host(), 0.9995, 2.0e-2F, "out_gated");
    check_pair(raw_g.host(), raw_r.host(), 0.9995, 2.0e-2F, "attn_raw");
    check_pair(lse_g.host(), lse_r.host(), 0.9995, 2.0e-2F, "lse");
    const auto got_bf = out_bf.host();
    for (Sz i = 0U; i < ho_g.size(); ++i) {
        const auto a = __bfloat16_as_ushort(got_bf[i]);
        const auto b = __bfloat16_as_ushort(__float2bfloat16_rn(ho_g[i]));
        ASSERT_EQ(a, b);
    }
    EXPECT_LT(cmp_vec(st_g.host(), hs_r).first, 1.0e-2F);
    EXPECT_GT(hs_r[2], 0.0F);
    EXPECT_GT(hs_r[3], 0.0F);

    Df dq_r(n_w), dk_r(n_w), dgkv_r(n_4w), dq_g(n_w), dk_g(n_w), dgkv_g(n_4w);
    launch_v71_attn_g1_bwd(bcfg, {q, k, qgkv, raw_r, lse_r, dout, dq_r, dk_r, dgkv_r}, nullptr);
    launch_v71_attn_g1_bwd_tc_g4(
        bcfg,
        {q, k, qgkv, raw_r, lse_r, dout, dq_g, dk_g, dgkv_g},
        nullptr
    );
    sync_s();
    const Vf hg_r = dgkv_r.host(), hg_g = dgkv_g.host();
    check_pair(dq_g.host(), dq_r.host(), 0.999, 3.0e-2F, "dq_norm");
    check_pair(dk_g.host(), dk_r.host(), 0.999, 3.0e-2F, "dk_norm");
    check_pair(hg_g, hg_r, 0.999, 3.0e-2F, "dqgkv");
    check_pair(slice_4w(hg_g, kBT, kW, 1), slice_4w(hg_r, kBT, kW, 1), 0.999, 3.0e-2F, "dG");
    check_pair(slice_4w(hg_g, kBT, kW, 3), slice_4w(hg_r, kBT, kW, 3), 0.999, 3.0e-2F, "dV");
}

TEST(V71G4Wave2Test, FusedRmsNormAndGeluBf16Parity) {
    Rng rng(0x71F05EDULL);
    constexpr int kR = 32, kW = 512, kF = 1408;
    const Sz n_w = sz(kR * kW), n_f = sz(kR * kF);
    using Dp = std::pair<const Df*, const Df*>;
    auto near5 = [](const Df& a, const Df& b) {
        EXPECT_LT(cmp_vec(a.host(), b.host()).first, 1.0e-5F);
    };
    const auto mr = [&](Sz n, float a, float b) {
        return mrand(rng, n, a, b);
    };
    Df x(mr(n_w, -1.0F, 1.0F)), g(mr(sz(kW), 0.5F, 1.5F)), dy(mr(n_w, -0.6F, 0.6F));
    Df yr(n_w), yg(n_w), rr(sz(kR)), rg(sz(kR)), dxr(n_w), dxg(n_w), dgr(sz(kW)), dgg(sz(kW)),
        dr(sz(kR)), dg(sz(kR));
    Dev<Bf16> ybf(n_w), dxbf(n_w);
    const RmsNormConfig rc{kR, kW, 1.0e-6F, false};
    for (const bool wt : {true, false}) {
        auto opt = [&](const Df& d) {
            return wt ? static_cast<float*>(d) : nullptr;
        };
        dgr.buf.zero_async(nullptr);
        dgg.buf.zero_async(nullptr);
        launch_v71_rmsnorm_fwd(rc, {x, opt(g), yr, rr}, nullptr);
        launch_v71_rmsnorm_fwd_bf16_g4(rc, {x, opt(g), yg, ybf, rg}, nullptr);
        launch_v71_rmsnorm_bwd(rc, {x, opt(g), rr, dy, dxr, opt(dgr), dr}, nullptr);
        launch_v71_rmsnorm_bwd_bf16_g4(rc, {x, opt(g), rg, dy, dxg, dxbf, opt(dgg), dg}, nullptr);
        sync_s();
        for (const Dp& pr : {Dp{&yg, &yr}, Dp{&rg, &rr}, Dp{&dxg, &dxr}, Dp{&dg, &dr}}) {
            near5(*pr.first, *pr.second);
        }
        if (wt) {
            near5(dgg, dgr);
        }
        check_bf16_cast(ybf, yg, "rms_fwd_bf16");
        check_bf16_cast(dxbf, dxg, "rms_bwd_bf16");
    }

    Df gx(mr(n_f, -3.0F, 3.0F)), gb(mr(sz(kF), -0.4F, 0.4F)), gdy(mr(n_f, -0.6F, 0.6F));
    Df gyr(n_f), gyg(n_f), gpr(n_f), gpg(n_f), dxr2(n_f), dxg2(n_f), dbr(sz(kF)), dbg(sz(kF));
    Dev<Bf16> gybf(n_f), dxbf2(n_f);
    const GeluErffConfig gf{kR, kF, true}, gc{kR, kF, false};
    launch_v71_gelu_erff_fwd(gf, {gx, gb, gyr, gpr, nullptr, nullptr}, nullptr);
    launch_v71_gelu_erff_fwd_bf16_g4(gf, {gx, gb, gyg, gybf, gpg, nullptr, nullptr}, nullptr);
    launch_v71_gelu_erff_bwd(gc, {gpr, nullptr, dxr2, nullptr, gdy, dbr}, nullptr);
    launch_v71_gelu_erff_bwd_bf16_g4(gc, {gpg, nullptr, dxg2, dxbf2, nullptr, gdy, dbg}, nullptr);
    sync_s();
    for (const Dp& pr : {Dp{&gyg, &gyr}, Dp{&gpg, &gpr}, Dp{&dxg2, &dxr2}, Dp{&dbg, &dbr}}) {
        near5(*pr.first, *pr.second);
    }
    check_bf16_cast(gybf, gyg, "gelu_fwd_bf16");
    check_bf16_cast(dxbf2, dxg2, "gelu_bwd_bf16");
}

TEST(V71G4Wave2Test, FullTrainerG4PathParityAndZeroNan) {
    const V71ModelConfig cfg{512, 2, 8, 1408};
    constexpr int kB = 8, kTc = kB * 10, kCap = kB * 12;
    V71PolicyParams p_ref(cfg, PrecisionMode::Fp32), p_g4(cfg, PrecisionMode::Bf16Sr);
    init_params(p_ref, 0x71F011ULL);
    Vf wh;
    p_ref.copy_f32_to_host(wh, nullptr);
    p_g4.copy_f32_from_host(wh, nullptr);
    p_g4.sync_bf16_from_f32(false, 0ULL, 0U, nullptr);

    GpuBcBufs bufs(cfg, kB, kCap);
    bufs.upload_synth(kTc, cfg.token_width, 0x71F012ULL, nullptr);
    const Sz ws_b = hydra3::query_device_profile().cublas_ws_bytes;
    const PrecisionMode bf = PrecisionMode::Bf16Sr;
    V71TrainWorkspace tw_r(cfg, kB, kCap, PrecisionMode::Fp32), tw_g(cfg, kB, kCap, bf);
    V71OptimState op_r(p_ref), op_g(p_g4);
    V71PolicyTrainer tr_r(32U * 1024U * 1024U, false), tr_g(ws_b, true);
    bufs.run_eager({&p_ref, &tr_r, &tw_r, &op_r}, kTc, true, nullptr);
    bufs.run_eager({&p_g4, &tr_g, &tw_g, &op_g}, kTc, true, nullptr);
    sync_s();
    auto chk = [](const float* g, const float* r, Sz n, const char* tag) {
        EXPECT_GT(cmp_vec(d2h(g, n), d2h(r, n)).second, 0.995) << tag;
    };
    chk(tw_g.logits, tw_r.logits, sz(kTc), "logits");
    chk(tw_g.value_4c, tw_r.value_4c, sz(kB * 4), "value_4c");
    chk(tw_g.b1_logits, tw_r.b1_logits, sz(kB * 34 * 4), "b1");
    chk(tw_g.b2a_logits, tw_r.b2a_logits, sz(kB * 3), "b2a");
    chk(tw_g.b2b_logits, tw_r.b2b_logits, sz(kB * 3 * 34), "b2b");
    chk(tw_g.b3_hl_logits, tw_r.b3_hl_logits, sz(kB * cfg.hl_gauss_bins), "b3_hl");
    chk(tw_g.b3_cls_logits, tw_r.b3_cls_logits, sz(kB * cfg.b3_outcome_classes), "b3_cls");
    const Vf g_r = d2h(op_r.grad_base(), p_ref.total_numel()),
             g_g = d2h(op_g.grad_base(), p_g4.total_numel());
    double g2 = 0.0;
    for (float v : g_g) {
        g2 += static_cast<double>(v) * static_cast<double>(v);
    }
    EXPECT_GT(g2, 0.0);
    EXPECT_GT(cmp_vec(g_g, g_r).second, 0.995);
}

TEST(V71G4Wave2Test, BucketedBcGraphRunnerG4MatchesEager) {
    const V71ModelConfig cfg{512, 2, 8, 1408};
    constexpr int kB = 4, kMc = kB * 28;
    constexpr std::array<int, 4U> kAc{kB * 6, kB * 10, kB * 14, kB * 18};
    V71PolicyParams params(cfg, PrecisionMode::Bf16Sr);
    init_params(params, 0x7168A9ULL);
    StreamGuard st;
    GpuBcBufs bufs(cfg, kB, kMc);
    const Sz ws_b = hydra3::query_device_profile().cublas_ws_bytes;
    const PrecisionMode bf = PrecisionMode::Bf16Sr;
    V71TrainWorkspace tw_e(cfg, kB, kMc, bf), tw_g(cfg, kB, kMc, bf);
    V71OptimState op_e(params), op_g(params);
    V71PolicyTrainer tr_e(ws_b, false), tr_g(ws_b, false);
    const RunRefs re{&params, &tr_e, &tw_e, &op_e}, rg{&params, &tr_g, &tw_g, &op_g};
    std::array<Vf, 4U> e_los{}, w_los{};
    for (Sz m = 0U; m < 4U; ++m) {
        bufs.upload_synth(kAc[m], cfg.token_width, 0x7168B0ULL + m, st.s);
        bufs.run_eager(re, kAc[m], m == 0U, st.s);
        e_los[m] = d2h(bufs.d_losses, 10U, st.s);
    }
    const Vf e_grad = d2h(op_e.grad_base(), params.total_numel(), st.s);

    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const Vf nan_e(sz(kMc * 6 * cfg.width), kNan), nan_d(sz(kMc * 4 * cfg.width), kNan);
    h2d(tw_g.edit_in, nan_e, st.s);
    h2d(tw_g.desc_in, nan_d, st.s);
    sync_s(st.s);
    V71BcGraphRunnerG4 runner;
    Vf w_grad;
    for (int round = 0; round < 3; ++round) {
        for (Sz m = 0U; m < 4U; ++m) {
            bufs.upload_synth(kAc[m], cfg.token_width, 0x7168B0ULL + m, st.s);
            runner.run_microbatch(bufs.args(rg, kAc[m], m == 0U), st.s);
            const Vf gl = d2h(bufs.d_losses, 10U, st.s);
            EXPECT_LT(cmp_vec(gl, e_los[m]).first, 3.0e-3F) << "r=" << round << " m=" << m;
            if (round == 0) {
                w_los[m] = gl;
            } else {
                EXPECT_LT(cmp_vec(gl, w_los[m]).first, 1.0e-5F) << "g r=" << round << " m=" << m;
            }
        }
        const Vf gg = d2h(op_g.grad_base(), params.total_numel(), st.s);
        EXPECT_GT(cmp_vec(gg, e_grad).second, 0.9999) << "r=" << round;
        if (round == 0) {
            w_grad = gg;
        } else {
            check_pair(gg, w_grad, 0.999999, 1.0e-5F, "graph_vs_warmup");
        }
    }
    EXPECT_GT(runner.graph_replays(), 0U);
    EXPECT_EQ(runner.graph_replays(), 8U);
    EXPECT_EQ(runner.eager_fallbacks(), 4U);
}

}  // namespace
