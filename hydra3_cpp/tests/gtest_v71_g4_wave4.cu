#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <type_traits>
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
constexpr std::nullptr_t kN = nullptr;
constexpr V71ModelConfig kCfg{512, 2, 8, 1408};
constexpr int kB8 = 8, kAc8 = kB8 * 10, kMc8 = kB8 * 12, kBT8 = kB8 * kTokenCount;
static_assert((kBT8 % 8) == 0);

Sz sz(int n) noexcept {
    return static_cast<Sz>(n);
}

void sync_s(cudaStream_t s = kN) {
    cuda_check(s != kN ? cudaStreamSynchronize(s) : cudaDeviceSynchronize(), "sync");
}

template <typename T>
void h2d(T* d, const T* src, Sz n, cudaStream_t s = kN) {
    cuda_check(cudaMemcpyAsync(d, src, n * sizeof(T), cudaMemcpyHostToDevice, s), "h2d");
    sync_s(s);
}

template <typename T>
std::vector<T> d2h(const T* p, Sz n, cudaStream_t s = kN) {
    std::vector<T> o(n);
    cuda_check(cudaMemcpyAsync(o.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s), "d2h");
    sync_s(s);
    return o;
}

void fill_u(Rng& rng, float* dst, Sz n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (Sz i = 0U; i < n; ++i) {
        dst[i] = dist(rng);
    }
}

template <typename T>
struct Dev {
    GpuArena buf;
    Sz n = 0U;

    explicit Dev(Sz c) : buf(std::max<Sz>(c, 1U) * sizeof(T)), n(c) {
        buf.zero_async(kN);
    }

    Dev(Rng& rng, Sz c, float lo, float hi) : Dev(c) {
        Vf h(c);
        fill_u(rng, h.data(), c, lo, hi);
        h2d(buf.at<T>(0U), h.data(), c);
    }

    explicit Dev(const Dev<float>& src) : Dev(src.n) {
        launch_v71_cast_f32_to_bf16(src, buf.at<Bf16>(0U), src.n, false, 0ULL, 0U, kN);
    }

    Vf f32() const {
        if constexpr (std::is_same_v<T, Bf16>) {
            const auto h = d2h<Bf16>(buf.at<Bf16>(0U), n);
            Vf out(n);
            for (Sz i = 0U; i < n; ++i) {
                out[i] = __bfloat162float(h[i]);
            }
            return out;
        } else {
            return d2h<float>(buf.at<float>(0U), n);
        }
    }

    operator T*() const noexcept {
        return buf.at<T>(0U);
    }
};

using Df = Dev<float>;
using Db = Dev<Bf16>;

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

void chk_rel(const Vf& g, const Vf& r, double mc, double ml2, const char* tag) {
    const Cmp c = cmp_vec(g, r);
    EXPECT_TRUE(c.rn > 0.0 && c.cs > mc && c.rl2 < ml2) << tag << " cos=" << c.cs;
}

void init_params(V71PolicyParams& p, std::uint64_t seed, V71PolicyParams* dst = kN) {
    Rng rng(seed);
    p.init_seeded(seed, kN);
    const int qid = p.ids().attnres_q;
    Vf q(p.specs()[sz(qid)].numel), wh;
    fill_u(rng, q.data(), q.size(), -0.2F, 0.2F);
    h2d(p.f32_ptr(qid), q.data(), q.size());
    if (p.precision() == kBf) {
        p.sync_bf16_from_f32(false, 0ULL, 0U, kN);
    }
    if (dst != kN) {
        p.copy_f32_to_host(wh, kN);
        dst->copy_f32_from_host(wh, kN);
        dst->sync_bf16_from_f32(false, 0ULL, 0U, kN);
    }
    sync_s();
}

struct TrainPack {
    V71TrainWorkspace w;
    V71OptimState op;
    V71PolicyTrainer tr;

    TrainPack(const V71PolicyParams& p, Sz ws)
        : w(p.config(), kB8, kMc8, p.precision()), op(p), tr(ws, false) {}
};

struct BcPtrs {
    float *tok, *st4, *aw, *dl, *dv4, *dls;
    i8* desc;
    std::uint32_t* off;
    u8 *lc, *ch;

    Sz bind(std::byte* base) noexcept {
        std::byte* p = base;
        auto al = [&]<typename T>(T*& dst, Sz n) noexcept {
            dst = reinterpret_cast<T*>(p);
            p += (n * sizeof(T) + 63U) & ~Sz{63U};
        };
        const Sz bs = sz(kB8), b4 = sz(kB8 * 4), bw = sz(kBT8 * kCfg.token_width);
        float** fp[] = {&tok, &st4, &aw, &dl, &dv4, &dls};
        const Sz fn[] = {bw, b4, bs, sz(kMc8), b4, 10U};
        for (Sz i = 0U; i < 6U; ++i) {
            al(*fp[i], fn[i]);
        }
        al(desc, sz(kMc8 * kActionWidth));
        al(off, bs);
        al(lc, bs);
        al(ch, bs);
        return static_cast<Sz>(p - base);
    }
};

struct GpuBcEnv : BcPtrs {
    std::string prev;
    bool had = false;
    cudaStream_t s = kN;
    GpuArena arena{256U * 1024U};
    Sz used = 0U, ws_b = 0U;

    GpuBcEnv() {
        if (const char* cur = std::getenv("HYDRA3_FORCE_G4_PROFILE"); cur != kN) {
            prev = cur;
            had = true;
        }
        (void)setenv("HYDRA3_FORCE_G4_PROFILE", "1", 1);
        EXPECT_TRUE(query_device_profile().is_g4);
        ws_b = query_device_profile().cublas_ws_bytes;
        cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        used = bind(arena.at<std::byte>(0U));
        EXPECT_LE(used, arena.bytes());
        arena.zero_async(s);
    }

    ~GpuBcEnv() {
        (void)cudaStreamDestroy(s);
        (void)(had ? setenv("HYDRA3_FORCE_G4_PROFILE", prev.c_str(), 1)
                   : unsetenv("HYDRA3_FORCE_G4_PROFILE"));
    }

    void upload(std::uint64_t seed) const {
        Rng rng(seed);
        std::vector<std::byte> hbuf(used);
        BcPtrs h{};
        (void)h.bind(hbuf.data());
        fill_u(rng, h.tok, sz(kBT8 * kTokenWidth), -0.35F, 0.35F);
        fill_u(rng, h.aw, sz(kB8), 0.6F, 1.8F);
        for (int b = 0; b < kB8; ++b) {
            h.off[b] = static_cast<std::uint32_t>(b * 10);
            h.lc[b] = u8{10};
            h.ch[b] = static_cast<u8>((b * 3 + 1) % 10);
            for (int k = 0; k < 4; ++k) {
                h.st4[b * 4 + k] = 0.4F - 0.1F * static_cast<float>((b + k) & 3);
            }
            for (int t = 0; t < kTileFaces; ++t) {
                const int pt = (b * kTokenCount + t) * kTokenWidth;
                h.tok[pt] = static_cast<float>((b + t) % 5);
                h.tok[pt + 1] = (((b + t) % 5) > 0 && ((b + t) & 1) != 0) ? 1.0F : 0.0F;
            }
        }
        std::fill_n(h.desc, sz(kMc8 * kActionWidth), i8{127});
        for (int r = 0; r < kAc8; ++r) {
            i8* row = h.desc + sz(r * kActionWidth);
            std::fill_n(row, kActionWidth, i8{-1});
            row[0] = static_cast<i8>(r % kNumActionsV71);
            row[1] = static_cast<i8>(r % kActionKindCount);
            row[2] = static_cast<i8>((r % 5 == 4) ? -1 : (r % 4));
            row[3] = static_cast<i8>((r % 7 == 0) ? -1 : ((r * 7) % kTileFaces));
            row[4] = row[11] = static_cast<i8>(r & 1);
            row[5] = static_cast<i8>((r >> 1) & 1);
            row[6] = static_cast<i8>(r % 3 == 0);
            row[7] = static_cast<i8>((r * 5 + 1) % kTileFaces);
            row[8] = static_cast<i8>((r * 3 + 2) % kTileFaces);
            row[15] = static_cast<i8>((r >> 2) & 1);
        }
        h2d(arena.at<std::byte>(0U), hbuf.data(), used, s);
    }

    V71BcGraphMicroArgs args(const V71PolicyParams& p, TrainPack& pk) const noexcept {
        return {&p, &pk.tr, &pk.w, &pk.op, tok, desc, off, lc, ch,  st4, aw,   kN,   kN,    kN,  kN,
                kN, dl,     dv4,   kN,     kN,  kN,   kN,  kN, dls, kB8, kAc8, kMc8, false, true};
    }

    void run_eager(const V71PolicyParams& p, TrainPack& pk) const {
        const V71ForwardInputs fi{tok, desc, off, lc, kN, kB8, kAc8, kMc8};
        pk.tr.forward(p, pk.w, fi, s);
        const float *wl = pk.w.logits, *wv = pk.w.value_4c;
        const BcV71LossViews lv{wl, desc, off, lc, ch, aw, wv, st4, kN, kN, dl, dv4, kN, dls};
        launch_v71_bc_loss_bwd({kB8, kAc8, kMc8}, lv, s);
        cuda_check(cudaMemsetAsync(dls + 6, 0, 4U * sizeof(float), s), "zero b");
        pk.tr.backward(p, pk.w, pk.op, fi, {dl, dv4, kN, kN, kN, kN, kN, kN, false, true}, s);
    }
};

TEST(V71G4Wave4Test, ZeroAtomicPullBwdCoeffGemmMatchesFp32) {
    constexpr int kR = kBT8, kW = 512, kQ = 17;
    const Sz re = sz(kR * kW), aq_n = sz(kR * kQ);
    Rng rng(0x714A01ULL);
    Df vf(rng, sz(kQ) * re, -0.8F, 0.8F), qa(rng, sz(kQ * kW), -0.4F, 0.4F),
        gp(rng, sz(kQ * kW), 0.5F, 1.5F), dln(rng, vf.n, -0.6F, 0.6F);
    Df ab(sz(kQ) * aq_n), rb(ab.n), dyf(vf.n), mr(sz(kQ * kR)), mg(mr.n), xq(re), lnt(re),
        lrq(sz(kR));
    Db vb(vf), dyb(vf.n), dxb(re), py_bf(re), cbf(sz(kQ * kR));
    const RmsNormConfig rc{kR, kW, 1.0e-6F, false};
    for (int q = 0; q < kQ; ++q) {
        const SublayerAttnResConfig fc{kR, kW, q + 1, kQ, 1.0e-6F};
        const Sz qo = sz(q) * re, qk = sz(q * kR), ao = sz(q) * aq_n;
        const float *qp = qa + sz(q * kW), *gqp = gp + sz(q * kW), *dl = dln + qo;
        launch_v71_sublayer_attnres_fwd(fc, {vf, qp, xq, ab + ao, rb + ao}, kN);
        launch_v71_rmsnorm_fwd(rc, {xq, gqp, lnt, lrq}, kN);
        launch_v71_rmsnorm_bwd(rc, {xq, gqp, lrq, dl, dyf + qo, kN, mr + qk}, kN);
        launch_v71_rmsnorm_bwd_bf16_g4(rc, {xq, gqp, lrq, dl, kN, dyb + qo, kN, mg + qk}, kN);
    }
    Df px(rng, re, -1.0F, 1.0F), pg(rng, sz(kW), 0.5F, 1.5F), py(re), pr(sz(kR)), pr_bf(sz(kR));
    Db px_bf(px);
    launch_v71_rmsnorm_fwd(rc, {px, pg, py, pr}, kN);
    launch_v71_rmsnorm_fwd_bf16_g4(rc, {kN, pg, kN, py_bf, pr_bf, px_bf}, kN);
    sync_s();
    chk_rel(py_bf.f32(), py.f32(), 0.999, 2.0e-2, "post_rmsnorm_bf16_in");
    CublasLtContext cublas(32U * 1024U * 1024U, false);
    Df dvr(vf.n), dxr(re), dgr(sz(kW)), dqr(sz(kQ * kW)), dxg(re), dgg(sz(kW)), dqg(dqr.n);
    const SublayerAttnResConfig pc{kR, kW, kQ, kQ, 1.0e-6F};
    for (const int sk : {0, 4, 16}) {
        for (Df* p : {&dqr, &dgr, &dqg, &dgg}) {
            p->buf.zero_async(kN);
        }
        const SublayerAttnResBwdViews pv{vf, qa, dyf, ab, rb, dvr, dqr, sk, kQ, false, mr};
        launch_v71_sublayer_attnres_pull_bwd(pc, pv, kN);
        launch_v71_rmsnorm_bwd(rc, {px, pg, pr, dvr + sz(sk) * re, dxr, dgr, kN}, kN);
        const AttnResPullPostNormBf16G4BwdViews
            gv{vb, qa, dyb, ab, rb, mg, kN, sk, kQ, kN, pg, pr_bf, dxg, dxb, dgg, px_bf, cbf};
        launch_v71_attnres_pull_postnorm_bwd_bf16_g4(pc, gv, kN);
        const int q0 = (sk > 0) ? sk : 1, ndq = kQ - q0;
        const GemmKey
            dk{ndq, kW, kR, GemmDtype::BF16_OUT_FP32, false, false, GemmEpilogue::Default, true};
        const Bf16* vbk = static_cast<const Bf16*>(vb) + sz(sk) * re;
        cublas.gemm(dk, cbf, vbk, dqg + sz(q0 * kW), kN, kN, kN);
        sync_s();
        const Vf dxr_h = dxr.f32();
        chk_rel(dxg.f32(), dxr_h, 0.999, 3.0e-2, "pull_dx_f32");
        chk_rel(dxb.f32(), dxr_h, 0.999, 3.0e-2, "pull_dx_bf16");
        chk_rel(dgg.f32(), dgr.f32(), 0.999, 3.0e-2, "pull_dgamma");
        chk_rel(dqg.f32(), dqr.f32(), 0.999, 3.0e-2, "pull_dq_gemm");
    }
}

TEST(V71G4Wave4Test, Bf16NativeQkAttnGeluChainMatchesFp32) {
    constexpr int kR = kBT8, kH = 8, kHd = 64, kW = 512, kS = 4 * kW, kF = 1408;
    Rng rng(0x714B02ULL);
    Df qgkv(rng, sz(kR * kS), -0.8F, 0.8F), dout(rng, sz(kR * kW), -0.5F, 0.5F),
        qg(rng, sz(kW), 0.5F, 1.5F), kg(rng, sz(kW), 0.5F, 1.5F);
    const Sz rn = dout.n, rh = sz(kR * kH), kw = sz(kW);
    Db qb(qgkv), dob(dout), qn(rn), kn(rn), ob(rn), rb(rn), dqb(qgkv.n);
    Df qnr(rn), knr(rn), qrr(rh), krr(rh), outr(rn), rawr(rn), lser(rh), dqnr(rn), dknr(rn),
        dqr(qgkv.n), dqgr(kw), dkgr(kw);
    const QkRmsNormConfig qkc{kR, kH, kHd, kS, 1.0e-6F};
    const AttnG1Config ac{kB8, kTokenCount, kH, kHd, false};
    launch_v71_qk_rmsnorm_fwd(qkc, {qgkv, qg, kg, qnr, knr, qrr, krr}, kN);
    launch_v71_attn_g1_fwd(ac, {qnr, knr, qgkv, outr, lser, rawr, kN}, kN);
    launch_v71_attn_g1_bwd(ac, {qnr, knr, qgkv, rawr, lser, dout, dqnr, dknr, dqr}, kN);
    launch_v71_qk_rmsnorm_bwd(qkc, {qgkv, qg, kg, qrr, krr, dqnr, dknr, dqr, dqgr, dkgr}, kN);
    Df qrg(rh), krg(rh), lg(rh), dqg(rn), dkg(rn), dqgg(kw), dkgg(kw);
    launch_v71_qk_rmsnorm_fwd_bf16_g4(qkc, {qb, qg, kg, qn, kn, qrg, krg}, kN);
    const AttnG1TcG4FwdViews af{kN, kN, kN, kN, ob, lg, kN, kN, qn, kn, qb, rb};
    launch_v71_attn_g1_fwd_tc_g4(ac, af, kN);
    const AttnG1TcG4BwdViews ab{kN, kN, kN, kN, lg, kN, dqg, dkg, kN, qn, kn, qb, rb, dob, dqb};
    launch_v71_attn_g1_bwd_tc_g4(ac, ab, kN);
    const QkRmsNormBf16G4BwdViews qbv{kN, qg, kg, qrg, krg, dqg, dkg, kN, kN, dqb, dqgg, dkgg, qb};
    launch_v71_qk_rmsnorm_bwd_bf16_g4(qkc, qbv, kN);
    Df fi(rng, sz(kR * kF), -1.5F, 1.5F), fb(rng, sz(kF), -0.3F, 0.3F), dff(rng, fi.n, -0.6F, 0.6F),
        far(fi.n), fpr(fi.n), dxr(fi.n), dbr(fb.n), dbg(fb.n);
    Db fpre(fi), fact(fi.n), dffb(dff), dxff(fi.n);
    launch_v71_gelu_erff_fwd({kR, kF, true}, {fi, fb, far, fpr}, kN);
    launch_v71_gelu_erff_bwd({kR, kF, false}, {fpr, kN, dxr, kN, dff, dbr}, kN);
    const GeluBf16G4Views gfv{kN, fb, kN, fact, kN, kN, kN, fpre, fpre, kN};
    const GeluBf16G4Views gbv{kN, kN, kN, dxff, kN, kN, dbg, fpre, kN, dffb};
    launch_v71_gelu_erff_fwd_bf16_g4({kR, kF, true}, gfv, kN);
    launch_v71_gelu_erff_bwd_bf16_g4({kR, kF, false}, gbv, kN);
    sync_s();

    chk_rel(qn.f32(), qnr.f32(), 0.999, 2.0e-2, "q_norm");
    chk_rel(kn.f32(), knr.f32(), 0.999, 2.0e-2, "k_norm");
    chk_rel(ob.f32(), outr.f32(), 0.999, 2.0e-2, "attn_out_gated");
    chk_rel(rb.f32(), rawr.f32(), 0.999, 2.0e-2, "attn_raw");
    chk_rel(lg.f32(), lser.f32(), 0.9999, 1.0e-2, "attn_lse");
    const Vf drh = dqr.f32(), dgh = dqb.f32();
    static constexpr const char* kSlice[4] = {"dQ", "dG", "dK", "dV"};
    for (int sl = 0; sl < 4; ++sl) {
        Vf gs(sz(kR * kW)), rs(sz(kR * kW));
        for (int i = 0; i < kR * kW; ++i) {
            const Sz idx = sz((i / kW) * kS + sl * kW + (i % kW));
            gs[sz(i)] = dgh[idx];
            rs[sz(i)] = drh[idx];
        }
        chk_rel(gs, rs, 0.998, 4.0e-2, kSlice[sl]);
    }
    chk_rel(dqgg.f32(), dqgr.f32(), 0.998, 3.0e-2, "dq_gamma");
    chk_rel(dkgg.f32(), dkgr.f32(), 0.998, 3.0e-2, "dk_gamma");
    chk_rel(fact.f32(), far.f32(), 0.999, 2.0e-2, "gelu_act");
    chk_rel(fpre.f32(), fpr.f32(), 0.999, 2.0e-2, "gelu_pre_inplace");
    chk_rel(dxff.f32(), dxr.f32(), 0.999, 2.0e-2, "gelu_dx");
    chk_rel(dbg.f32(), dbr.f32(), 0.999, 2.0e-2, "gelu_dbias");
}

TEST(V71G4Wave4Test, FullModelWave4B8DualStreamParity) {
    GpuBcEnv env;
    V71PolicyParams p_ref(kCfg, PrecisionMode::Fp32), p_g4(kCfg, kBf);
    init_params(p_ref, 0x714C01ULL, &p_g4);
    env.upload(0x714C02ULL);
    V71ForwardWorkspace fw_g(kCfg, kB8, kMc8, kBf);
    TrainPack pr(p_ref, 32U << 20), pg(p_g4, env.ws_b);
    const auto& gw = pg.w;
    ASSERT_EQ(pr.w.bf16_arena_bytes(), 0U);
    ASSERT_TRUE(gw.ar_coeff_bf16 && gw.dff_tmp_bf16 && gw.dx_tmp1_bf16 && gw.blocks[0].qgkv_bf16);
    ASSERT_TRUE(fw_g.qgkv_bf16 && fw_g.act_bf16_out);
    V71PolicyRunner runner(env.ws_b, false);
    Df r_log(sz(kMc8)), r_v4(sz(kB8 * 4)), r_vhl(sz(kB8 * kHlGaussBins)), r_enc(sz(kBT8 * 512));
    const V71ForwardInputs fi{env.tok, env.desc, env.off, env.lc, kN, kB8, kAc8, kMc8};
    runner.forward(p_g4, fw_g, fi, {r_log, r_v4, r_vhl, r_enc}, env.s);
    pg.tr.forward(p_g4, pg.w, fi, env.s);
    auto chk = [&](const float* g, const float* r, Sz n, bool exact, const char* tag) {
        const Cmp c = cmp_vec(d2h(g, n, env.s), d2h(r, n, env.s));
        EXPECT_TRUE(exact ? (c.mx == 0.0F) : (c.rn > 0.0 && c.cs > 0.997)) << tag << " c=" << c.cs;
    };
    chk(r_log, gw.logits, sz(kMc8), true, "runner_logits");
    chk(r_v4, gw.value_4c, sz(kB8 * 4), true, "runner_v4");
    chk(r_vhl, gw.value_hl, sz(kB8 * kHlGaussBins), true, "runner_vhl");
    chk(r_enc, gw.enc_final, sz(kBT8 * 512), true, "runner_enc");

    env.run_eager(p_ref, pr);
    env.run_eager(p_g4, pg);
    chk(gw.logits, pr.w.logits, sz(kAc8), false, "logits");
    chk(gw.value_4c, pr.w.value_4c, sz(kB8 * 4), false, "value_4c");
    chk(gw.value_hl, pr.w.value_hl, sz(kB8 * kHlGaussBins), false, "value_hl");
    chk(gw.enc_final, pr.w.enc_final, sz(kBT8 * 512), false, "enc_final");
    chk(pg.op.grad_base(), pr.op.grad_base(), p_g4.total_numel(), false, "all_grads");
    const int qid = p_g4.ids().attnres_q;
    const Sz qn = p_g4.specs()[sz(qid)].numel;
    chk(pg.op.grad_ptr(p_g4, qid), pr.op.grad_ptr(p_ref, qid), qn, false, "attnres_q");
}

TEST(V71G4Wave4Test, FullModelWave4B8GraphReplayParity) {
    GpuBcEnv env;
    V71PolicyParams params(kCfg, kBf);
    init_params(params, 0x714D01ULL);
    const Sz np = params.total_numel();
    TrainPack pe(params, env.ws_b), pg(params, env.ws_b);
    env.upload(0x714D02ULL);
    env.run_eager(params, pe);
    const Vf e_los = d2h(env.dls, 10U, env.s), e_grad = d2h(pe.op.grad_base(), np, env.s);
    const Vf nan_e(sz(kMc8 * 6 * kCfg.width), std::nanf(""));
    h2d(pg.w.edit_in, nan_e.data(), nan_e.size(), env.s);
    h2d(pg.w.desc_in, nan_e.data(), sz(kMc8 * 4 * kCfg.width), env.s);
    V71BcGraphRunnerG4 runner;
    Vf w_los, w_grad;
    for (int round = 0; round < 3; ++round) {
        env.upload(0x714D02ULL);
        runner.run_microbatch(env.args(params, pg), env.s);
        const Vf gl = d2h(env.dls, 10U, env.s), gg = d2h(pg.op.grad_base(), np, env.s);
        EXPECT_LT(cmp_vec(gl, e_los).mx, 3.0e-3F) << "r=" << round;
        const Cmp ce = cmp_vec(gg, e_grad);
        EXPECT_TRUE(ce.rn > 0.0 && ce.cs > 0.9995) << "r=" << round << " cos=" << ce.cs;
        if (round == 0) {
            w_los = gl;
            w_grad = gg;
        } else {
            EXPECT_LT(cmp_vec(gl, w_los).mx, 1.0e-5F) << "r=" << round;
            const Cmp cw = cmp_vec(gg, w_grad);
            EXPECT_TRUE(cw.cs > 0.999999 && cw.mx < 1.0e-5F) << "r=" << round << " max=" << cw.mx;
        }
    }
    EXPECT_TRUE(runner.graph_replays() == 2U && runner.eager_fallbacks() <= 1U);
}

}  // namespace
