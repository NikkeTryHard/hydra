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
    std::generate_n(dst, n, [&] {
        return dist(rng);
    });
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
        if constexpr (!std::is_same_v<T, Bf16>) {
            return d2h<float>(buf.at<float>(0U), n);
        }
        const auto h = d2h<Bf16>(buf.at<Bf16>(0U), n);
        Vf out(n);
        std::transform(h.begin(), h.end(), out.begin(), [](Bf16 x) {
            return __bfloat162float(x);
        });
        return out;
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
        const double va = static_cast<double>(a[i]), vb = static_cast<double>(b[i]), d = va - vb;
        EXPECT_TRUE(std::isfinite(va) && std::isfinite(vb)) << "i=" << i;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        d2 += d * d;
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
    p.sync_bf16_from_f32(false, 0ULL, 0U, kN);
    if (dst != kN) {
        p.copy_f32_to_host(wh, kN);
        dst->copy_f32_from_host(wh, kN);
    }
    sync_s();
}

struct TrainPack {
    V71TrainWorkspace w;
    V71OptimState op;
    V71PolicyTrainer tr;

    TrainPack(const V71PolicyParams& p, Sz ws)
        : w(p.config(), kB8, kMc8, p.precision()), op(p), tr(ws, false) {}

    void poison_x(cudaStream_t s, bool scorer = false) {
        const Vf nan_bt(sz(std::max(kBT8, kMc8 * 6) * kCfg.width), std::nanf(""));
        const Sz bte = sz(kBT8 * kCfg.width);
        h2d(w.enc_pre_final, nan_bt.data(), bte, s);
        for (auto& blk : w.blocks) {
            h2d(blk.x_attn_in, nan_bt.data(), bte, s);
            h2d(blk.x_ff_in, nan_bt.data(), bte, s);
        }
        if (scorer) {
            h2d(w.edit_in, nan_bt.data(), sz(kMc8 * 6 * kCfg.width), s);
            h2d(w.desc_in, nan_bt.data(), sz(kMc8 * 4 * kCfg.width), s);
        }
    }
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
        const char* cur = std::getenv("HYDRA3_FORCE_G4_PROFILE");
        had = (cur != kN);
        prev = had ? cur : "";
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
                const int pt = (b * kTokenCount + t) * kTokenWidth, v = (b + t) % 5;
                h.tok[pt] = static_cast<float>(v);
                h.tok[pt + 1] = (v > 0 && ((b + t) & 1) != 0) ? 1.0F : 0.0F;
            }
        }
        std::fill_n(h.desc, sz(kMc8 * kActionWidth), i8{127});
        auto ci = [](int v) noexcept {
            return static_cast<i8>(v);
        };
        for (int r = 0; r < kAc8; ++r) {
            i8* row = h.desc + sz(r * kActionWidth);
            std::fill_n(row, kActionWidth, i8{-1});
            row[0] = ci(r % kNumActionsV71);
            row[1] = ci(r % kActionKindCount);
            row[2] = ci((r % 5 == 4) ? -1 : (r % 4));
            row[3] = ci((r % 7 == 0) ? -1 : ((r * 7) % kTileFaces));
            row[4] = row[11] = ci(r & 1);
            row[5] = ci((r >> 1) & 1);
            row[6] = ci(r % 3 == 0);
            row[7] = ci((r * 5 + 1) % kTileFaces);
            row[8] = ci((r * 3 + 2) % kTileFaces);
            row[15] = ci((r >> 2) & 1);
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
        const BcV71LossViews
            lv{pk.w.logits, desc, off, lc, ch, aw, pk.w.value_4c, st4, kN, kN, dl, dv4, kN, dls};
        launch_v71_bc_loss_bwd({kB8, kAc8, kMc8}, lv, s);
        cuda_check(cudaMemsetAsync(dls + 6, 0, 4U * sizeof(float), s), "zero b");
        pk.tr.backward(p, pk.w, pk.op, fi, {dl, dv4, kN, kN, kN, kN, kN, kN, false, true}, s);
    }
};

TEST(V71G4Wave5Test, Bf16RmsNormBwdMatchesFp32) {
    constexpr int kR = kBT8, kW = 512;
    const Sz re = sz(kR * kW);
    Rng rng(0x715A01ULL);
    Df x(rng, re, -1.0F, 1.0F), g(rng, sz(kW), 0.5F, 1.5F), dy(rng, re, -0.8F, 0.8F), y_ref(re),
        rs(sz(kR)), dx_ref(re), dg_ref(sz(kW)), dxx_ref(sz(kR)), dg_b(sz(kW)), dxx_b(sz(kR));
    Db xb(x), dyb(dy), dx_b(re);
    const RmsNormConfig rc{kR, kW, 1.0e-6F, false};
    launch_v71_rmsnorm_fwd(rc, {x, g, y_ref, rs}, kN);
    launch_v71_rmsnorm_bwd(rc, {x, g, rs, dy, dx_ref, dg_ref, dxx_ref}, kN);
    const Vf dxr = dx_ref.f32(), dgr = dg_ref.f32(), dxxr = dxx_ref.f32();
    auto chk3 = [&](const char* t) {
        chk_rel(dx_b.f32(), dxr, 0.999, 2.5e-2, t);
        chk_rel(dg_b.f32(), dgr, 0.999, 2.5e-2, t);
        // Exact RMSNorm backward satisfies <dx, x> ~= 0 (eps-level), so check abs diff.
        EXPECT_LT(cmp_vec(dxx_b.f32(), dxxr).mx, 5.0e-2F) << t;
    };
    launch_v71_rmsnorm_bwd_bf16_g4(rc, {kN, g, rs, kN, y_ref, dx_b, dg_b, dxx_b, xb, dyb}, kN);
    sync_s();
    chk_rel(y_ref.f32(), dxr, 0.999, 2.5e-2, "rms_bf16_dx_f32");
    chk3("rms_bf16");
    dg_b.buf.zero_async(kN);
    launch_v71_rmsnorm_bwd_bf16_g4(rc, {kN, g, rs, dy, kN, dx_b, dg_b, dxx_b, xb, kN}, kN);
    sync_s();
    chk3("rms_mixed");
}

TEST(V71G4Wave5Test, AttnResBf16XInAndAsyncDqGemmMatchesFp32) {
    constexpr int kR = kBT8, kW = 512, kQ = 17;
    const Sz re = sz(kR * kW), aq_n = sz(kR * kQ);
    Rng rng(0x715B02ULL);
    Df vf(rng, sz(kQ) * re, -0.8F, 0.8F), qa(rng, sz(kQ * kW), -0.4F, 0.4F),
        gp(rng, sz(kQ * kW), 0.5F, 1.5F), dln(rng, vf.n, -0.6F, 0.6F), ab_r(sz(kQ) * aq_n),
        rb_r(ab_r.n), ab_g(ab_r.n), rb_g(ab_r.n), dyf(vf.n), mr(sz(kQ * kR)), mg(mr.n), xq_f(re),
        lnt(re), lr_r(sz(kR)), lr_g(sz(kR)), dvr(vf.n), dxr(re), dgr(sz(kW)), dqr(sz(kQ * kW)),
        dgg(sz(kW)), dqg(dqr.n);
    Db vb(vf), dln_b(dln), dyb(vf.n), xq_b(re), ln_b(re), cbf0(sz(kQ * kR)), cbf1(sz(kQ * kR)),
        dxb(re);
    const RmsNormConfig rc{kR, kW, 1.0e-6F, false};
    for (int q = 0; q < kQ; ++q) {
        const SublayerAttnResConfig fc{kR, kW, q + 1, kQ, 1.0e-6F};
        const Sz qo = sz(q) * re, qk = sz(q * kR), ao = sz(q) * aq_n;
        const float *qp = qa + sz(q * kW), *gqp = gp + sz(q * kW);
        launch_v71_sublayer_attnres_fwd(fc, {vf, qp, xq_f, ab_r + ao, rb_r + ao}, kN);
        launch_v71_rmsnorm_fwd(rc, {xq_f, gqp, lnt, lr_r}, kN);
        launch_v71_rmsnorm_bwd(rc, {xq_f, gqp, lr_r, dln + qo, dyf + qo, kN, mr + qk}, kN);
        const AttnResRmsNormBf16G4FwdViews
            fv{vb, qp, gqp, kN, kN, ln_b, lr_g, ab_g + ao, rb_g + ao, xq_b};
        launch_v71_attnres_rmsnorm_fwd_bf16_g4(fc, fv, kN);
        const RmsNormBf16G4BwdViews
            rv{kN, gqp, lr_g, kN, kN, dyb + qo, kN, mg + qk, xq_b, dln_b + qo};
        launch_v71_rmsnorm_bwd_bf16_g4(rc, rv, kN);
    }
    sync_s();
    chk_rel(xq_b.f32(), xq_f.f32(), 0.999, 2.0e-2, "attnres_x_in_bf16");
    const float* pg = gp + sz((kQ - 1) * kW);
    const SublayerAttnResConfig pc{kR, kW, kQ, kQ, 1.0e-6F};
    for (int sk = kQ - 1; sk >= 0; --sk) {
        const SublayerAttnResBwdViews pv{vf, qa, dyf, ab_r, rb_r, dvr, dqr, sk, kQ, false, mr};
        launch_v71_sublayer_attnres_pull_bwd(pc, pv, kN);
    }
    launch_v71_rmsnorm_bwd(rc, {xq_f, pg, lr_r, dvr, dxr, dgr, kN}, kN);
    sync_s();

    cudaStream_t s0 = kN, s1 = kN;
    cudaEvent_t ev[4]{kN, kN, kN, kN};
    cuda_check(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "s0");
    cuda_check(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "s1");
    for (auto& e : ev) {
        cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "ev");
    }
    CublasLtContext aux_cb(32U << 20, false);
    Bf16* cbuf[2]{cbf0, cbf1};
    for (int sk = kQ - 1; sk >= 0; --sk) {
        const int cs = (kQ - 1 - sk) & 1, q0 = (sk > 0) ? sk : 1, ndq = kQ - q0;
        if (sk < kQ - 2) {
            cuda_check(cudaStreamWaitEvent(s0, ev[2 + cs], 0U), "wait f");
        }
        float* dgo = (sk == 0) ? static_cast<float*>(dgg) : kN;
        Bf16* cb = cbuf[cs];
        const AttnResPullPostNormBf16G4BwdViews
            gv{vb, qa, dyb, ab_g, rb_g, mg, kN, sk, kQ, kN, pg, lr_g, kN, dxb, dgo, xq_b, cb};
        launch_v71_attnres_pull_postnorm_bwd_bf16_g4(pc, gv, s0);
        const GemmKey
            dk{ndq, kW, kR, GemmDtype::BF16_OUT_FP32, false, false, GemmEpilogue::Default, true};
        const Bf16* vbk = static_cast<const Bf16*>(vb) + sz(sk) * re;
        cuda_check(cudaEventRecord(ev[cs], s0), "rec r");
        cuda_check(cudaStreamWaitEvent(s1, ev[cs], 0U), "wait r");
        aux_cb.gemm(dk, cb, vbk, dqg + sz(q0 * kW), kN, kN, s1);
        cuda_check(cudaEventRecord(ev[2 + cs], s1), "rec f");
    }
    cuda_check(cudaStreamWaitEvent(s0, ev[2], 0U), "join 0");
    cuda_check(cudaStreamWaitEvent(s0, ev[3], 0U), "join 1");
    sync_s(s0);
    for (int i = 0; i < 4; ++i) {
        (void)cudaEventDestroy(ev[i]);
        (void)(i == 0 ? cudaStreamDestroy(s0) : (i == 1 ? cudaStreamDestroy(s1) : cudaSuccess));
    }
    chk_rel(dqg.f32(), dqr.f32(), 0.999, 3.0e-2, "async_dq_gemm_all17");
    chk_rel(dxb.f32(), dxr.f32(), 0.999, 3.0e-2, "async_pull_dx_bf16");
    chk_rel(dgg.f32(), dgr.f32(), 0.999, 3.0e-2, "async_pull_dgamma");
}

TEST(V71G4Wave5Test, FullModelWave5B8DualStreamParity) {
    GpuBcEnv env;
    V71PolicyParams p_ref(kCfg, PrecisionMode::Fp32), p_g4(kCfg, kBf);
    init_params(p_ref, 0x715C01ULL, &p_g4);
    env.upload(0x715C02ULL);
    V71ForwardWorkspace fw_g(kCfg, kB8, kMc8, kBf);
    TrainPack pr(p_ref, 32U << 20), pg(p_g4, env.ws_b);
    const auto& gw = pg.w;
    const bool has_w5 = gw.ar_coeff_bf16 && gw.ar_coeff_bf16_alt && gw.enc_pre_final_bf16 &&
        gw.dx_tmp0_bf16 && gw.blocks[0].x_attn_in_bf16 && gw.blocks[0].x_ff_in_bf16;
    ASSERT_TRUE(pr.w.bf16_arena_bytes() == 0U && has_w5);
    pg.poison_x(env.s);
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

TEST(V71G4Wave5Test, FullModelWave5B8GraphReplayParity) {
    GpuBcEnv env;
    V71PolicyParams params(kCfg, kBf);
    init_params(params, 0x715D01ULL);
    const Sz np = params.total_numel();
    TrainPack pe(params, env.ws_b), pg(params, env.ws_b);
    pe.poison_x(env.s);
    pg.poison_x(env.s, true);
    env.upload(0x715D02ULL);
    env.run_eager(params, pe);
    const Vf e_los = d2h(env.dls, 10U, env.s), e_grad = d2h(pe.op.grad_base(), np, env.s);
    V71BcGraphRunnerG4 runner;
    Vf w_los, w_grad;
    for (int r = 0; r < 3; ++r) {
        env.upload(0x715D02ULL);
        runner.run_microbatch(env.args(params, pg), env.s);
        const Vf gl = d2h(env.dls, 10U, env.s), gg = d2h(pg.op.grad_base(), np, env.s);
        const Cmp ce = cmp_vec(gg, e_grad);
        EXPECT_TRUE(cmp_vec(gl, e_los).mx < 3.0e-3F && ce.rn > 0.0 && ce.cs > 0.9995) << "r=" << r;
        if (r == 0) {
            w_los = gl;
            w_grad = gg;
            continue;
        }
        const Cmp cw = cmp_vec(gg, w_grad);
        EXPECT_TRUE(cmp_vec(gl, w_los).mx < 1.0e-5F && cw.cs > 0.999999 && cw.mx < 1.0e-5F)
            << "r=" << r << " max=" << cw.mx;
    }
    EXPECT_TRUE(runner.graph_replays() == 2U && runner.eager_fallbacks() <= 1U);

    // P1-2 regression: decaying label_smoothing must hit cached graph with ZERO thrashing
    // while updating d_logits / parameter gradients via device scalar d_label_smoothing!
    const std::uint64_t fb0 = runner.eager_fallbacks();
    Vf g_ls_hi, g_ls_lo;
    for (const float ls : {0.15F, 0.10F, 0.05F, 0.005F}) {
        env.upload(0x715D02ULL);
        auto ga = env.args(params, pg);
        ga.label_smoothing = ls;
        runner.run_microbatch(ga, env.s);
        if (ls > 0.12F) {
            g_ls_hi = d2h(pg.op.grad_base(), np, env.s);
        } else if (ls < 0.01F) {
            g_ls_lo = d2h(pg.op.grad_base(), np, env.s);
        }
    }
    EXPECT_EQ(runner.graph_replays(), 6U);
    EXPECT_EQ(runner.eager_fallbacks(), fb0);
    EXPECT_GT(cmp_vec(g_ls_hi, g_ls_lo).mx, 1.0e-5F);

    // P1-3 regression: reset_scorer_zeroed() clears poisoned NaN tail rows without evicting graphs.
    const std::uint16_t kNanBf16 = 0x7FC0U;
    std::vector<std::uint16_t> nan_tail(sz(kMc8 - kAc8) * 6U * 512U, kNanBf16);
    if (pg.w.edit_in_bf16 != nullptr) {
        cuda_check(
            cudaMemcpyAsync(
                pg.w.edit_in_bf16 + sz(kAc8) * 6U * 512U,
                nan_tail.data(),
                nan_tail.size() * sizeof(std::uint16_t),
                cudaMemcpyHostToDevice,
                env.s
            ),
            "poison nan tail"
        );
    }
    runner.reset_scorer_zeroed();
    env.upload(0x715D02ULL);
    runner.run_microbatch(env.args(params, pg), env.s);
    EXPECT_EQ(runner.graph_replays(), 7U);
    EXPECT_EQ(runner.eager_fallbacks(), fb0);
    const Vf after_rec = d2h(pg.op.grad_base(), np, env.s);
    EXPECT_TRUE(cmp_vec(after_rec, w_grad).mx < 1.0e-5F);

    // P1-1 / P0-6 regression: probe_v71_weight_canaries sees encoder.attn_res.query & belief L2.
    V71BcEvalResult wres{};
    probe_v71_weight_canaries(params, env.s, wres);
    EXPECT_GT(wres.attnres_q_max_abs, 0.05);
    EXPECT_GT(wres.w2d_belief_l2, 0.0);
    EXPECT_GT(wres.w2d_enc_l2, 0.0);
    EXPECT_GT(wres.w2d_max_rms, 0.0);
}

}  // namespace
