#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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
using u32 = std::uint32_t;
using u64 = std::uint64_t;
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
    EXPECT_TRUE(c.rn > 0.0 && c.cs > mc && c.rl2 < ml2)
        << tag << " cos=" << c.cs << " rl2=" << c.rl2 << " mx=" << static_cast<double>(c.mx);
}

void init_params(V71PolicyParams& p, u64 seed, V71PolicyParams* dst = kN) {
    Rng rng(seed);
    p.init_seeded(seed, kN);
    auto set_u = [&](int id, float lo, float hi) {
        Vf v(p.specs()[sz(id)].numel);
        fill_u(rng, v.data(), v.size(), lo, hi);
        h2d(p.f32_ptr(id), v.data(), v.size());
    };
    set_u(p.ids().attnres_q, -0.2F, 0.2F);
    for (const auto& blk : p.ids().blocks) {
        set_u(blk.ff0_b, -0.25F, 0.25F);
    }
    p.sync_bf16_from_f32(false, 0ULL, 0U, kN);
    if (dst != kN) {
        Vf wh;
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

    void poison_unused_w6(cudaStream_t s, bool poison_bf_scorer = false) {
        const Sz bte = sz(kBT8 * kCfg.width), sce = sz(kMc8 * 6 * kCfg.width);
        const Vf nan_f(std::max(bte, sce), std::nanf(""));
        for (float* p : {w.enc_pre_final, w.dq_norm, w.dk_norm}) {
            h2d(p, nan_f.data(), bte, s);
        }
        for (auto& blk : w.blocks) {
            h2d(blk.x_attn_in, nan_f.data(), bte, s);
            h2d(blk.x_ff_in, nan_f.data(), bte, s);
        }
        h2d(w.edit_in, nan_f.data(), sz(kMc8 * 6 * kCfg.width), s);
        h2d(w.desc_in, nan_f.data(), sz(kMc8 * 4 * kCfg.width), s);
        h2d(w.edit_act, nan_f.data(), sz(kMc8 * kCfg.width), s);
        h2d(w.score_n0, nan_f.data(), sz(kMc8 * kCfg.width), s);
        if (poison_bf_scorer && w.edit_in_bf16 != kN && w.desc_in_bf16 != kN) {
            const std::vector<Bf16> nan_b(sce, __float2bfloat16_rn(std::nanf("")));
            h2d(w.edit_in_bf16, nan_b.data(), sz(kMc8 * 6 * kCfg.width), s);
            h2d(w.desc_in_bf16, nan_b.data(), sz(kMc8 * 4 * kCfg.width), s);
        }
    }
};

struct BcPtrs {
    float *tok, *st4, *aw, *b3d, *dl, *dv4, *db1, *db2a, *db2b, *db3hl, *db3c, *dls;
    i8* desc;
    u32* off;
    u8 *lc, *ch, *b1, *b2a, *b3c;
    u64* b2b;

    Sz bind(std::byte* base) noexcept {
        std::byte* p = base;
        auto al = [&]<typename T>(T*& dst, Sz n) noexcept {
            dst = reinterpret_cast<T*>(p);
            p += (n * sizeof(T) + 63U) & ~Sz{63U};
        };
        const Sz bs = sz(kB8), b4 = sz(kB8 * 4), b3 = sz(kB8 * 3), bh = sz(kB8 * kHlGaussBins);
        const Sz bw = sz(kBT8 * kCfg.token_width), mc = sz(kMc8), b1e = sz(kB8 * 34 * 4);
        const Sz b2e = sz(kB8 * 3 * 34);
        float** fp[] = {&tok, &st4, &aw, &b3d, &dl, &dv4, &db1, &db2a, &db2b, &db3hl, &db3c, &dls};
        const Sz fn[] = {bw, b4, bs, bs, mc, b4, b1e, b3, b2e, bh, b4, 10U};
        for (Sz i = 0U; i < 12U; ++i) {
            al(*fp[i], fn[i]);
        }
        al(desc, sz(kMc8 * kActionWidth));
        al(off, bs);
        al(lc, bs);
        al(ch, bs);
        al(b1, sz(kB8 * kTileFaces));
        al(b2a, sz(kB8 * 3));
        al(b3c, bs);
        al(b2b, sz(kB8 * 3));
        return static_cast<Sz>(p - base);
    }
};

struct GpuBcEnv : BcPtrs {
    std::string prev;
    bool had = false;
    cudaStream_t s = kN;
    GpuArena arena{256U * 1024U};
    Sz used = 0U, ws_b = 0U;

    GpuBcEnv() : BcPtrs{} {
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

    void upload(u64 seed) const {
        Rng rng(seed);
        std::vector<std::byte> hbuf(used);
        BcPtrs h{};
        (void)h.bind(hbuf.data());
        fill_u(rng, h.tok, sz(kBT8 * kTokenWidth), -0.35F, 0.35F);
        fill_u(rng, h.aw, sz(kB8), 0.6F, 1.8F);
        for (int b = 0; b < kB8; ++b) {
            h.off[b] = static_cast<u32>(b * 10);
            h.lc[b] = u8{10};
            h.ch[b] = static_cast<u8>((b * 3 + 1) % 10);
            h.b3d[b] = -0.35F + 0.16F * static_cast<float>(b);
            h.b3c[b] = static_cast<u8>((b % 3 == 0) ? 0 : ((b & 1) + 1));
            const float j0 = ((b & 1) != 0) ? 0.02F : -0.02F;
            const float st[4]{0.50F + j0, 0.28F - j0, 0.12F, 0.10F};
            std::copy_n(st, 4, h.st4 + b * 4);
            for (int j = 0; j < 3; ++j) {
                h.b2a[b * 3 + j] = static_cast<u8>(((b + j) % 3) != 0 ? 1 : 0);
                h.b2b[b * 3 + j] = (u64{1} << ((b + j * 5) % kTileFaces)) |
                    (u64{1} << ((b * 3 + j + 11) % kTileFaces));
            }
            for (int t = 0; t < kTileFaces; ++t) {
                h.b1[b * kTileFaces + t] = static_cast<u8>((t % 5 == 0) ? 0 : ((b + t) & 3));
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
        return {&p,   &pk.tr, &pk.w, &pk.op, tok, desc, off,  lc,   ch,  st4,
                aw,   b1,     b2a,   b2b,    b3d, b3c,  dl,   dv4,  db1, db2a,
                db2b, db3hl,  db3c,  dls,    kB8, kAc8, kMc8, true, true};
    }

    void run_eager(const V71PolicyParams& p, TrainPack& pk) const {
        auto& w = pk.w;
        const V71ForwardInputs fi{tok, desc, off, lc, kN, kB8, kAc8, kMc8};
        pk.tr.forward(p, w, fi, s);
        const float *lg = w.logits, *v4 = w.value_4c, *c3 = w.b3_cls_logits;
        const BcV71LossViews lv{lg, desc, off, lc, ch, aw, v4, st4, c3, b3c, dl, dv4, db3c, dls};
        launch_v71_bc_loss_bwd({kB8, kAc8, kMc8}, lv, s);
        const BeliefV71Config bcfg{kB8, kCfg.belief_rank, 0.10F, 0.05F, 0.10F, 0.15F, 0.10F};
        const float *l1 = w.b1_logits, *l2a = w.b2a_logits, *l2b = w.b2b_logits;
        const BeliefV71LossViews blv{l1, b1, l2a, b2a, l2b, b2b, kN, db1, db2a, db2b, dls + 6};
        launch_v71_belief_loss_bwd(bcfg, blv, s);
        cuda_check(cudaMemsetAsync(dls + 9, 0, sizeof(float), s), "zero hl");
        const HlGaussV71Config hc{kB8, kHlGaussBins, -1.0F, 1.0F, 0.075F, 0.15F};
        launch_v71_hl_gauss_loss_bwd(hc, {w.b3_hl_logits, b3d, kN, db3hl, dls + 9, kN}, s);
        const V71BackwardGrads bg{dl, dv4, kN, db1, db2a, db2b, db3hl, db3c, false, true};
        pk.tr.backward(p, w, pk.op, fi, bg, s);
    }
};

TEST(V71G4Wave6Test, AttnResDqBf16G4Parity) {
    Rng rng(0x716A01ULL);
    constexpr std::array<int, 2> kWidths{512, 128};
    constexpr std::array<int, 3> kRows{7, 512, 19968};
    constexpr std::array<int, 5> kNdqs{1, 4, 8, 16, 17};
    constexpr int kMaxQ = 17, kGuard = 16;
    for (int width : kWidths) {
        for (int rows : kRows) {
            Df cf_f(rng, sz(kMaxQ) * sz(rows), -0.3F, 0.3F);
            Df v_f(rng, sz(rows) * sz(width), -0.5F, 0.5F);
            Db cf_b(cf_f), v_b(v_f);
            sync_s();
            const Vf cf_q = cf_b.f32(), v_q = v_b.f32();
            std::vector<double> ref(sz(kMaxQ * width), 0.0);
            for (int q = 0; q < kMaxQ; ++q) {
                const float* cr = cf_q.data() + sz(q) * sz(rows);
                double* dst = ref.data() + sz(q) * sz(width);
                for (int r = 0; r < rows; ++r) {
                    const double cv = static_cast<double>(cr[r]);
                    const float* vr = v_q.data() + sz(r) * sz(width);
                    for (int c = 0; c < width; ++c) {
                        dst[c] += cv * static_cast<double>(vr[c]);
                    }
                }
            }
            Vf init_dq(sz(kMaxQ * width + kGuard));
            fill_u(rng, init_dq.data(), init_dq.size(), -2.0F, 2.0F);
            Df dq_d(init_dq.size());
            for (int ndq : kNdqs) {
                h2d(static_cast<float*>(dq_d), init_dq.data(), init_dq.size());
                const SublayerAttnResConfig dc{rows, width, ndq, kMaxQ, 1.0e-6F};
                launch_v71_attnres_dq_bf16_g4(dc, {cf_b, v_b, dq_d, ndq}, kN);
                sync_s();
                const Vf got = dq_d.f32();
                const Sz act = sz(ndq * width);
                Vf exp_v(act), got_v(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(act));
                for (Sz i = 0U; i < act; ++i) {
                    exp_v[i] = static_cast<float>(static_cast<double>(init_dq[i]) + ref[i]);
                }
                EXPECT_LT(cmp_vec(got_v, exp_v).mx, 1.0e-3F)
                    << "w=" << width << " r=" << rows << " ndq=" << ndq;
                for (Sz i = act; i < init_dq.size(); ++i) {
                    EXPECT_EQ(got[i], init_dq[i]) << "tail overwrite i=" << i;
                }
            }
        }
    }
}

TEST(V71G4Wave6Test, AttnResSelectiveL2AndZeroAtomicDgParity) {
    constexpr int kR = kBT8, kW = 512, kQ = 17;
    const Sz re = sz(kR * kW), aq_n = sz(kR * kQ);
    Rng rng(0x716B02ULL);
    Df vf(rng, sz(kQ) * re, -0.8F, 0.8F), qa(rng, sz(kQ * kW), -0.4F, 0.4F),
        gp(rng, sz(kQ * kW), 0.5F, 1.5F), dln(rng, vf.n, -0.6F, 0.6F), ab_r(sz(kQ) * aq_n),
        rb_r(ab_r.n), ab_g(ab_r.n), rb_g(ab_r.n), dyf(vf.n), mr(sz(kQ * kR)), mg(mr.n), xq_f(re),
        lnt(re), lr_r(sz(kR)), lr_g(sz(kR)), dvr(vf.n), dxr(re), dgr(sz(kW)), dqr(sz(kQ * kW)),
        dgg(sz(kW)), dqg(dqr.n);
    Db vb(vf), dln_b(dln), dyb(vf.n), xq_b(re), ln_b(re), cbf(sz(kQ * kR)), dxb(re);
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
    chk_rel(xq_b.f32(), xq_f.f32(), 0.999, 2.0e-2, "ar17_xin");
    chk_rel(ln_b.f32(), lnt.f32(), 0.999, 2.0e-2, "ar17_ln");
    chk_rel(lr_g.f32(), lr_r.f32(), 0.9999, 1.0e-2, "ar17_rstd");
    const float* pg = gp + sz((kQ - 1) * kW);
    Vf dg_seed(sz(kW));
    fill_u(rng, dg_seed.data(), dg_seed.size(), -0.5F, 0.5F);
    h2d(static_cast<float*>(dgr), dg_seed.data(), dg_seed.size());
    h2d(static_cast<float*>(dgg), dg_seed.data(), dg_seed.size());
    const SublayerAttnResConfig pc{kR, kW, kQ, kQ, 1.0e-6F};
    for (int sk = kQ - 1; sk >= 0; --sk) {
        const SublayerAttnResBwdViews pv{vf, qa, dyf, ab_r, rb_r, dvr, dqr, sk, kQ, false, mr};
        launch_v71_sublayer_attnres_pull_bwd(pc, pv, kN);
        const int q0 = (sk > 0) ? sk : 1, ndq = kQ - q0;
        float* dgo = (sk == 0) ? static_cast<float*>(dgg) : kN;
        const AttnResPullPostNormBf16G4BwdViews
            gv{vb, qa, dyb, ab_g, rb_g, mg, kN, sk, kQ, kN, pg, lr_g, kN, dxb, dgo, xq_b, cbf};
        launch_v71_attnres_pull_postnorm_bwd_bf16_g4(pc, gv, kN);
        if (ndq > 0) {
            const Bf16* vbk = static_cast<const Bf16*>(vb) + sz(sk) * re;
            const SublayerAttnResConfig dc{kR, kW, ndq, kQ, 1.0e-6F};
            launch_v71_attnres_dq_bf16_g4(dc, {cbf, vbk, dqg + sz(q0 * kW), ndq}, kN);
        }
    }
    launch_v71_rmsnorm_bwd(rc, {xq_f, pg, lr_r, dvr, dxr, dgr, kN}, kN);
    sync_s();
    chk_rel(dqg.f32(), dqr.f32(), 0.999, 3.0e-2, "ar17_dq");
    chk_rel(dxb.f32(), dxr.f32(), 0.999, 3.0e-2, "ar17_dx");
    chk_rel(dgg.f32(), dgr.f32(), 0.999, 3.0e-2, "ar17_dgamma");
}

TEST(V71G4Wave6Test, QkRmsNormBwdW512Bf16AndFlashAttnBwdParity) {
    constexpr int kR = kBT8, kW = 512, kH = 8, kHD = 64;
    const Sz rw = sz(kR * kW), r4w = sz(kR * 4 * kW);
    Rng rng(0x716C03ULL);
    Df qgkv(rng, r4w, -0.8F, 0.8F), qg(rng, sz(kW), 0.6F, 1.4F), kg(rng, sz(kW), 0.6F, 1.4F),
        dout(rng, rw, -0.7F, 0.7F), qn_r(rw), kn_r(rw), qr_r(sz(kR * kH)), kr_r(sz(kR * kH)),
        out_r(rw), lse_r(sz(kB8 * kH * kTokenCount)), raw_r(rw), dqn_r(rw), dkn_r(rw), dqgkv_r(r4w),
        dqg_r(sz(kW)), dkg_r(sz(kW)), qr_g(sz(kR * kH)), kr_g(sz(kR * kH)),
        lse_g(sz(kB8 * kH * kTokenCount)), dqg_g(sz(kW)), dkg_g(sz(kW));
    Db qgkv_b(qgkv), dout_b(dout), qn_b(rw), kn_b(rw), out_b(rw), raw_b(rw), dqn_b(rw), dkn_b(rw),
        dqgkv_b(r4w);
    Vf g0(sz(kW)), g1(sz(kW));
    fill_u(rng, g0.data(), g0.size(), -0.3F, 0.3F);
    fill_u(rng, g1.data(), g1.size(), -0.3F, 0.3F);
    h2d(static_cast<float*>(dqg_r), g0.data(), g0.size());
    h2d(static_cast<float*>(dqg_g), g0.data(), g0.size());
    h2d(static_cast<float*>(dkg_r), g1.data(), g1.size());
    h2d(static_cast<float*>(dkg_g), g1.data(), g1.size());
    const QkRmsNormConfig qkc{kR, kH, kHD, 4 * kW, 1.0e-6F};
    const AttnG1Config ac{kB8, kTokenCount, kH, kHD, false};
    launch_v71_qk_rmsnorm_fwd(qkc, {qgkv, qg, kg, qn_r, kn_r, qr_r, kr_r}, kN);
    launch_v71_attn_g1_fwd(ac, {qn_r, kn_r, qgkv, out_r, lse_r, raw_r, kN}, kN);
    launch_v71_attn_g1_bwd(ac, {qn_r, kn_r, qgkv, raw_r, lse_r, dout, dqn_r, dkn_r, dqgkv_r}, kN);
    const QkRmsNormBwdViews qkr{qgkv, qg, kg, qr_r, kr_r, dqn_r, dkn_r, dqgkv_r, dqg_r, dkg_r};
    launch_v71_qk_rmsnorm_bwd(qkc, qkr, kN);

    launch_v71_qk_rmsnorm_fwd_bf16_g4(qkc, {qgkv_b, qg, kg, qn_b, kn_b, qr_g, kr_g}, kN);
    const AttnG1TcG4FwdViews afv{kN, kN, kN, kN, out_b, lse_g, kN, kN, qn_b, kn_b, qgkv_b, raw_b};
    launch_v71_attn_g1_fwd_tc_g4(ac, afv, kN);
    AttnG1TcG4BwdViews abv{kN, kN, kN, kN, lse_g, kN, kN, kN, kN, qn_b, kn_b, qgkv_b, raw_b};
    abv.d_out_gated_bf16 = dout_b;
    abv.dqgkv_gv_bf16_out = dqgkv_b;
    abv.dq_norm_bf16 = dqn_b;
    abv.dk_norm_bf16 = dkn_b;
    launch_v71_attn_g1_bwd_tc_g4(ac, abv, kN);
    const QkRmsNormBf16G4BwdViews
        qkb{kN, qg, kg, qr_g, kr_g, kN, kN, kN, kN, dqgkv_b, dqg_g, dkg_g, qgkv_b, dqn_b, dkn_b};
    launch_v71_qk_rmsnorm_bwd_bf16_g4(qkc, qkb, kN);
    sync_s();

    chk_rel(dqn_b.f32(), dqn_r.f32(), 0.999, 3.0e-2, "fa_dq_norm_bf16");
    chk_rel(dkn_b.f32(), dkn_r.f32(), 0.999, 3.0e-2, "fa_dk_norm_bf16");
    chk_rel(dqgkv_b.f32(), dqgkv_r.f32(), 0.999, 3.0e-2, "qk_dqgkv_bf16");
    chk_rel(dqg_g.f32(), dqg_r.f32(), 0.999, 3.0e-2, "qk_dq_gamma");
    chk_rel(dkg_g.f32(), dkg_r.f32(), 0.999, 3.0e-2, "qk_dk_gamma");
}

TEST(V71G4Wave6Test, GeluUint4NoPreRewriteAndScorerBf16GatherParity) {
    constexpr int kR = kBT8, kF = 1408, kW = 512;
    const Sz rf = sz(kR * kF);
    Rng rng(0x716D04ULL);
    Df xf(rng, rf, -2.5F, 2.5F), bias(rng, sz(kF), -0.4F, 0.4F), dyf(rng, rf, -0.8F, 0.8F), yr(rf),
        prer(rf), dxr(rf), dbr(sz(kF)), dbg(sz(kF));
    Db xb(xf), dyb(dyf), yb(rf), dxb(rf);
    sync_s();
    const Vf xb_orig = xb.f32();
    launch_v71_gelu_erff_fwd({kR, kF, true}, {xf, bias, yr, prer, kN, kN}, kN);
    launch_v71_gelu_erff_bwd({kR, kF, false}, {prer, kN, dxr, kN, dyf, dbr}, kN);
    const GeluBf16G4Views gfv{kN, bias, kN, yb, kN, kN, kN, xb, kN, kN};
    const GeluBf16G4Views gbv{kN, bias, kN, dxb, kN, kN, dbg, xb, kN, dyb};
    launch_v71_gelu_erff_fwd_bf16_g4({kR, kF, true}, gfv, kN);
    launch_v71_gelu_erff_bwd_bf16_g4({kR, kF, true}, gbv, kN);
    sync_s();
    EXPECT_EQ(cmp_vec(xb.f32(), xb_orig).mx, 0.0F) << "ff_pre_bf16 must not be rewritten";
    chk_rel(yb.f32(), yr.f32(), 0.999, 2.5e-2, "gelu_w6_fwd");
    chk_rel(dxb.f32(), dxr.f32(), 0.999, 2.5e-2, "gelu_w6_bwd_dx");
    chk_rel(dbg.f32(), dbr.f32(), 0.999, 2.5e-2, "gelu_w6_bwd_dbias");

    GpuBcEnv env;
    env.upload(0x716D05ULL);
    Df enc(rng, sz(kBT8 * kW), -0.8F, 0.8F), ke(rng, sz(kActionKindCount * kW), -0.5F, 0.5F),
        nt(rng, sz(kW), -0.5F, 0.5F), ein_r(sz(kMc8 * 6 * kW)), din_r(sz(kMc8 * 4 * kW));
    Db ein_b(ein_r.n), din_b(din_r.n);
    const std::vector<Bf16> nan_b(ein_r.n, __float2bfloat16_rn(std::nanf("")));
    h2d(static_cast<Bf16*>(ein_b), nan_b.data(), ein_b.n, env.s);
    h2d(static_cast<Bf16*>(din_b), nan_b.data(), din_b.n, env.s);
    const ScorerEditV71Config scfg{kB8, kAc8, kMc8, kW, kTokenWidth, 18.0F, 1.0e-6F};
    const ScorerEditV71FwdViews
        sv_f{env.tok, enc, env.desc, env.off, env.lc, ke, nt, ein_r, din_r, kN, kN};
    const ScorerEditV71FwdViews
        sv_b{env.tok, enc, env.desc, env.off, env.lc, ke, nt, kN, kN, ein_b, din_b};
    launch_v71_scorer_edit_gather_fwd(scfg, sv_f, env.s);
    launch_v71_scorer_edit_gather_fwd(scfg, sv_b, env.s);
    sync_s(env.s);
    Db ein_rc(ein_r), din_rc(din_r);
    sync_s();
    const Vf eb_h = ein_b.f32(), db_h = din_b.f32();
    EXPECT_EQ(cmp_vec(eb_h, ein_rc.f32()).mx, 0.0F) << "scorer edit_in_bf16 bit-exact";
    EXPECT_EQ(cmp_vec(db_h, din_rc.f32()).mx, 0.0F) << "scorer desc_in_bf16 bit-exact";
    for (Sz i = sz(kAc8 * 6 * kW); i < eb_h.size(); ++i) {
        EXPECT_EQ(eb_h[i], 0.0F) << "edit_in_bf16 pad i=" << i;
    }
    for (Sz i = sz(kAc8 * 4 * kW); i < db_h.size(); ++i) {
        EXPECT_EQ(db_h[i], 0.0F) << "desc_in_bf16 pad i=" << i;
    }
}

TEST(V71G4Wave6Test, EndToEndTrainerWave6ParityAndGraphReplay) {
    GpuBcEnv env;
    V71PolicyParams p_ref(kCfg, PrecisionMode::Fp32), p_g4(kCfg, kBf);
    init_params(p_ref, 0x716E01ULL, &p_g4);
    env.upload(0x716E02ULL);
    TrainPack pr(p_ref, 32U << 20), pg(p_g4, env.ws_b), pgr(p_g4, env.ws_b);
    const auto& gw = pg.w;
    ASSERT_TRUE(
        pr.w.bf16_arena_bytes() == 0U && gw.dq_norm_bf16 != kN && gw.dk_norm_bf16 != kN &&
        gw.edit_in_bf16 != kN && gw.desc_in_bf16 != kN && gw.edit_act_bf16 != kN &&
        gw.score_n0_bf16 != kN
    );
    pg.poison_unused_w6(env.s, false);

    V71ForwardWorkspace fw_g(kCfg, kB8, kMc8, kBf);
    V71PolicyRunner fwd_runner(env.ws_b, false);
    Df r_log(sz(kMc8)), r_v4(sz(kB8 * 4)), r_vhl(sz(kB8 * kHlGaussBins)), r_enc(sz(kBT8 * 512));
    const V71ForwardInputs fi{env.tok, env.desc, env.off, env.lc, kN, kB8, kAc8, kMc8};
    fwd_runner.forward(p_g4, fw_g, fi, {r_log, r_v4, r_vhl, r_enc}, env.s);
    pg.tr.forward(p_g4, pg.w, fi, env.s);
    auto chk = [&](const float* g, const float* r, Sz n, double mc, const char* tag) {
        const Cmp c = cmp_vec(d2h(g, n, env.s), d2h(r, n, env.s));
        EXPECT_TRUE(mc < 0.0 ? (c.mx == 0.0F) : (c.rn > 0.0 && c.cs > mc))
            << tag << " cos=" << c.cs << " mx=" << static_cast<double>(c.mx);
    };
    chk(r_log, gw.logits, sz(kMc8), -1.0, "runner_logits");
    chk(r_v4, gw.value_4c, sz(kB8 * 4), -1.0, "runner_v4");
    chk(r_vhl, gw.value_hl, sz(kB8 * kHlGaussBins), -1.0, "runner_vhl");
    chk(r_enc, gw.enc_final, sz(kBT8 * 512), -1.0, "runner_enc");

    env.run_eager(p_ref, pr);
    env.run_eager(p_g4, pg);
    const Vf e_los = d2h(env.dls, 10U, env.s);
    const Sz np = p_g4.total_numel();
    const Vf e_grad = d2h(pg.op.grad_base(), np, env.s);
    chk(gw.logits, pr.w.logits, sz(kAc8), 0.997, "logits");
    chk(gw.value_4c, pr.w.value_4c, sz(kB8 * 4), 0.997, "value_4c");
    chk(gw.value_hl, pr.w.value_hl, sz(kB8 * kHlGaussBins), 0.997, "value_hl");
    chk(gw.enc_final, pr.w.enc_final, sz(kBT8 * 512), 0.997, "enc_final");
    chk(gw.b1_logits, pr.w.b1_logits, sz(kB8 * 34 * 4), 0.997, "b1_logits");
    chk(gw.b2a_logits, pr.w.b2a_logits, sz(kB8 * 3), 0.997, "b2a_logits");
    chk(gw.b2b_logits, pr.w.b2b_logits, sz(kB8 * 3 * 34), 0.997, "b2b_logits");
    chk(gw.b3_hl_logits, pr.w.b3_hl_logits, sz(kB8 * kHlGaussBins), 0.997, "b3_hl");
    chk(gw.b3_cls_logits, pr.w.b3_cls_logits, sz(kB8 * 4), 0.997, "b3_cls");
    chk(pg.op.grad_base(), pr.op.grad_base(), np, 0.997, "all_grads");

    const auto& ids = p_g4.ids();
    for (int id = 0; id < static_cast<int>(p_g4.specs().size()); ++id) {
        if (id == ids.critic_hl_w || id == ids.critic_hl_b) {
            continue;
        }
        const auto& sp = p_g4.specs()[sz(id)];
        const double tol = (sp.shape.size() >= 2U) ? 0.996 : 0.990;
        chk(pg.op.grad_ptr(p_g4, id), pr.op.grad_ptr(p_ref, id), sp.numel, tol, sp.name.c_str());
    }

    pgr.poison_unused_w6(env.s, true);
    V71BcGraphRunnerG4 graph_runner;
    Vf w_los, w_grad;
    for (int r = 0; r < 3; ++r) {
        env.upload(0x716E02ULL);
        graph_runner.run_microbatch(env.args(p_g4, pgr), env.s);
        const Vf gl = d2h(env.dls, 10U, env.s), gg = d2h(pgr.op.grad_base(), np, env.s);
        const Cmp ce = cmp_vec(gg, e_grad);
        EXPECT_TRUE(cmp_vec(gl, e_los).mx < 3.0e-3F && ce.rn > 0.0 && ce.cs > 0.9995) << "r=" << r;
        if (r == 0) {
            w_los = gl;
            w_grad = gg;
            continue;
        }
        const Cmp cw = cmp_vec(gg, w_grad);
        EXPECT_TRUE(cmp_vec(gl, w_los).mx < 1.0e-5F && cw.cs > 0.999999 && cw.mx < 1.0e-5F)
            << "r=" << r << " max=" << static_cast<double>(cw.mx);
    }
    EXPECT_TRUE(graph_runner.graph_replays() == 2U && graph_runner.eager_fallbacks() <= 1U);
}

}  // namespace
