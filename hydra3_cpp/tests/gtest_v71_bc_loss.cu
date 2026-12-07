#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/config.hpp"

namespace {

using hydra3::cuda_check;
using hydra3::GpuArena;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
using i8 = std::int8_t;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Vf = std::vector<float>;
using Vd = std::vector<double>;

template <typename T>
std::size_t sz(T n) noexcept {
    return static_cast<std::size_t>(n);
}

double D(float x) noexcept {
    return static_cast<double>(x);
}

float F(double x) noexcept {
    return static_cast<float>(x);
}

void sync_gpu() {
    cuda_check(cudaDeviceSynchronize(), "v71_bc_loss sync");
}

template <typename T>
struct Dev {
    GpuArena b;
    std::size_t n = 0U;

    explicit Dev(std::size_t c) : b(c * sizeof(T)), n(c) {
        b.zero_async(nullptr);
    }

    explicit Dev(const std::vector<T>& h) : b(h.size() * sizeof(T)), n(h.size()) {
        fill_host(h);
    }

    std::vector<T> host() const {
        std::vector<T> o(n);
        cuda_check(cudaMemcpy(o.data(), b.at<T>(0U), n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
        return o;
    }

    void fill_host(const std::vector<T>& h) const {
        cuda_check(
            cudaMemcpy(b.at<T>(0U), h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice),
            "h2d"
        );
    }

    operator T*() const noexcept {
        return b.at<T>(0U);
    }
};

using Df = Dev<float>;

bool bf16_eq_f32(float x, u16 h) noexcept {
    u32 u = 0U;
    std::memcpy(&u, &x, sizeof(u));
    return u == (static_cast<u32>(h) << 16U);
}

template <typename T>
bool eq_slice(const T* a, const T* b, std::size_t n) noexcept {
    return std::memcmp(a, b, n * sizeof(T)) == 0;
}

template <typename T>
std::vector<T> rep_vec(const std::vector<T>& src, int rep) {
    std::vector<T> out;
    out.reserve(src.size() * sz(rep));
    for (int r = 0; r < rep; ++r) {
        out.insert(out.end(), src.begin(), src.end());
    }
    return out;
}

void set_kinds(std::vector<i8>& desc, int offset, std::initializer_list<int> kinds) {
    int k = 0;
    for (const int kind : kinds) {
        const std::size_t base = sz((offset + k) * kActionWidth);
        desc[base + 0U] = static_cast<i8>(offset + k);
        desc[base + 1U] = static_cast<i8>(kind);
        ++k;
    }
}

void softmax_ref(const float* z, int n, Vd& p, double& lse) {
    p.resize(sz(n));
    double mx = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < n; ++k) {
        mx = std::max(mx, D(z[k]));
    }
    double se = 0.0;
    for (int k = 0; k < n; ++k) {
        p[sz(k)] = std::exp(D(z[k]) - mx);
        se += p[sz(k)];
    }
    for (int k = 0; k < n; ++k) {
        p[sz(k)] /= se;
    }
    lse = mx + std::log(se);
}

void accum_f1_cat(Vd& ref, int base, double ce, double t1, bool t_pos, bool p_pos) {
    ref[sz(base + 0)] += 1.0;
    ref[sz(base + 1)] += ce;
    ref[sz(base + 2)] += t1;
    ref[sz(base + 3)] += (t_pos && p_pos) ? 1.0 : 0.0;
    ref[sz(base + 4)] += (!t_pos && p_pos) ? 1.0 : 0.0;
    ref[sz(base + 5)] += (t_pos && !p_pos) ? 1.0 : 0.0;
}

TEST(V71BcLoss, WinMaskedLabelSmoothingAndGradcheck) {
    constexpr int kB = 5, kTot = 18, kCap = 28;
    const std::vector<u32> hoff{0U, 1U, 3U, 8U, 12U};
    const std::vector<u8> hlc{1U, 2U, 5U, 4U, 6U}, hch{0U, 1U, 2U, 1U, 3U};
    std::vector<i8> hdesc(sz(kCap * kActionWidth), -1);
    set_kinds(hdesc, 0, {1});  // lc=1 forced -> grad=0
    set_kinds(hdesc, 1, {0, 5});  // lc=2 non-win -> eps=0
    set_kinds(hdesc, 3, {0, 4, 9, 5, 6});  // lc=5 Ron (kind=9) -> eps=0
    set_kinds(hdesc, 8, {1, 10, 2, 7});  // lc=4 Tsumo (kind=10) -> eps=0
    set_kinds(hdesc, 12, {1, 1, 2, 1, 3, 1});  // lc=6 discard -> eps=label_smoothing

    Vf hlogits(sz(kCap), std::numeric_limits<float>::quiet_NaN());
    for (int i = 0; i < kTot; ++i) {
        hlogits[sz(i)] = -1.2F + 0.19F * static_cast<float>((i * 7 + 3) % 17);
    }
    hlogits[20] = std::numeric_limits<float>::infinity();
    hlogits[21] = -std::numeric_limits<float>::infinity();
    hlogits[22] = 1.0e30F;

    const Vf hval{0.5F, -0.2F, 0.1F, -0.4F, 0.9F,  0.3F, -0.6F, -0.8F, -0.1F, 0.4F,
                  0.7F, -0.3F, 0.2F, -0.5F, -0.2F, 0.6F, 1.1F,  0.2F,  -0.3F, -0.9F};
    const Vf hst4{0.40F, 0.30F, 0.20F, 0.10F, 0.55F, 0.25F, 0.15F, 0.05F, 0.10F, 0.35F,
                  0.35F, 0.20F, 0.15F, 0.25F, 0.30F, 0.30F, 0.00F, 0.00F, 0.00F, 1.00F};

    Df logits(hlogits), val(hval), st4(hst4), d_logits(Vf(sz(kCap), 777.0F));
    Df d_val1(sz(kB * 4)), d_val2(sz(kB * 4)), losses(6U);
    Dev<i8> desc(hdesc);
    Dev<u32> off(hoff);
    Dev<u8> lc(hlc), ch(hch);

    BcV71LossConfig cfg{};
    cfg.batch = kB;
    cfg.total_cands = kTot;
    cfg.cand_cap = kCap;
    cfg.value_coef = 0.5F;
    cfg.label_smoothing = 0.06F;
    BcV71LossViews v{};
    v.logits = logits;
    v.desc_i8 = desc;
    v.offsets = off;
    v.legal_cnt = lc;
    v.chosen = ch;
    v.value_4c = val;
    v.soft_target4 = st4;
    v.d_logits = d_logits;
    v.d_value_4c = d_val1;
    v.d_losses_out = losses;

    auto verify = [&](const Vf* aw_h, const Vf& dl, const Vf& ls) {
        EXPECT_EQ(dl[0], 0.0F);
        for (int idx = kTot; idx < kCap; ++idx) {
            EXPECT_EQ(dl[sz(idx)], 0.0F);
        }
        double tot_aw = 0.0, ref_ce = 0.0, ref_ent = 0.0;
        for (int b = 1; b < kB; ++b) {
            tot_aw += (aw_h != nullptr) ? D((*aw_h)[sz(b)]) : 1.0;
        }
        for (int b = 1; b < kB; ++b) {
            const int n = hlc[sz(b)], c = hch[sz(b)], o = static_cast<int>(hoff[sz(b)]);
            const double aw = (aw_h != nullptr) ? D((*aw_h)[sz(b)]) : 1.0;
            const double eps = (b == 4) ? D(cfg.label_smoothing) : 0.0;
            Vd p;
            double lse = 0.0, ent = 0.0;
            softmax_ref(hlogits.data() + o, n, p, lse);
            ref_ce += aw * (lse - D(hlogits[sz(o + c)]));
            for (int k = 0; k < n; ++k) {
                ent -= p[sz(k)] * (D(hlogits[sz(o + k)]) - lse);
                const double q = ((k == c) ? (1.0 - eps) : 0.0) + eps / static_cast<double>(n);
                EXPECT_NEAR(dl[sz(o + k)], F((aw / tot_aw) * (p[sz(k)] - q)), 1.0e-5F);
            }
            ref_ent += aw * ent;
        }
        EXPECT_NEAR(ls[0], F(ref_ce), 1.0e-4F);
        EXPECT_NEAR(ls[1], F(ref_ent), 1.0e-4F);
        EXPECT_NEAR(ls[4], F(tot_aw), 1.0e-5F);
        EXPECT_FLOAT_EQ(ls[5], static_cast<float>(kB));
    };

    launch_v71_bc_loss_bwd(cfg, v, nullptr);
    sync_gpu();
    const Vf dl1 = d_logits.host(), dv1 = d_val1.host();
    verify(nullptr, dl1, losses.host());

    Vd p4;
    double lse4 = 0.0;
    softmax_ref(hlogits.data() + 12, 6, p4, lse4);
    EXPECT_GT(std::fabs(D(dl1[15]) - 0.25 * (p4[3] - 1.0)), 1.0e-2);

    const Vf haw{2.5F, 1.0F, 3.0F, 0.5F, 2.5F};
    Df aw_dev(haw);
    d_logits.fill_host(Vf(sz(kCap), -333.0F));
    v.actor_weight = aw_dev;
    v.d_value_4c = d_val2;
    launch_v71_bc_loss_bwd(cfg, v, nullptr);
    sync_gpu();
    verify(&haw, d_logits.host(), losses.host());
    EXPECT_EQ(dv1, d_val2.host());
}

TEST(V71BcLoss, Soft4ClassGrpTargetAndB3OutcomeExact) {
    constexpr int kB = 6, kC = 4, kValidB3 = 4;
    const Vf hv{0.6F,  -0.3F, 0.1F, -0.5F, -0.8F, 0.9F,  0.2F, -0.4F, 0.3F,  0.7F, -0.2F, -0.9F,
                -0.4F, -0.1F, 0.8F, 0.5F,  1.2F,  -0.6F, 0.0F, -0.7F, -0.2F, 0.4F, 0.3F,  0.9F};
    const Vf hq{0.55F, 0.25F, 0.15F, 0.05F, 0.10F, 0.40F, 0.35F, 0.15F, 0.20F, 0.30F, 0.30F, 0.20F,
                0.05F, 0.15F, 0.45F, 0.35F, 1.00F, 0.00F, 0.00F, 0.00F, 0.25F, 0.25F, 0.25F, 0.25F};
    const Vf hb3z{0.4F,  -0.5F, 0.8F,  -0.2F, 1.5F, -1.0F, 0.2F, 0.7F, -0.3F, 0.6F,  1.1F, -0.4F,
                  -0.7F, 0.2F,  -0.1F, 0.9F,  0.1F, 0.2F,  0.3F, 0.4F, 0.5F,  -0.8F, 0.0F, 0.3F};
    const std::vector<u8> hb3y{0U, 255U, 2U, 3U, 255U, 1U};

    auto run_rep = [&](int rep, Vf& dv_o, Vf& db3_o, Vf& l_o) {
        const int B = kB * rep;
        Df d_v(rep_vec(hv, rep)), d_q(rep_vec(hq, rep)), d_z(rep_vec(hb3z, rep));
        Df d_dv(sz(B * 4)), d_db3(Vf(sz(B * kC), 99.0F)), d_ls(6U);
        Dev<u8> d_y(rep_vec(hb3y, rep));
        BcV71LossConfig cfg{};
        cfg.batch = B;
        cfg.value_coef = 0.5F;
        cfg.w_b3_cls = 0.10F;
        cfg.b3_classes = kC;
        BcV71LossViews vw{};
        vw.value_4c = d_v;
        vw.soft_target4 = d_q;
        vw.b3_cls_logits = d_z;
        vw.b3_outcome = d_y;
        vw.d_value_4c = d_dv;
        vw.d_b3_cls = d_db3;
        vw.d_losses_out = d_ls;
        launch_v71_bc_loss_bwd(cfg, vw, nullptr);
        sync_gpu();
        dv_o = d_dv.host();
        db3_o = d_db3.host();
        l_o = d_ls.host();
    };

    Vf dv1, db3_1, l1, dv2, db3_2, l2;
    run_rep(1, dv1, db3_1, l1);
    run_rep(2, dv2, db3_2, l2);

    double ref_vce = 0.0, ref_b3ce = 0.0;
    for (int b = 0; b < kB; ++b) {
        Vd pv;
        double lsev = 0.0, qz = 0.0;
        softmax_ref(hv.data() + b * 4, 4, pv, lsev);
        const double inv_b = 1.0 / static_cast<double>(kB);
        for (int c = 0; c < 4; ++c) {
            const std::size_t idx = sz(b * 4 + c);
            qz += D(hq[idx]) * D(hv[idx]);
            EXPECT_NEAR(dv1[idx], F(0.5 * inv_b * (pv[sz(c)] - D(hq[idx]))), 1.0e-5F);
        }
        ref_vce += (lsev - qz) * inv_b;

        const int tgt = static_cast<int>(hb3y[sz(b)]);
        if (tgt == 255) {
            for (int c = 0; c < kC; ++c) {
                EXPECT_EQ(db3_1[sz(b * kC + c)], 0.0F);
            }
        } else {
            Vd pb;
            double lseb = 0.0;
            softmax_ref(hb3z.data() + b * kC, kC, pb, lseb);
            const double inv_v = 1.0 / static_cast<double>(kValidB3);
            ref_b3ce += (lseb - D(hb3z[sz(b * kC + tgt)])) * inv_v;
            for (int c = 0; c < kC; ++c) {
                const double q = (c == tgt) ? 1.0 : 0.0;
                EXPECT_NEAR(db3_1[sz(b * kC + c)], F(0.10 * inv_v * (pb[sz(c)] - q)), 1.0e-5F);
            }
        }
    }
    EXPECT_NEAR(l1[2], F(ref_vce), 1.0e-5F);
    EXPECT_NEAR(l1[3], F(ref_b3ce), 1.0e-5F);
    EXPECT_NEAR(l1[2], l2[2], 1.0e-5F);
    EXPECT_NEAR(l1[3], l2[3], 1.0e-5F);
    for (std::size_t i = 0U; i < db3_1.size(); ++i) {
        EXPECT_NEAR(db3_2[i], 0.5F * db3_1[i], 1.0e-5F);
    }
}

TEST(V71BcLoss, BcEvalMetricsAccuracyF1AndCalibration) {
    constexpr int kB = 9, kCap = 36;
    const std::vector<u32> hoff{0U, 1U, 6U, 11U, 15U, 18U, 21U, 25U, 29U};
    const std::vector<u8> hlc{1U, 5U, 5U, 4U, 3U, 3U, 4U, 4U, 4U};
    const std::vector<u8> hch{0U, 2U, 4U, 2U, 0U, 2U, 2U, 0U, 3U};
    const std::vector<u8> hrank{0U, 1U, 2U, 3U, 0U, 2U, 1U, 3U, 0U};
    std::vector<i8> hdesc(sz(kCap * kActionWidth), -1);
    const int kinds_list[33] = {1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 0, 4, 5, 6, 0, 5,
                                4, 0, 4, 8, 1, 2, 3, 3, 1, 2, 3, 1, 1, 2, 1, 3};
    for (int r = 0; r < 33; ++r) {
        hdesc[sz(r * kActionWidth + 0)] = static_cast<i8>(r);
        hdesc[sz(r * kActionWidth + 1)] = static_cast<i8>(kinds_list[r]);
    }

    const Vf hlogits{3.5F,  0.1F,    -0.5F, 2.4F,  0.8F,  -0.2F, 1.5F, 0.9F, -0.4F,
                     -1.0F, 0.2F,    -0.5F, 0.3F,  1.8F,  -0.1F, 0.2F, 1.4F, -0.6F,
                     1.1F,  -0.3F,   0.4F,  -0.8F, -0.2F, 0.9F,  1.7F, 0.3F, -0.5F,
                     2.1F,  -14.25F, 1.6F,  0.4F,  -0.7F, 0.1F,  0.0F, 0.0F, 0.0F};
    const Vf hval{1.2F,  0.1F,  -0.4F, -0.9F, -0.2F, 1.0F, 0.3F,  -0.5F, 0.4F,  0.1F,  0.9F, -0.3F,
                  -0.6F, -0.1F, 0.2F,  0.8F,  0.1F,  0.9F, -0.3F, -0.4F, -0.5F, 0.2F,  0.7F, 0.1F,
                  0.3F,  -0.4F, 0.8F,  -0.2F, 0.2F,  0.5F, -0.1F, -0.6F, 1.1F,  -0.3F, 0.0F, -0.8F};

    Df logits(hlogits), val(hval);
    Dev<i8> desc(hdesc);
    Dev<u32> off(hoff);
    Dev<u8> lc(hlc), ch(hch), rank(hrank);
    Dev<double> accum(sz(kBcV71MetricsFloats));
    const BcV71EvalViews ev{logits, desc, off, lc, ch, val, rank, accum};
    launch_v71_bc_eval_metrics(kB, kCap, ev, nullptr);
    sync_gpu();
    const Vd got1 = accum.host();

    Vd ref(sz(kBcV71MetricsFloats), 0.0);
    for (int b = 0; b < kB; ++b) {
        ref[0] += 1.0;
        const int n = static_cast<int>(hlc[sz(b)]), c = static_cast<int>(hch[sz(b)]);
        const int o = static_cast<int>(hoff[sz(b)]);
        for (int k = 0; k < n; ++k) {
            ref[31] = std::max(ref[31], std::fabs(D(hlogits[sz(o + k)])));
        }
        if (n > 1 && c < n) {
            Vd p;
            double lse = 0.0, ent = 0.0, sz1 = 0.0, sz2 = 0.0, mp = 0.0;
            softmax_ref(hlogits.data() + o, n, p, lse);
            const double ce = lse - D(hlogits[sz(o + c)]);
            int pred_k = 0, better = 0;
            unsigned int flags = 0U;
            for (int k = 0; k < n; ++k) {
                const double zk = D(hlogits[sz(o + k)]);
                ent -= p[sz(k)] * (zk - lse);
                sz1 += zk;
                sz2 += zk * zk;
                mp = std::max(mp, p[sz(k)]);
                pred_k = (zk > D(hlogits[sz(o + pred_k)])) ? k : pred_k;
                better +=
                    (zk > D(hlogits[sz(o + c)]) || (zk == D(hlogits[sz(o + c)]) && k < c)) ? 1 : 0;
                const int kd = static_cast<int>(hdesc[sz((o + k) * kActionWidth + 1)]);
                flags |= ((kd >= 1 && kd <= 3) ? 1U : 0U) | ((kd >= 4 && kd <= 8) ? 2U : 0U) |
                    ((kd == 3) ? 4U : 0U);
            }
            const double t1 = (better == 0) ? 1.0 : 0.0, t3 = (better < 3) ? 1.0 : 0.0;
            const double zm = sz1 / static_cast<double>(n);
            const int ck = static_cast<int>(hdesc[sz((o + c) * kActionWidth + 1)]);
            const int pk = static_cast<int>(hdesc[sz((o + pred_k) * kActionWidth + 1)]);
            ref[1] += 1.0;
            ref[2] += ce;
            ref[3] += t1;
            ref[4] += t3;
            ref[5] += ent;
            ref[29] += mp;
            ref[30] += std::sqrt(std::max(0.0, sz2 / static_cast<double>(n) - zm * zm));
            if ((flags & 1U) != 0U) {
                ref[6] += 1.0;
                ref[7] += ce;
                ref[8] += t1;
                ref[9] += t3;
            }
            if ((flags & 2U) != 0U) {
                accum_f1_cat(ref, 10, ce, t1, ck >= 4 && ck <= 8, pk >= 4 && pk <= 8);
            }
            if ((flags & 4U) != 0U) {
                accum_f1_cat(ref, 16, ce, t1, ck == 3, pk == 3);
            }
        }
        Vd pv;
        double lsev = 0.0, brier = 0.0;
        softmax_ref(hval.data() + b * 4, 4, pv, lsev);
        const int rk = static_cast<int>(hrank[sz(b)]);
        int argv = 0;
        for (int vc = 1; vc < 4; ++vc) {
            argv = (hval[sz(b * 4 + vc)] > hval[sz(b * 4 + argv)]) ? vc : argv;
        }
        for (int vc = 0; vc < 4; ++vc) {
            const double d = pv[sz(vc)] - ((vc == rk) ? 1.0 : 0.0);
            brier += d * d;
            ref[sz(25 + vc)] += pv[sz(vc)];
        }
        ref[22] += lsev - D(hval[sz(b * 4 + rk)]);
        ref[23] += brier;
        ref[24] += (argv == rk) ? 1.0 : 0.0;
    }

    EXPECT_TRUE(ref[13] == 1.0 && ref[14] == 1.0 && ref[15] == 1.0);
    EXPECT_TRUE(ref[19] == 1.0 && ref[20] == 1.0 && ref[21] == 1.0 && ref[31] == 14.25);
    for (int s = 0; s < kBcV71MetricsFloats; ++s) {
        EXPECT_NEAR(got1[sz(s)], ref[sz(s)], 1.0e-4) << "slot " << s;
    }
    launch_v71_bc_eval_metrics(kB, kCap, ev, nullptr);
    sync_gpu();
    const Vd got2 = accum.host();
    for (int s = 0; s < 31; ++s) {
        EXPECT_NEAR(got2[sz(s)], 2.0 * ref[sz(s)], 2.0e-4) << "accum slot " << s;
    }
    EXPECT_NEAR(got2[31], ref[31], 1.0e-5);
}

TEST(V71BcLoss, GatherMinibatchRoundtripAndOverflowGuard) {
    constexpr int kChunk = 8, kB = 5, kTokE = kTokenCount * kTokenWidth;
    const std::vector<u8> slc{3U, 5U, 2U, 4U, 6U, 1U, 3U, 4U}, sch{2U, 4U, 1U, 0U, 5U, 0U, 1U, 3U};
    std::vector<u32> soff(sz(kChunk), 0U);
    u32 tot_src = 0U;
    for (int i = 0; i < kChunk; ++i) {
        soff[sz(i)] = tot_src;
        tot_src += slc[sz(i)];
    }
    std::vector<u16> stok(sz(kChunk * kTokE));
    for (int i = 0; i < kChunk * kTokE; ++i) {
        const u32 ui = static_cast<u32>(i);
        const u16 sgn = ((ui & 1U) != 0U) ? 0x8000U : 0x0000U;
        const u16 ex = static_cast<u16>(0x3C00U + (((ui * 7U) & 0x1FU) << 4U));
        stok[sz(i)] = (ui % 17U == 0U) ? 0U : static_cast<u16>(sgn | ex | (ui & 0xFU));
    }
    std::vector<i8> sdesc(sz(tot_src) * sz(kActionWidth));
    for (std::size_t k = 0U; k < sdesc.size(); ++k) {
        sdesc[k] = static_cast<i8>((k * 13U + 5U) % 120U);
    }
    Vf sst4(sz(kChunk * 4)), saw(sz(kChunk)), sb3d(sz(kChunk));
    std::vector<u8> sb1(sz(kChunk * 34)), sb2a(sz(kChunk * 3)), sb3c(sz(kChunk));
    std::vector<u64> sb2b(sz(kChunk * 3));
    for (int i = 0; i < kChunk; ++i) {
        saw[sz(i)] = 0.5F + 0.25F * static_cast<float>(i);
        sb3d[sz(i)] = -0.8F + 0.2F * static_cast<float>(i);
        sb3c[sz(i)] = static_cast<u8>(i % 4);
        for (int c = 0; c < 4; ++c) {
            sst4[sz(i * 4 + c)] = 0.1F * static_cast<float>(c + 1) + 0.01F * static_cast<float>(i);
        }
        for (int f = 0; f < 34; ++f) {
            sb1[sz(i * 34 + f)] = static_cast<u8>((i + f) % 5 == 4 ? 255 : ((i + f) % 4));
        }
        for (int o = 0; o < 3; ++o) {
            sb2a[sz(i * 3 + o)] = static_cast<u8>((i + o) & 1);
            sb2b[sz(i * 3 + o)] =
                (static_cast<u64>(0x12345U) << static_cast<u32>(o)) ^ static_cast<u64>(i * 97);
        }
    }
    const std::vector<u32> hrow{6U, 1U, 4U, 0U, 7U};  // lc=3,5,6,3,4 -> total=21
    Dev<u32> d_row(hrow), d_soff(soff), d_doff(sz(kB)), d_tot(1U), d_ov(1U);
    Dev<u16> d_stok(stok);
    Dev<i8> d_sdesc(sdesc), d_ddesc(sz(32 * kActionWidth));
    Dev<u8> d_slc(slc), d_sch(sch), d_sb1(sb1), d_sb2a(sb2a), d_sb3c(sb3c);
    Dev<u8> d_dlc(sz(kB)), d_dch(sz(kB)), d_db1(sz(kB * 34)), d_db2a(sz(kB * 3)), d_db3c(sz(kB));
    Dev<u64> d_sb2b(sb2b), d_db2b(sz(kB * 3));
    Df d_sst4(sst4), d_saw(saw), d_sb3d(sb3d);
    Df d_dtok(sz(kB * kTokE)), d_dst4(sz(kB * 4)), d_daw(sz(kB)), d_db3d(sz(kB));
    BcV71GatherViews gv{d_row,  d_stok, d_sdesc, d_soff, d_slc,  d_sch,   d_sst4, d_saw, d_sb1,
                        d_sb2a, d_sb2b, d_sb3d,  d_sb3c, d_dtok, d_ddesc, d_doff, d_dlc, d_dch,
                        d_dst4, d_daw,  d_db1,   d_db2a, d_db2b, d_db3d,  d_db3c, d_tot, d_ov};
    launch_v71_bc_gather_minibatch({kB, kTokE, 32}, gv, nullptr);
    sync_gpu();
    EXPECT_TRUE(d_tot.host()[0] == 21U && d_ov.host()[0] == 0U);
    const Vf gtok = d_dtok.host(), gst4 = d_dst4.host(), gaw = d_daw.host(), gb3d = d_db3d.host();
    const std::vector<i8> gdesc = d_ddesc.host();
    const std::vector<u32> goff = d_doff.host();
    const std::vector<u8> glc = d_dlc.host(), gch = d_dch.host(), gb1 = d_db1.host();
    const std::vector<u8> gb2a = d_db2a.host(), gb3c = d_db3c.host();
    const std::vector<u64> gb2b = d_db2b.host();
    u32 exp_off = 0U;
    for (int i = 0; i < kB; ++i) {
        const std::size_t sd = hrow[sz(i)];
        EXPECT_TRUE(goff[sz(i)] == exp_off && glc[sz(i)] == slc[sd] && gch[sz(i)] == sch[sd]);
        EXPECT_TRUE(gaw[sz(i)] == saw[sd] && gb3d[sz(i)] == sb3d[sd] && gb3c[sz(i)] == sb3c[sd]);
        for (int j = 0; j < kTokE; ++j) {
            EXPECT_TRUE(bf16_eq_f32(gtok[sz(i * kTokE + j)], stok[sd * sz(kTokE) + sz(j)]));
        }
        const std::size_t d_off = sz(exp_off) * sz(kActionWidth);
        const std::size_t s_off = sz(soff[sd]) * sz(kActionWidth);
        EXPECT_TRUE(
            eq_slice(gdesc.data() + d_off, sdesc.data() + s_off, sz(slc[sd]) * sz(kActionWidth))
        );
        EXPECT_TRUE(eq_slice(gst4.data() + sz(i * 4), sst4.data() + sd * 4U, 4U));
        EXPECT_TRUE(eq_slice(gb1.data() + sz(i * 34), sb1.data() + sd * 34U, 34U));
        EXPECT_TRUE(eq_slice(gb2a.data() + sz(i * 3), sb2a.data() + sd * 3U, 3U));
        EXPECT_TRUE(eq_slice(gb2b.data() + sz(i * 3), sb2b.data() + sd * 3U, 3U));
        exp_off += slc[sd];
    }
    constexpr int kSmallCap = 10, kGuardRows = 16;
    constexpr i8 kSentinel = 0x5A;
    Dev<i8> d_guarded(std::vector<i8>(sz((kSmallCap + kGuardRows) * kActionWidth), kSentinel));
    d_ov.b.zero_async(nullptr);
    gv.dst_desc = d_guarded;
    launch_v71_bc_gather_minibatch({kB, kTokE, kSmallCap}, gv, nullptr);
    sync_gpu();
    EXPECT_TRUE(d_ov.host()[0] == 3U && d_tot.host()[0] == 8U);
    const std::vector<u8> olc = d_dlc.host();
    const std::vector<u32> ooff = d_doff.host();
    EXPECT_TRUE(olc[0] == 3U && olc[1] == 5U && ooff[0] == 0U && ooff[1] == 3U);
    for (int i = 2; i < kB; ++i) {
        EXPECT_TRUE(olc[sz(i)] == 0U && ooff[sz(i)] == 0U);
    }
    const std::vector<i8> guarded = d_guarded.host();
    for (int idx = 8 * kActionWidth; idx < (kSmallCap + kGuardRows) * kActionWidth; ++idx) {
        EXPECT_EQ(guarded[sz(idx)], kSentinel) << "OOB write at byte " << idx;
    }
}

TEST(V71BcLoss, SentinelMaskedCriticRowsNormalizedAndZeroed) {
    constexpr int kB = 4;
    const Vf hval{
        0.4F,
        -0.2F,
        0.7F,
        -0.5F,
        -0.3F,
        0.8F,
        0.1F,
        -0.6F,
        0.9F,
        0.2F,
        -0.4F,
        0.5F,
        -0.7F,
        -0.1F,
        0.3F,
        0.6F
    };
    // Rows 0 and 2 valid; rows 1 and 3 sentinel-masked (q[0] < 0).
    const Vf hst4{
        0.40F,
        0.30F,
        0.20F,
        0.10F,
        -1.0F,
        0.0F,
        0.0F,
        0.0F,
        0.15F,
        0.25F,
        0.35F,
        0.25F,
        -1.0F,
        0.0F,
        0.0F,
        0.0F
    };
    Df val(hval), st4(hst4), d_val(Vf(sz(kB * 4), 99.0F)), losses(6U);
    BcV71LossConfig cfg{};
    cfg.batch = kB;
    cfg.value_coef = 0.5F;
    BcV71LossViews v{};
    v.value_4c = val;
    v.soft_target4 = st4;
    v.d_value_4c = d_val;
    v.d_losses_out = losses;
    launch_v71_bc_loss_bwd(cfg, v, nullptr);
    sync_gpu();
    const Vf g = d_val.host();
    const Vf l = losses.host();

    double exp_ce = 0.0;
    for (const int b : {0, 2}) {
        Vd p;
        double lse = 0.0;
        softmax_ref(hval.data() + b * 4, 4, p, lse);
        double dot = 0.0;
        for (int c = 0; c < 4; ++c) {
            dot += D(hst4[sz(b * 4 + c)]) * D(hval[sz(b * 4 + c)]);
            const double exp_g = (0.5 / 2.0) * (p[sz(c)] - D(hst4[sz(b * 4 + c)]));
            EXPECT_NEAR(g[sz(b * 4 + c)], F(exp_g), 1.0e-6F) << "valid row " << b << " c=" << c;
        }
        exp_ce += (lse - dot) / 2.0;
    }
    for (const int b : {1, 3}) {
        for (int c = 0; c < 4; ++c) {
            EXPECT_FLOAT_EQ(g[sz(b * 4 + c)], 0.0F) << "masked row " << b << " c=" << c;
        }
    }
    EXPECT_NEAR(l[2], F(exp_ce), 1.0e-5F);

    // All-masked batch: finite zero loss and all-zero gradients.
    const Vf all_mask(sz(kB * 4), -1.0F);
    st4.fill_host(all_mask);
    d_val.fill_host(Vf(sz(kB * 4), 42.0F));
    launch_v71_bc_loss_bwd(cfg, v, nullptr);
    sync_gpu();
    EXPECT_FLOAT_EQ(losses.host()[2], 0.0F);
    for (const float gv : d_val.host()) {
        EXPECT_FLOAT_EQ(gv, 0.0F);
    }
}

}  // namespace
