#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_heads.hpp"

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using namespace hydra3::v72;

template <typename T>
class DevBuf {
public:
    explicit DevBuf(Sz n) : n_(n) {
        if (n_ > 0U) {
            EXPECT_EQ(cudaMalloc(&ptr_, n_ * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemset(ptr_, 0, n_ * sizeof(T)), cudaSuccess);
        }
    }

    ~DevBuf() {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h) {
        ASSERT_EQ(h.size(), n_);
        if (n_ > 0U) {
            ASSERT_EQ(
                cudaMemcpy(ptr_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice),
                cudaSuccess
            );
        }
    }

    std::vector<T> download() const {
        std::vector<T> h(n_);
        if (n_ > 0U) {
            EXPECT_EQ(
                cudaMemcpy(h.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
        }
        return h;
    }

    T* get() const noexcept {
        return ptr_;
    }

private:
    Sz n_ = 0U;
    T* ptr_ = nullptr;
};

std::vector<Bf16> rand_bf16(Sz n, std::mt19937& rng, float scale = 0.5F) {
    std::normal_distribution<float> nd(0.0F, scale);
    std::vector<Bf16> out(n);
    for (Sz i = 0U; i < n; ++i) {
        out[i] = __float2bfloat16(nd(rng));
    }
    return out;
}

std::vector<double> to_f64(const std::vector<Bf16>& v) {
    std::vector<double> out(v.size());
    for (Sz i = 0U; i < v.size(); ++i) {
        out[i] = static_cast<double>(__bfloat162float(v[i]));
    }
    return out;
}

double rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (Sz i = 0U; i < got.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num) / std::max(1.0e-9, std::sqrt(den));
}

TEST(V72Heads, QkRmsNormExactFp64ParityAndSlotIsolation) {
    std::mt19937 rng(72101);
    constexpr Sz R = 39U * 3U;
    constexpr Sz H = 10U;
    constexpr Sz D = 64U;
    constexpr Sz W = H * D;
    constexpr float kEps = 1.0e-6F;

    const auto qgkv = rand_bf16(R * 4U * W, rng, 0.7F);
    const auto gq = rand_bf16(W, rng, 1.0F);
    const auto gk = rand_bf16(W, rng, 1.0F);
    const auto dq_in = rand_bf16(R * W, rng, 0.5F);
    const auto dk_in = rand_bf16(R * W, rng, 0.5F);
    const auto dqgkv_init = rand_bf16(R * 4U * W, rng, 0.4F);

    DevBuf<Bf16> d_qgkv(qgkv.size()), d_gq(W), d_gk(W), d_qn(R * W), d_kn(R * W);
    DevBuf<Bf16> d_dqn(dq_in.size()), d_dkn(dk_in.size()), d_dqgkv(dqgkv_init.size());
    DevBuf<float> d_rq(R * H), d_rk(R * H), d_dgq(W), d_dgk(W);
    d_qgkv.upload(qgkv);
    d_gq.upload(gq);
    d_gk.upload(gk);
    d_dqn.upload(dq_in);
    d_dkn.upload(dk_in);
    d_dqgkv.upload(dqgkv_init);

    QkRmsNormV72Config cfg{static_cast<int>(R), static_cast<int>(H), static_cast<int>(D), kEps};
    launch_v72_qk_rmsnorm_fwd(
        cfg,
        {d_qgkv.get(), d_gq.get(), d_gk.get(), d_qn.get(), d_kn.get(), d_rq.get(), d_rk.get()},
        nullptr
    );
    launch_v72_qk_rmsnorm_bwd(
        cfg,
        {d_dqn.get(),
         d_dkn.get(),
         d_qgkv.get(),
         d_gq.get(),
         d_gk.get(),
         d_rq.get(),
         d_rk.get(),
         d_dqgkv.get(),
         d_dgq.get(),
         d_dgk.get()},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto qgkv_d = to_f64(qgkv);
    const auto gq_d = to_f64(gq);
    const auto gk_d = to_f64(gk);
    const auto dqn_d = to_f64(dq_in);
    const auto dkn_d = to_f64(dk_in);

    std::vector<double> ref_qn(R * W, 0.0), ref_kn(R * W, 0.0);
    std::vector<double> ref_dqgkv = to_f64(dqgkv_init);
    std::vector<double> ref_dgq(W, 0.0), ref_dgk(W, 0.0);

    for (Sz r = 0U; r < R; ++r) {
        for (Sz is_k = 0U; is_k < 2U; ++is_k) {
            const auto& gv = (is_k != 0U) ? gk_d : gq_d;
            const auto& dyv = (is_k != 0U) ? dkn_d : dqn_d;
            auto& yref = (is_k != 0U) ? ref_kn : ref_qn;
            auto& dgref = (is_k != 0U) ? ref_dgk : ref_dgq;
            const Sz slot_off = (is_k != 0U) ? (2U * W) : 0U;
            for (Sz h = 0U; h < H; ++h) {
                double ss = 0.0;
                for (Sz d = 0U; d < D; ++d) {
                    const double x = qgkv_d[r * 4U * W + slot_off + h * D + d];
                    ss += x * x;
                }
                const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(D) + kEps);
                double dot = 0.0;
                for (Sz d = 0U; d < D; ++d) {
                    const Sz c = h * D + d;
                    const double x = qgkv_d[r * 4U * W + slot_off + c];
                    yref[r * W + c] = x * rstd * gv[c];
                    const double dy = dyv[r * W + c];
                    dgref[c] += dy * x * rstd;
                    dot += dy * gv[c] * x;
                }
                const double coeff = dot * rstd * rstd / static_cast<double>(D);
                for (Sz d = 0U; d < D; ++d) {
                    const Sz c = h * D + d;
                    const double x = qgkv_d[r * 4U * W + slot_off + c];
                    const double dy = dyv[r * W + c];
                    ref_dqgkv[r * 4U * W + slot_off + c] = rstd * (dy * gv[c] - x * coeff);
                }
            }
        }
    }

    const auto got_dgq_f = d_dgq.download();
    const auto got_dgk_f = d_dgk.download();
    EXPECT_LT(rel_l2(to_f64(d_qn.download()), ref_qn), 5.0e-3);
    EXPECT_LT(rel_l2(to_f64(d_kn.download()), ref_kn), 5.0e-3);
    EXPECT_LT(rel_l2(to_f64(d_dqgkv.download()), ref_dqgkv), 6.0e-3);
    EXPECT_LT(rel_l2(std::vector<double>(got_dgq_f.begin(), got_dgq_f.end()), ref_dgq), 6.0e-3);
    EXPECT_LT(rel_l2(std::vector<double>(got_dgk_f.begin(), got_dgk_f.end()), ref_dgk), 6.0e-3);
}

TEST(V72Heads, BlockAttnResW640ExactFp64ParityAndGradcheck) {
    std::mt19937 rng(72102);
    constexpr Sz R = 48U;
    constexpr Sz W = 640U;
    constexpr Sz S = 5U;
    constexpr float kEps = 1.0e-6F;

    std::vector<std::vector<Bf16>> h_src(S);
    std::vector<std::unique_ptr<DevBuf<Bf16>>> d_src;
    std::vector<std::unique_ptr<DevBuf<float>>> d_dsrc;
    BlockAttnResV72FwdViews fv{};
    BlockAttnResV72BwdViews bv{};
    for (Sz s = 0U; s < S; ++s) {
        h_src[s] = rand_bf16(R * W, rng, 0.5F);
        d_src.push_back(std::make_unique<DevBuf<Bf16>>(R * W));
        d_src.back()->upload(h_src[s]);
        d_dsrc.push_back(std::make_unique<DevBuf<float>>(R * W));
        fv.sources_bf16[s] = d_src.back()->get();
        bv.sources_bf16[s] = d_src.back()->get();
        bv.d_sources_f32_io[s] = d_dsrc.back()->get();
    }
    const auto h_q = rand_bf16(W, rng, 0.25F);
    const auto h_dh = rand_bf16(R * W, rng, 0.4F);
    DevBuf<Bf16> d_q(W), d_out(R * W), d_dh(R * W);
    DevBuf<float> d_alpha(R * S), d_rstd(R * S), d_dq(W);
    d_q.upload(h_q);
    d_dh.upload(h_dh);

    fv.query_bf16 = d_q.get();
    fv.out_bf16 = d_out.get();
    fv.alpha_out = d_alpha.get();
    fv.rstd_out = d_rstd.get();
    bv.query_bf16 = d_q.get();
    bv.d_out_bf16 = d_dh.get();
    bv.alpha = d_alpha.get();
    bv.rstd = d_rstd.get();
    bv.d_query_f32_io = d_dq.get();

    BlockAttnResV72Config cfg{static_cast<int>(R), static_cast<int>(W), static_cast<int>(S), kEps};
    launch_v72_block_attnres_fwd(cfg, fv, nullptr);
    launch_v72_block_attnres_bwd(cfg, bv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::vector<double>> src_d(S);
    for (Sz s = 0U; s < S; ++s) {
        src_d[s] = to_f64(h_src[s]);
    }
    const auto q_d = to_f64(h_q);
    const auto dh_d = to_f64(h_dh);

    std::vector<double> ref_out(R * W, 0.0);
    std::vector<double> ref_dq(W, 0.0);
    std::vector<std::vector<double>> ref_dsrc(S, std::vector<double>(R * W, 0.0));

    for (Sz r = 0U; r < R; ++r) {
        double rstd[S]{}, z[S]{}, a[S]{}, da[S]{}, qd[S]{};
        double mx = -1e30;
        for (Sz s = 0U; s < S; ++s) {
            double ss = 0.0;
            double dot = 0.0;
            for (Sz j = 0U; j < W; ++j) {
                const double x = src_d[s][r * W + j];
                ss += x * x;
                dot += q_d[j] * x;
            }
            rstd[s] = 1.0 / std::sqrt(ss / static_cast<double>(W) + kEps);
            qd[s] = dot;
            z[s] = dot * rstd[s];
            mx = std::max(mx, z[s]);
        }
        double sm = 0.0;
        for (Sz s = 0U; s < S; ++s) {
            a[s] = std::exp(z[s] - mx);
            sm += a[s];
        }
        for (Sz s = 0U; s < S; ++s) {
            a[s] /= sm;
        }
        for (Sz j = 0U; j < W; ++j) {
            double acc = 0.0;
            for (Sz s = 0U; s < S; ++s) {
                acc += a[s] * src_d[s][r * W + j];
            }
            ref_out[r * W + j] = acc;
        }
        double m = 0.0;
        for (Sz s = 0U; s < S; ++s) {
            double d = 0.0;
            for (Sz j = 0U; j < W; ++j) {
                d += dh_d[r * W + j] * src_d[s][r * W + j];
            }
            da[s] = d;
            m += a[s] * d;
        }
        for (Sz s = 0U; s < S; ++s) {
            const double dz = a[s] * (da[s] - m);
            const double dz_r = dz * rstd[s];
            const double cs = dz_r * rstd[s] * rstd[s] * qd[s] / static_cast<double>(W);
            for (Sz j = 0U; j < W; ++j) {
                const double x = src_d[s][r * W + j];
                ref_dsrc[s][r * W + j] += a[s] * dh_d[r * W + j] + dz_r * q_d[j] - cs * x;
                ref_dq[j] += dz_r * x;
            }
        }
    }

    EXPECT_LT(rel_l2(to_f64(d_out.download()), ref_out), 6.0e-3);
    const auto got_dq_f = d_dq.download();
    EXPECT_LT(rel_l2(std::vector<double>(got_dq_f.begin(), got_dq_f.end()), ref_dq), 6.0e-3);
    for (Sz s = 0U; s < S; ++s) {
        const auto got_f = d_dsrc[s]->download();
        EXPECT_LT(rel_l2(std::vector<double>(got_f.begin(), got_f.end()), ref_dsrc[s]), 6.0e-3);
    }
}

TEST(V72Heads, EditScorerAndPma4ExactFp64Parity) {
    std::mt19937 rng(72103);
    constexpr Sz B = 6U;
    constexpr Sz W = 640U;

    std::vector<std::uint32_t> offs(B);
    std::vector<std::uint8_t> lcs(B);
    std::vector<std::int8_t> desc;
    for (Sz b = 0U; b < B; ++b) {
        offs[b] = static_cast<std::uint32_t>(desc.size() / static_cast<Sz>(kV72ActionDescWidth));
        const Sz lc = 4U + (b % 3U);
        lcs[b] = static_cast<std::uint8_t>(lc);
        for (Sz k = 0U; k < lc; ++k) {
            std::int8_t row[16];
            for (Sz j = 0U; j < 16U; ++j) {
                row[j] = -1;
            }
            row[0] = static_cast<std::int8_t>(k);
            row[1] = static_cast<std::int8_t>((b + k) % static_cast<Sz>(kV72ActionKindCount));
            row[2] = (k == 0U) ? -1 : static_cast<std::int8_t>(k % 4U);
            row[3] = (k == 3U) ? -1 : static_cast<std::int8_t>((b * 5U + k * 3U) % 34U);
            row[4] = static_cast<std::int8_t>(k & 1U);
            row[5] = static_cast<std::int8_t>((k >> 1U) & 1U);
            row[6] = static_cast<std::int8_t>(k == 2U ? 1 : 0);
            if (k == 1U) {
                row[7] = 4;
                row[8] = 5;
                row[11] = 1;
                row[12] = 0;
            } else if (k == 2U) {
                row[7] = 13;
                row[8] = 13;
                row[11] = 1;
                row[12] = 0;
            }
            row[15] = static_cast<std::int8_t>(k == 1U ? 1 : 0);
            desc.insert(desc.end(), row, row + 16);
        }
    }
    const Sz tc = desc.size() / 16U;

    const auto tp = rand_bf16(B * 34U * W, rng, 0.3F);
    const auto te = rand_bf16(B * 34U * W, rng, 0.3F);
    const auto sp = rand_bf16(B * 4U * W, rng, 0.3F);
    const auto gp = rand_bf16(B * W, rng, 0.3F);
    const auto ke = rand_bf16(13U * W, rng, 0.3F);
    const auto se = rand_bf16(14U * W, rng, 0.3F);
    const auto np = rand_bf16(W, rng, 0.3F);
    const auto ns = rand_bf16(W, rng, 0.3F);
    const auto ec = rand_bf16(4U * W, rng, 0.3F);
    const auto er = rand_bf16(W, rng, 0.3F);
    const auto bs = rand_bf16(W, rng, 0.3F);
    const auto dha = rand_bf16(tc * W, rng, 0.4F);

    DevBuf<std::int8_t> d_desc(desc.size());
    DevBuf<std::uint32_t> d_offs(B);
    DevBuf<std::uint8_t> d_lcs(B);
    DevBuf<Bf16> d_tp(tp.size()), d_te(te.size()), d_sp(sp.size()), d_gp(gp.size());
    DevBuf<Bf16> d_ke(ke.size()), d_se(se.size()), d_np(W), d_ns(W), d_ec(4U * W), d_er(W), d_bs(W);
    DevBuf<Bf16> d_hpre(tc * W), d_hact(tc * W), d_dha(tc * W);
    DevBuf<float> d_dtp(tp.size()), d_dte(te.size()), d_dsp(sp.size()), d_dgp(gp.size());
    DevBuf<float> d_dke(ke.size()), d_dse(se.size()), d_dnp(W), d_dns(W), d_dec(4U * W), d_der(W),
        d_dbs(W);

    d_desc.upload(desc);
    d_offs.upload(offs);
    d_lcs.upload(lcs);
    d_tp.upload(tp);
    d_te.upload(te);
    d_sp.upload(sp);
    d_gp.upload(gp);
    d_ke.upload(ke);
    d_se.upload(se);
    d_np.upload(np);
    d_ns.upload(ns);
    d_ec.upload(ec);
    d_er.upload(er);
    d_bs.upload(bs);
    d_dha.upload(dha);

    EditScorerV72Config ecfg{static_cast<int>(B), static_cast<int>(W)};
    launch_v72_edit_scorer_fwd(
        ecfg,
        {d_desc.get(),
         d_offs.get(),
         d_lcs.get(),
         d_tp.get(),
         d_te.get(),
         d_sp.get(),
         d_gp.get(),
         d_ke.get(),
         d_se.get(),
         d_np.get(),
         d_ns.get(),
         d_ec.get(),
         d_er.get(),
         d_bs.get(),
         d_hpre.get(),
         d_hact.get()},
        nullptr
    );
    launch_v72_edit_scorer_bwd(
        ecfg,
        {d_desc.get(),
         d_offs.get(),
         d_lcs.get(),
         d_hpre.get(),
         d_dha.get(),
         d_dtp.get(),
         d_dte.get(),
         d_dsp.get(),
         d_dgp.get(),
         d_dke.get(),
         d_dse.get(),
         d_dnp.get(),
         d_dns.get(),
         d_dec.get(),
         d_der.get(),
         d_dbs.get()},
        nullptr
    );

    const auto enc = rand_bf16(B * 39U * W, rng, 0.4F);
    const auto seeds = rand_bf16(4U * W, rng, 0.4F);
    const auto dpool = rand_bf16(B * 4U * W, rng, 0.4F);
    DevBuf<Bf16> d_enc(enc.size()), d_seeds(seeds.size()), d_pool(B * 4U * W),
        d_dpool(dpool.size());
    DevBuf<float> d_aw(B * 4U * 39U), d_denc(enc.size()), d_dseeds(seeds.size());
    d_enc.upload(enc);
    d_seeds.upload(seeds);
    d_dpool.upload(dpool);
    Pma4V72Config pcfg{static_cast<int>(B), 39, static_cast<int>(W), 4};
    launch_v72_pma4_pool_fwd(pcfg, {d_enc.get(), d_seeds.get(), d_pool.get(), d_aw.get()}, nullptr);
    launch_v72_pma4_pool_bwd(
        pcfg,
        {d_enc.get(), d_seeds.get(), d_aw.get(), d_dpool.get(), d_denc.get(), d_dseeds.get()},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto tp_d = to_f64(tp), te_d = to_f64(te), sp_d = to_f64(sp), gp_d = to_f64(gp);
    const auto ke_d = to_f64(ke), se_d = to_f64(se), np_d = to_f64(np), ns_d = to_f64(ns);
    const auto ec_d = to_f64(ec), er_d = to_f64(er), bs_d = to_f64(bs), dha_d = to_f64(dha);
    std::vector<double> ref_hact(tc * W, 0.0), ref_dte(te.size(), 0.0), ref_dgp(gp.size(), 0.0);
    for (Sz b = 0U; b < B; ++b) {
        for (Sz k = 0U; k < static_cast<Sz>(lcs[b]); ++k) {
            const Sz crow = static_cast<Sz>(offs[b]) + k;
            const std::int8_t* row = desc.data() + crow * 16U;
            const Sz kind = static_cast<Sz>(row[1]);
            const int src_i = static_cast<int>(row[2]);
            const int pri_i = static_cast<int>(row[3]);
            const bool src_ok = (src_i >= 0 && src_i < 4);
            const bool pri_ok = (pri_i >= 0 && pri_i < 34);
            std::uint32_t sm = ((pri_ok && row[4] > 0) ? 1U : 0U) | ((row[5] > 0) ? 2U : 0U) |
                ((row[6] > 0) ? 4U : 0U) | ((row[15] > 0) ? 8U : 0U) | (src_ok ? 16U : 0U) |
                (pri_ok ? 32U : 0U);
            int rem[4], rred[4];
            for (Sz j = 0U; j < 4U; ++j) {
                rem[j] =
                    (row[7U + j] >= 0 && row[7U + j] < 34) ? static_cast<int>(row[7U + j]) : -1;
                rred[j] = (rem[j] >= 0 && row[11U + j] > 0) ? 1 : 0;
                if (rem[j] >= 0) {
                    sm |= (1U << (6U + static_cast<unsigned int>(j)));
                    if (rred[j] != 0) {
                        sm |= (1U << (10U + static_cast<unsigned int>(j)));
                    }
                }
            }
            for (Sz c = 0U; c < W; ++c) {
                double acc = gp_d[b * W + c] + bs_d[c] + ke_d[kind * W + c] +
                    (pri_ok ? tp_d[(b * 34U + static_cast<Sz>(pri_i)) * W + c] : np_d[c]) +
                    (src_ok ? sp_d[(b * 4U + static_cast<Sz>(src_i)) * W + c] : ns_d[c]);
                for (unsigned int bit = 0U; bit < 14U; ++bit) {
                    if (((sm >> bit) & 1U) != 0U) {
                        acc += se_d[static_cast<Sz>(bit) * W + c];
                    }
                }
                for (Sz i = 0U; i < 4U; ++i) {
                    if (rem[i] < 0) {
                        continue;
                    }
                    bool seen = false;
                    for (Sz j = 0U; j < i; ++j) {
                        if (rem[j] == rem[i]) {
                            seen = true;
                        }
                    }
                    if (seen) {
                        continue;
                    }
                    Sz cnt = 0U;
                    int hr = 0;
                    for (Sz j = i; j < 4U; ++j) {
                        if (rem[j] == rem[i]) {
                            ++cnt;
                            hr |= rred[j];
                        }
                    }
                    acc += te_d[(b * 34U + static_cast<Sz>(rem[i])) * W + c] +
                        ec_d[(cnt - 1U) * W + c] + ((hr != 0) ? er_d[c] : 0.0);
                }
                const double sig = 1.0 / (1.0 + std::exp(-acc));
                ref_hact[crow * W + c] = acc * sig;
                const double dp = dha_d[crow * W + c] * sig * (1.0 + acc * (1.0 - sig));
                ref_dgp[b * W + c] += dp;
                for (Sz i = 0U; i < 4U; ++i) {
                    if (rem[i] < 0) {
                        continue;
                    }
                    bool seen = false;
                    for (Sz j = 0U; j < i; ++j) {
                        if (rem[j] == rem[i]) {
                            seen = true;
                        }
                    }
                    if (seen) {
                        continue;
                    }
                    ref_dte[(b * 34U + static_cast<Sz>(rem[i])) * W + c] += dp;
                }
            }
        }
    }
    EXPECT_LT(rel_l2(to_f64(d_hact.download()), ref_hact), 8.0e-3);
    const auto got_dgp = d_dgp.download();
    const auto got_dte = d_dte.download();
    EXPECT_LT(rel_l2(std::vector<double>(got_dgp.begin(), got_dgp.end()), ref_dgp), 8.0e-3);
    EXPECT_LT(rel_l2(std::vector<double>(got_dte.begin(), got_dte.end()), ref_dte), 8.0e-3);

    const auto enc_d = to_f64(enc), seeds_d = to_f64(seeds), dpool_d = to_f64(dpool);
    std::vector<double> ref_pool(B * 4U * W, 0.0), ref_denc(enc.size(), 0.0),
        ref_dseeds(4U * W, 0.0);
    const double inv_sw = 1.0 / std::sqrt(static_cast<double>(W));
    for (Sz b = 0U; b < B; ++b) {
        for (Sz s = 0U; s < 4U; ++s) {
            double z[39]{}, a[39]{}, da[39]{};
            double mx = -1e30;
            for (Sz t = 0U; t < 39U; ++t) {
                double dot = 0.0;
                for (Sz c = 0U; c < W; ++c) {
                    dot += seeds_d[s * W + c] * enc_d[(b * 39U + t) * W + c];
                }
                z[t] = dot * inv_sw;
                mx = std::max(mx, z[t]);
            }
            double sm = 0.0;
            for (Sz t = 0U; t < 39U; ++t) {
                a[t] = std::exp(z[t] - mx);
                sm += a[t];
            }
            for (Sz t = 0U; t < 39U; ++t) {
                a[t] /= sm;
            }
            for (Sz c = 0U; c < W; ++c) {
                double acc = 0.0;
                for (Sz t = 0U; t < 39U; ++t) {
                    acc += a[t] * enc_d[(b * 39U + t) * W + c];
                }
                ref_pool[(b * 4U + s) * W + c] = acc;
            }
            double m = 0.0;
            for (Sz t = 0U; t < 39U; ++t) {
                double d = 0.0;
                for (Sz c = 0U; c < W; ++c) {
                    d += dpool_d[(b * 4U + s) * W + c] * enc_d[(b * 39U + t) * W + c];
                }
                da[t] = d;
                m += a[t] * d;
            }
            for (Sz t = 0U; t < 39U; ++t) {
                const double dz = a[t] * (da[t] - m) * inv_sw;
                for (Sz c = 0U; c < W; ++c) {
                    ref_dseeds[s * W + c] += dz * enc_d[(b * 39U + t) * W + c];
                    ref_denc[(b * 39U + t) * W + c] +=
                        a[t] * dpool_d[(b * 4U + s) * W + c] + dz * seeds_d[s * W + c];
                }
            }
        }
    }
    EXPECT_LT(rel_l2(to_f64(d_pool.download()), ref_pool), 6.0e-3);
    const auto got_denc = d_denc.download();
    const auto got_dseeds = d_dseeds.download();
    EXPECT_LT(rel_l2(std::vector<double>(got_denc.begin(), got_denc.end()), ref_denc), 6.0e-3);
    EXPECT_LT(
        rel_l2(std::vector<double>(got_dseeds.begin(), got_dseeds.end()), ref_dseeds),
        6.0e-3
    );
}

}  // namespace
