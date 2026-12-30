#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "hydra3/checkpoint.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/v7_attnres_defer_g4.cuh"
#include "hydra3/kernels/g4/v7_attnres_g4.cuh"
#include "hydra3/trainer.hpp"

namespace {

using namespace hydra3;
using namespace hydra3::kernels;
using Bf16 = __nv_bfloat16;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using i8 = std::int8_t;
using u32 = std::uint32_t;
using sz = std::size_t;
using vf = std::vector<float>;

void cpy(void* d, const void* s, sz nb, cudaMemcpyKind k) {
    cuda_check(cudaMemcpy(d, s, nb, k), "memcpy");
}

template <typename T>
struct Buf {
    GpuArena a;

    explicit Buf(sz cnt = 1U) : a(std::max<sz>(cnt, 1U) * sizeof(T)) {
        a.zero_async(nullptr);
    }

    explicit Buf(const std::vector<T>& s) : a(s.size() * sizeof(T)) {
        put(s);
    }

    void put(const std::vector<T>& s) {
        if (a.bytes() != s.size() * sizeof(T)) {
            a.allocate(s.size() * sizeof(T));
        }
        cpy(a.raw(), s.data(), a.bytes(), cudaMemcpyHostToDevice);
    }

    std::vector<T> get() const {
        std::vector<T> o(a.bytes() / sizeof(T));
        cpy(o.data(), a.raw(), a.bytes(), cudaMemcpyDeviceToHost);
        return o;
    }

    operator T*() const {
        return a.at<T>(0U);
    }
};

vf make_rand(std::mt19937_64& rng, sz n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    vf o(n);
    for (float& v : o) {
        v = d(rng);
    }
    return o;
}

std::vector<Bf16> to_bf16(const vf& v) {
    std::vector<Bf16> o(v.size());
    for (sz i = 0U; i < v.size(); ++i) {
        o[i] = __float2bfloat16_rn(v[i]);
    }
    return o;
}

vf from_bf16(const std::vector<Bf16>& v) {
    vf o(v.size());
    for (sz i = 0U; i < v.size(); ++i) {
        o[i] = __bfloat162float(v[i]);
    }
    return o;
}

void synth_attnres_fwd_host(
    const std::array<vf, 5>& srcs,
    int n_src,
    const vf& query,
    int rows,
    vf& alpha_out,
    vf& rinv_out,
    vf& mean_out,
    vf& rstd_out
) {
    constexpr sz kW = 512U;
    alpha_out.assign(static_cast<sz>(rows) * 5U, 0.0f);
    rinv_out.assign(static_cast<sz>(rows) * 5U, 0.0f);
    mean_out.assign(static_cast<sz>(rows), 0.0f);
    rstd_out.assign(static_cast<sz>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const sz base = static_cast<sz>(r) * kW;
        std::array<float, 5> sc{}, ri{};
        for (int k = 0; k < n_src; ++k) {
            float ss = 0.0f, qd = 0.0f;
            for (sz c = 0U; c < kW; ++c) {
                const float v = srcs[static_cast<sz>(k)][base + c];
                ss += v * v;
                qd += query[c] * v;
            }
            ri[static_cast<sz>(k)] = 1.0f / std::sqrt(ss / 512.0f + 1e-5f);
            sc[static_cast<sz>(k)] = qd * ri[static_cast<sz>(k)];
        }
        float mx = sc[0], se = 0.0f;
        for (int k = 1; k < n_src; ++k) {
            mx = std::max(mx, sc[static_cast<sz>(k)]);
        }
        for (int k = 0; k < n_src; ++k) {
            sc[static_cast<sz>(k)] = std::exp(sc[static_cast<sz>(k)] - mx);
            se += sc[static_cast<sz>(k)];
        }
        for (int k = 0; k < n_src; ++k) {
            alpha_out[static_cast<sz>(r) * 5U + static_cast<sz>(k)] = sc[static_cast<sz>(k)] / se;
            rinv_out[static_cast<sz>(r) * 5U + static_cast<sz>(k)] = ri[static_cast<sz>(k)];
        }
        std::array<float, kW> h{};
        float sum = 0.0f, vs = 0.0f;
        for (sz c = 0U; c < kW; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < n_src; ++k) {
                acc += alpha_out[static_cast<sz>(r) * 5U + static_cast<sz>(k)] *
                    srcs[static_cast<sz>(k)][base + c];
            }
            h[c] = __bfloat162float(__float2bfloat16_rn(acc));
            sum += h[c];
        }
        const float m = sum / 512.0f;
        for (sz c = 0U; c < kW; ++c) {
            vs += (h[c] - m) * (h[c] - m);
        }
        mean_out[static_cast<sz>(r)] = m;
        rstd_out[static_cast<sz>(r)] = 1.0f / std::sqrt(vs / 512.0f + 1e-5f);
    }
}

vf decode_fp8_e5m2(const std::vector<u8>& v) {
    vf o(v.size());
    for (sz i = 0U; i < v.size(); ++i) {
        __nv_fp8_e5m2 x{};
        x.__x = v[i];
        o[i] = static_cast<float>(x);
    }
    return o;
}

void check_vec(const vf& got, const vf& ref, double min_cos, double max_rel_l2, const char* tag) {
    ASSERT_EQ(got.size(), ref.size()) << tag;
    double dot = 0.0, ng = 0.0, nr = 0.0, esq = 0.0;
    for (sz i = 0U; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        ASSERT_TRUE(std::isfinite(g) && std::isfinite(r)) << tag << " idx=" << i;
        dot += g * r;
        ng += g * g;
        nr += r * r;
        esq += (g - r) * (g - r);
    }
    const double den = std::sqrt(ng) * std::sqrt(nr);
    const double cos_sim = (den > 0.0) ? (dot / den) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0);
    EXPECT_GT(cos_sim, min_cos) << tag;
    EXPECT_LT((nr > 0.0) ? std::sqrt(esq / nr) : std::sqrt(esq), max_rel_l2) << tag;
}

void run_wave6_7layer_parity(bool correlated) {
    constexpr int kM = 512, kW = 512, kHeads = 8;
    constexpr int kSeqN[7] = {5, 5, 4, 4, 3, 3, 2};
    const sz mw = static_cast<sz>(kM) * static_cast<sz>(kW);
    std::mt19937_64 rng(correlated ? 0x6B02ULL : 0x6B01ULL);

    vf h_base = make_rand(rng, mw, -1.0f, 1.0f);
    std::array<vf, 5> h_b_q;
    std::array<vf, 3> h_p_q;
    std::array<Buf<Bf16>, 5> d_b;
    std::array<Buf<Bf16>, 3> d_p;
    for (sz k = 0U; k < 5U; ++k) {
        vf s = make_rand(rng, mw, -1.0f, 1.0f);
        if (correlated) {
            for (sz i = 0U; i < mw; ++i) {
                s[i] = h_base[i] + 0.1f * s[i];
            }
        }
        auto sb = to_bf16(s);
        h_b_q[k] = from_bf16(sb);
        d_b[k] = Buf<Bf16>(sb);
    }
    for (sz p = 0U; p < 3U; ++p) {
        vf s = make_rand(rng, mw, -1.0f, 1.0f);
        if (correlated) {
            for (sz i = 0U; i < mw; ++i) {
                s[i] = h_base[i] + 0.1f * s[i];
            }
        }
        auto sb = to_bf16(s);
        h_p_q[p] = from_bf16(sb);
        d_p[p] = Buf<Bf16>(sb);
    }

    Buf<Bf16> d_wg(to_bf16(make_rand(rng, static_cast<sz>(kHeads * kW), -0.2f, 0.2f)));
    Buf<float> d_invs(vf{16.0f});
    std::array<Buf<Bf16>, 7> d_dy, d_dr, d_q, d_g;
    std::array<Buf<float>, 7> d_a, d_r, d_m, d_rs, d_dz;
    for (sz s = 0U; s < 7U; ++s) {
        d_dy[s] = Buf<Bf16>(to_bf16(make_rand(rng, mw, -0.4f, 0.4f)));
        d_dr[s] = Buf<Bf16>(to_bf16(make_rand(rng, mw, -0.4f, 0.4f)));
        auto qb = to_bf16(make_rand(rng, kW, -0.5f, 0.5f));
        vf h_qq = from_bf16(qb);
        d_q[s] = Buf<Bf16>(qb);
        d_g[s] = Buf<Bf16>(to_bf16(make_rand(rng, kW, 0.9f, 1.1f)));
        d_dz[s] = Buf<float>(make_rand(rng, static_cast<sz>(kM * kHeads), -0.3f, 0.3f));
        const int n_src = kSeqN[s];
        std::array<vf, 5> srcs{};
        for (int k = 0; k < n_src; ++k) {
            srcs[static_cast<sz>(k)] = h_b_q[static_cast<sz>(k)];
        }
        if (s == 1U || s == 3U || s == 5U) {
            srcs[static_cast<sz>(n_src - 1)] = h_p_q[(s - 1U) / 2U];
        }
        vf ha, hr, hm, hrs;
        synth_attnres_fwd_host(srcs, n_src, h_qq, kM, ha, hr, hm, hrs);
        d_a[s] = Buf<float>(ha);
        d_r[s] = Buf<float>(hr);
        d_m[s] = Buf<float>(hm);
        d_rs[s] = Buf<float>(hrs);
    }

    auto alloc_outs = [&](std::array<Buf<Bf16>, 5>& db,
                          std::array<Buf<float>, 7>& dq,
                          std::array<Buf<float>, 7>& dg,
                          std::array<Buf<float>, 7>& dbeta,
                          std::array<Buf<float>, 7>& bg,
                          std::array<Buf<u8>, 7>& fp8,
                          std::array<Buf<u32>, 7>& am) {
        for (sz k = 0U; k < 5U; ++k) {
            db[k] = Buf<Bf16>(mw);
        }
        for (sz s = 0U; s < 7U; ++s) {
            dq[s] = Buf<float>(kW);
            dg[s] = Buf<float>(kW);
            dbeta[s] = Buf<float>(kW);
            bg[s] = Buf<float>(kW);
            fp8[s] = Buf<u8>(mw);
            am[s] = Buf<u32>(1U);
        }
    };

    std::array<Buf<Bf16>, 5> ref_db, opt_db;
    std::array<Buf<float>, 7> ref_dq, ref_dg, ref_dbeta, ref_bg, opt_dq, opt_dg, opt_dbeta, opt_bg;
    std::array<Buf<u8>, 7> ref_fp8, opt_fp8;
    std::array<Buf<u32>, 7> ref_am, opt_am;
    alloc_outs(ref_db, ref_dq, ref_dg, ref_dbeta, ref_bg, ref_fp8, ref_am);
    alloc_outs(opt_db, opt_dq, opt_dg, opt_dbeta, opt_bg, opt_fp8, opt_am);
    auto init_common = [&](auto& p, sz s, bool need_p) {
        const int n_src = kSeqN[s];
        const bool is_final = (s == 0U), is_odd = (s == 1U || s == 3U || s == 5U);
        p.dy_ln = d_dy[s];
        p.d_res_in = is_final ? nullptr : static_cast<const Bf16*>(d_dr[s]);
        p.ln_gamma = d_g[s];
        p.ln_mean = d_m[s];
        p.ln_rstd = d_rs[s];
        p.gate_dz = is_final ? nullptr : static_cast<const float*>(d_dz[s]);
        p.w_gate = is_final ? nullptr : static_cast<const Bf16*>(d_wg);
        p.heads = is_final ? 0 : kHeads;
        p.num_sources = n_src;
        for (int k = 0; k < n_src; ++k) {
            p.sources.ptr[k] = d_b[static_cast<sz>(k)];
        }
        if (need_p && is_odd) {
            p.sources.ptr[n_src - 1] = d_p[(s - 1U) / 2U];
        }
        p.query = d_q[s];
        p.alpha = d_a[s];
        p.rms_inv = d_r[s];
        p.next_d_inv_scale = d_invs;
        p.rows = kM;
    };

    for (sz s = 0U; s < 7U; ++s) {
        LnBwdAttnResBwdG4Params p{};
        init_common(p, s, true);
        p.d_ln_gamma_f32 = ref_dg[s];
        p.d_ln_beta_f32 = ref_dbeta[s];
        for (int k = 0; k < p.num_sources; ++k) {
            p.d_sources_bf16.ptr[k] = ref_db[static_cast<sz>(k)];
        }
        p.d_query_f32 = ref_dq[s];
        p.overwrite = (s == 0U);
        p.next_fp8_e5m2 = ref_fp8[s];
        p.next_bgrad_f32 = ref_bg[s];
        p.next_d_amax_cur = ref_am[s];
        ASSERT_TRUE(launch_ln_bwd_attnres_bwd_w512_g4(p, nullptr));
    }

    std::array<Buf<Bf16>, 4> dh;
    std::array<Buf<float>, 4> dr, dc;
    for (sz i = 0U; i < 4U; ++i) {
        dh[i] = Buf<Bf16>(mw);
        dr[i] = Buf<float>(static_cast<sz>(kM) * 4U);
        dc[i] = Buf<float>(static_cast<sz>(kM) * 4U);
    }
    const int def_slot[7] = {0, 1, 2, 3, -1, 1, -1};
    for (sz s = 0U; s < 7U; ++s) {
        const int n_src = kSeqN[s];
        if (s == 4U || s == 6U) {
            AttnResBwdFlushG4Params p{};
            init_common(p, s, false);
            p.d_ln_gamma_f32 = opt_dg[s];
            p.d_ln_beta_f32 = opt_dbeta[s];
            for (int k = 0; k < n_src; ++k) {
                p.d_sources_bf16.ptr[k] = opt_db[static_cast<sz>(k)];
            }
            p.d_query_f32 = opt_dq[s];
            p.next_fp8_e5m2 = opt_fp8[s];
            p.next_bgrad_f32 = opt_bg[s];
            p.next_d_amax_cur = opt_am[s];
            p.def_cnt = (s == 4U) ? 4 : 1;
            p.overwrite = (s == 4U);
            for (int d = 0; d < p.def_cnt; ++d) {
                const sz idx = (s == 4U) ? static_cast<sz>(d) : 1U;
                const sz src_s = (s == 4U) ? static_cast<sz>(d) : 5U;
                p.def_dh[d] = dh[idx];
                p.def_query[d] = d_q[src_s];
                p.def_alpha[d] = d_a[src_s];
                p.def_dr[d] = dr[idx];
                p.def_c[d] = dc[idx];
            }
            ASSERT_TRUE(launch_ln_bwd_attnres_bwd_flush_w512_g4(p, nullptr));
        } else {
            AttnResBwdDeferG4Params p{};
            init_common(p, s, true);
            p.d_ln_gamma_f32 = opt_dg[s];
            p.d_ln_beta_f32 = opt_dbeta[s];
            const sz slot = static_cast<sz>(def_slot[s]);
            p.d_h_out = dh[slot];
            p.d_dr_out = dr[slot];
            p.d_c_out = dc[slot];
            p.d_top_out = opt_db[static_cast<sz>(n_src - 1)];
            p.overwrite_top = (s == 0U || s == 2U);
            if (s == 2U) {
                p.ext_top_cnt = 2;
                for (int d = 0; d < 2; ++d) {
                    const sz ds = static_cast<sz>(d);
                    p.ext_dh[d] = dh[ds];
                    p.ext_query[d] = d_q[ds];
                    p.ext_alpha[d] = d_a[ds];
                    p.ext_dr[d] = dr[ds];
                    p.ext_c[d] = dc[ds];
                }
            }
            p.d_query_f32 = opt_dq[s];
            p.next_fp8_e5m2 = opt_fp8[s];
            p.next_bgrad_f32 = opt_bg[s];
            p.next_d_amax_cur = opt_am[s];
            ASSERT_TRUE(launch_ln_bwd_attnres_bwd_defer_w512_g4(p, nullptr));
        }
    }
    cuda_check(cudaDeviceSynchronize(), "wave6 kernel parity sync");

    for (sz k = 0U; k < 5U; ++k) {
        check_vec(from_bf16(opt_db[k].get()), from_bf16(ref_db[k].get()), 0.99999, 1e-2, "d_b");
    }
    for (sz s = 0U; s < 7U; ++s) {
        check_vec(opt_dq[s].get(), ref_dq[s].get(), 0.9999999, 1e-5, "d_q");
        check_vec(opt_dg[s].get(), ref_dg[s].get(), 0.9999999, 1e-5, "d_ln_gamma");
        check_vec(opt_dbeta[s].get(), ref_dbeta[s].get(), 0.9999999, 1e-5, "d_ln_beta");
        // Layers s=0..1 match BF16 rounding on b_4; s>=2 eliminate 2-4 intermediate BF16 roundings on b_3..1.
        const double bg_cos = (s < 2U) ? 0.999999 : 0.99999;
        const double bg_l2 = (s < 2U) ? 1e-4 : 5e-3;
        check_vec(opt_bg[s].get(), ref_bg[s].get(), bg_cos, bg_l2, "next_bgrad");
        check_vec(
            decode_fp8_e5m2(opt_fp8[s].get()),
            decode_fp8_e5m2(ref_fp8[s].get()),
            0.9995,
            2e-2,
            "fp8"
        );
        const u32 r_u = ref_am[s].get()[0], g_u = opt_am[s].get()[0];
        float rf = 0.0f, gf = 0.0f;
        std::memcpy(&rf, &r_u, 4);
        std::memcpy(&gf, &g_u, 4);
        EXPECT_NEAR(gf, rf, std::max(0.1f, rf * 0.02f)) << "amax s=" << s;
    }
}

TEST(G4Wave6, ExactDeferredAttnRes7LayerUncorrelatedAndCorrelatedParity) {
    run_wave6_7layer_parity(false);
    run_wave6_7layer_parity(true);
}

TEST(G4Wave6, TrainerV7FullStepWave6G4ParityAndGraphCapture) {
    const ModelConfig cfg{512, 8, 8, 1408, ScorerKind::Edit, 4, true, true};
    constexpr int kB = 16, kLc = 8, kN = kB * kLc, kCap = 256;
    constexpr sz kBu = static_cast<sz>(kB), kNu = static_cast<sz>(kN);
    std::mt19937_64 rng(0x6C06ULL);
    const vf h_tokf =
        make_rand(rng, kBu * static_cast<sz>(kTokenCount * kTokenWidth), -0.35f, 0.35f);
    std::vector<Bf16> h_tokb = to_bf16(h_tokf);
    std::vector<i8> h_desc(kNu * static_cast<sz>(kActionWidth), -1);
    for (int r = 0; r < kN; ++r) {
        h_desc[static_cast<sz>(r) * static_cast<sz>(kActionWidth) + 1U] = static_cast<i8>(r % 13);
        h_desc[static_cast<sz>(r) * static_cast<sz>(kActionWidth) + 3U] =
            static_cast<i8>(r % kTileFaces);
    }
    std::vector<u32> h_off(kBu), h_perm(kBu * 2U);
    std::vector<u8> h_lc(kBu, static_cast<u8>(kLc)), h_ch(kBu),
        h_lc2(kBu * 2U, static_cast<u8>(kLc));
    std::vector<__half> h_anc(kNu, __float2half_rn(-2.0f));
    vf h_tgt(kBu, 0.5f), h_olp(kBu, -1.5f), h_ov(kBu, 0.1f), h_adv(kBu, 0.25f), h_one(kBu, 1.0f);
    for (int b = 0; b < kB; ++b) {
        h_off[static_cast<sz>(b)] = static_cast<u32>(b * kLc);
        h_ch[static_cast<sz>(b)] = static_cast<u8>(b % kLc);
        h_perm[static_cast<sz>(b)] = static_cast<u32>(b);
        h_perm[static_cast<sz>(kB + b)] = static_cast<u32>(b);
    }
    Buf<Bf16> d_tb(h_tokb);
    Buf<i8> d_desc(h_desc);
    Buf<u32> d_off(h_off);
    Buf<u8> d_lc(h_lc), d_ch(h_ch);
    Buf<float> d_tgt(h_tgt), d_olp(h_olp), d_ov(h_ov), d_adv(h_adv), d_one(h_one);
    Buf<__half> d_anc(h_anc);

    PolicyParams params(cfg);
    init_policy_seeded(params, 0x6C44ULL);
    const vf qi = make_rand(rng, static_cast<sz>((cfg.depth + 1) * cfg.width), -0.02f, 0.02f);
    cpy(params.fp32(params.ids().attn_res_q), qi.data(), qi.size() * 4U, cudaMemcpyHostToDevice);
    params.sync_bf16_and_derived();

    PolicyOptimState optim(params);
    PolicyTrainWorkspace ws_w6(cfg, kB, kCap, true, true);
    PolicyTrainer tr(32U * 1024U * 1024U, true);
    tr.prepare_bf16(cfg, kB, kN, nullptr, false);
    const PpoConfig ppo{0.2f, 0.5f, 0.01f};
    const bool is_g4 = query_device_profile().is_g4;
    if (!is_g4) {
        EXPECT_EQ(ws_w6.attnres_g4_dh_final, nullptr);
    } else {
        EXPECT_NE(ws_w6.attnres_g4_dh_final, nullptr);
        PolicyTrainWorkspace ws_base(cfg, kB, kCap, true, true);
        ws_base.attnres_g4_dh_final = nullptr;
        auto run_one_step = [&](PolicyTrainWorkspace& ws) {
            tr.forward_backward_bf16(
                params,
                optim,
                ws,
                d_tb,
                d_desc,
                d_off,
                d_lc,
                d_ch,
                d_tgt,
                d_olp,
                d_ov,
                kB,
                kN,
                ppo,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                true,
                nullptr
            );
        };
        auto read_grads = [&]() {
            cuda_check(cudaDeviceSynchronize(), "wave6 trainer step sync");
            vf g(params.padded_numel());
            cpy(g.data(), optim.grad_base(), g.size() * 4U, cudaMemcpyDeviceToHost);
            return g;
        };
        auto run_and_get = [&](PolicyTrainWorkspace& ws) {
            launch_fp8_init_delayed_scales(ws.fp8_scales, nullptr);
            for (int w = 0; w < 3; ++w) {
                run_one_step(ws);
            }
            const u32 freeze = 1U;
            cpy(ws.fp8_scales.freeze_flag, &freeze, sizeof(u32), cudaMemcpyHostToDevice);
            run_one_step(ws);
            return read_grads();
        };
        const vf g_base = run_and_get(ws_base);
        const sz nsl = static_cast<sz>(ws_base.fp8_scales.total_slots);
        vf s_base(nsl);
        cpy(s_base.data(), ws_base.fp8_scales.scale, nsl * sizeof(float), cudaMemcpyDeviceToHost);

        // Shared-scale apples-to-apples parity under identical frozen E4M3/E5M2 delayed scales.
        launch_fp8_init_delayed_scales(ws_w6.fp8_scales, nullptr);
        cpy(ws_w6.fp8_scales.scale,
            ws_base.fp8_scales.scale,
            nsl * sizeof(float),
            cudaMemcpyDeviceToDevice);
        cpy(ws_w6.fp8_scales.inv_scale,
            ws_base.fp8_scales.inv_scale,
            nsl * sizeof(float),
            cudaMemcpyDeviceToDevice);
        const u32 freeze_w6 = 1U;
        cpy(ws_w6.fp8_scales.freeze_flag, &freeze_w6, sizeof(u32), cudaMemcpyHostToDevice);
        run_one_step(ws_w6);
        const vf g_w6_shared = read_grads();
        check_vec(g_w6_shared, g_base, 0.9999, 1e-2, "v7_w6_all_grads_shared_scales");

        // Independent delayed-scale warmup exercises ws_w6 amax_cur tracking end-to-end.
        const vf g_w6 = run_and_get(ws_w6);
        vf s_w6(nsl);
        cpy(s_w6.data(), ws_w6.fp8_scales.scale, nsl * sizeof(float), cudaMemcpyDeviceToHost);
        for (sz i = 0U; i < nsl; ++i) {
            ASSERT_TRUE(std::isfinite(s_w6[i]) && s_w6[i] > 0.0f) << "scale slot=" << i;
            EXPECT_NEAR(s_w6[i], s_base[i], std::max(1e-7f, s_base[i] * 0.12f))
                << "scale slot=" << i;
        }
        check_vec(g_w6, g_base, 0.9999, 1.5e-2, "v7_w6_all_grads");
    }

    GraphedMinibatchTrainer mb(cfg, kB, kCap, true);
    const auto* tp = reinterpret_cast<const u16*>(static_cast<const Bf16*>(d_tb));
    const ArchiveGatherSrc
        arch{tp, {}, d_desc, d_off, d_lc, d_ch, d_tgt, d_olp, d_ov, d_adv, d_one, d_one, d_anc};
    const OptimizerConfig opt{1e-4f, 0.9f, 0.999f, 1e-8f, 0.01f};
    const auto stats = mb.run_epoch_bf16(
        params,
        optim,
        tr,
        arch,
        h_perm.data(),
        kB * 2,
        ppo,
        opt,
        nullptr,
        h_lc2.data(),
        false
    );
    EXPECT_EQ(stats.minibatches, 2);
    EXPECT_EQ(stats.nonfinite_skips, 0U);
    EXPECT_EQ(stats.opt_step, 2U);
    EXPECT_TRUE(std::isfinite(stats.policy_loss) && std::isfinite(stats.value_loss));
    EXPECT_TRUE(std::isfinite(stats.grad_norm_mean) && stats.grad_norm_mean > 0.0);
}

}  // namespace
