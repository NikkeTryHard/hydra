#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace {

using hydra3::cuda_check;
using hydra3::GpuArena;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
using u8 = std::uint8_t;
using i8 = std::int8_t;
using u32 = std::uint32_t;
using Vf = std::vector<float>;
using Rng = std::mt19937_64;

std::size_t sz(int n) noexcept {
    return static_cast<std::size_t>(n);
}

void sync_gpu() {
    cuda_check(cudaDeviceSynchronize(), "v71_fp32 sync");
}

template <typename T>
void h2d(T* dst, const std::vector<T>& s) {
    if (!s.empty()) {
        cuda_check(cudaMemcpy(dst, s.data(), s.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    }
}

template <typename T>
std::vector<T> d2h(const T* s, std::size_t n) {
    std::vector<T> out(n);
    if (n > 0U) {
        cuda_check(cudaMemcpy(out.data(), s, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    }
    return out;
}

template <typename T>
struct DevVec {
    GpuArena buf;
    std::size_t n = 0U;

    explicit DevVec(std::size_t cnt) : buf(cnt * sizeof(T)), n(cnt) {
        buf.zero_async(nullptr);
    }

    explicit DevVec(const std::vector<T>& h) : buf(h.size() * sizeof(T)), n(h.size()) {
        h2d(buf.at<T>(0U), h);
    }

    operator T*() const noexcept {
        return buf.at<T>(0U);
    }
};

using Df = DevVec<float>;

Vf make_rand(Rng& rng, std::size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    Vf out(n);
    for (float& x : out) {
        x = dist(rng);
    }
    return out;
}

V71BackwardGrads make_grads(const float* dl, const float* dv, bool z = false) noexcept {
    return {dl, dv, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false, z};
}

struct HostBatch {
    int batch = 0, total_cands = 0, cand_cap = 0;
    Vf tokens;
    std::vector<i8> desc_i8;
    std::vector<u32> offsets;
    std::vector<u8> lc;
};

HostBatch make_batch(int batch, int tw, int pad, Rng& rng) {
    HostBatch hb{};
    hb.batch = batch;
    hb.offsets.resize(sz(batch));
    hb.lc.resize(sz(batch));
    int tot = 0;
    for (int b = 0; b < batch; ++b) {
        hb.offsets[sz(b)] = static_cast<u32>(tot);
        hb.lc[sz(b)] = static_cast<u8>(3 + (b % 5));
        tot += static_cast<int>(hb.lc[sz(b)]);
    }
    hb.total_cands = tot;
    hb.cand_cap = tot + pad;
    hb.tokens = make_rand(rng, sz(batch * kTokenCount * tw), -0.35F, 0.35F);
    for (int b = 0; b < batch; ++b) {
        for (int t = 0; t < kTileFaces; ++t) {
            const std::size_t base = sz((b * kTokenCount + t) * tw);
            const int own = (b + t) % 5;
            hb.tokens[base] = static_cast<float>(own);
            hb.tokens[base + 1U] = (own > 0 && ((b + t) & 1) != 0) ? 1.0F : 0.0F;
        }
    }
    hb.desc_i8.assign(sz(hb.cand_cap * kActionWidth), static_cast<i8>(-1));
    for (int r = 0; r < tot; ++r) {
        i8* d = hb.desc_i8.data() + sz(r * kActionWidth);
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
    return hb;
}

struct GpuBatch {
    Df tok;
    DevVec<i8> desc;
    DevVec<u32> off;
    DevVec<u8> lc;
    V71ForwardInputs in{};

    explicit GpuBatch(const HostBatch& hb)
        : tok(hb.tokens), desc(hb.desc_i8), off(hb.offsets), lc(hb.lc) {
        in = {tok, desc, off, lc, nullptr, hb.batch, hb.total_cands, hb.cand_cap};
    }
};

float max_abs_diff(const Vf& a, const Vf& b) {
    EXPECT_EQ(a.size(), b.size());
    float mx = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]));
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

double cosine_sim(const Vf& a, const Vf& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]), vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1.0e-30);
}

std::pair<double, double> policy_kl_and_tv(
    const Vf& la,
    const Vf& lb,
    const std::vector<u32>& offsets,
    const std::vector<u8>& lc
) {
    double kl_sum = 0.0, max_tv = 0.0;
    for (std::size_t b = 0; b < lc.size(); ++b) {
        const std::size_t off = offsets[b], cnt = lc[b];
        double mxa = -1.0e300, mxb = -1.0e300, sea = 0.0, seb = 0.0, tv = 0.0;
        for (std::size_t k = 0; k < cnt; ++k) {
            mxa = std::max(mxa, static_cast<double>(la[off + k]));
            mxb = std::max(mxb, static_cast<double>(lb[off + k]));
        }
        for (std::size_t k = 0; k < cnt; ++k) {
            sea += std::exp(static_cast<double>(la[off + k]) - mxa);
            seb += std::exp(static_cast<double>(lb[off + k]) - mxb);
        }
        const double lsea = mxa + std::log(sea), lseb = mxb + std::log(seb);
        for (std::size_t k = 0; k < cnt; ++k) {
            const double lpa = static_cast<double>(la[off + k]) - lsea;
            const double lpb = static_cast<double>(lb[off + k]) - lseb;
            const double pa = std::exp(lpa);
            tv += 0.5 * std::fabs(pa - std::exp(lpb));
            kl_sum += pa * (lpa - lpb);
        }
        max_tv = std::max(max_tv, tv);
    }
    return {kl_sum / static_cast<double>(lc.size()), max_tv};
}

void check_runner_vs_trainer(const V71ModelConfig& cfg, PrecisionMode m, int B, std::uint64_t s) {
    Rng rng(s);
    const HostBatch hb = make_batch(B, cfg.token_width, 6, rng);
    const GpuBatch gb(hb);
    V71PolicyParams params(cfg, m);
    params.init_seeded(s, nullptr);
    const int qid = params.ids().attnres_q;
    h2d(params.f32_ptr(qid), make_rand(rng, params.specs()[sz(qid)].numel, -0.25F, 0.25F));
    if (m == PrecisionMode::Bf16Sr) {
        params.sync_bf16_from_f32(true, s ^ 0xA5A5A5A5ULL, 1U, nullptr);
    }
    V71ForwardWorkspace fws(cfg, hb.batch, hb.cand_cap, m);
    V71TrainWorkspace tws(cfg, hb.batch, hb.cand_cap, m);
    Df r_log_d(sz(hb.cand_cap)), r_v4_d(sz(hb.batch * 4));
    V71PolicyRunner runner;
    V71PolicyTrainer trainer;
    runner.forward(params, fws, gb.in, {r_log_d, r_v4_d, nullptr, nullptr}, nullptr);
    trainer.forward(params, tws, gb.in, nullptr);
    sync_gpu();
    const Vf rl = d2h<float>(r_log_d, r_log_d.n), tl = d2h(tws.logits, sz(hb.cand_cap));
    const Vf rv = d2h<float>(r_v4_d, r_v4_d.n), tv4 = d2h(tws.value_4c, sz(hb.batch * 4));
    EXPECT_EQ(max_abs_diff(rl, tl), 0.0F) << precision_mode_name(m);
    EXPECT_EQ(max_abs_diff(rv, tv4), 0.0F) << precision_mode_name(m);
    const auto [kl, tv] = policy_kl_and_tv(rl, tl, hb.offsets, hb.lc);
    EXPECT_DOUBLE_EQ(kl, 0.0) << precision_mode_name(m);
    EXPECT_DOUBLE_EQ(tv, 0.0) << precision_mode_name(m);
}

TEST(V71Fp32, RunnerMatchesTrainerBitExactAllPrecisions) {
    const V71ModelConfig tiny = V71ModelConfig::v71_tiny_test();
    V71ModelConfig wide{};
    wide.depth = 2;
    for (const PrecisionMode m :
         {PrecisionMode::Fp32, PrecisionMode::Tf32, PrecisionMode::Bf16Sr}) {
        check_runner_vs_trainer(tiny, m, 4, 1001ULL + static_cast<std::uint64_t>(m));
        check_runner_vs_trainer(wide, m, 2, 2001ULL + static_cast<std::uint64_t>(m));
    }
}

TEST(V71Fp32, Bf16ArenaZeroBytesInFp32AndTf32) {
    const V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    for (const PrecisionMode m : {PrecisionMode::Fp32, PrecisionMode::Tf32}) {
        const V71PolicyParams p(cfg, m);
        const V71ForwardWorkspace fw(cfg, 4, 32, m);
        const V71TrainWorkspace tw(cfg, 4, 32, m);
        EXPECT_EQ(p.bf16_arena_bytes(), 0U);
        EXPECT_EQ(fw.bf16_arena_bytes(), 0U);
        EXPECT_EQ(tw.bf16_arena_bytes(), 0U);
        EXPECT_EQ(p.bf16_base(), nullptr);
        EXPECT_EQ(fw.bf16_act_a, nullptr);
        EXPECT_EQ(tw.bf16_a, nullptr);
    }
    const V71PolicyParams bp(cfg, PrecisionMode::Bf16Sr);
    const V71ForwardWorkspace bfw(cfg, 4, 32, PrecisionMode::Bf16Sr);
    const V71TrainWorkspace btw(cfg, 4, 32, PrecisionMode::Bf16Sr);
    EXPECT_GT(bp.bf16_arena_bytes(), 0U);
    EXPECT_GT(bfw.bf16_arena_bytes(), 0U);
    EXPECT_GT(btw.bf16_arena_bytes(), 0U);
}

TEST(V71Fp32, Fp32VsTf32VsBf16SrParity) {
    Rng rng(303ULL);
    const V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    const HostBatch hb = make_batch(6, cfg.token_width, 4, rng);
    const GpuBatch gb(hb);
    V71PolicyParams p32(cfg, PrecisionMode::Fp32), pt32(cfg, PrecisionMode::Tf32);
    V71PolicyParams pbf(cfg, PrecisionMode::Bf16Sr);
    p32.init_seeded(303ULL, nullptr);
    Vf wh;
    p32.copy_f32_to_host(wh, nullptr);
    pt32.copy_f32_from_host(wh, nullptr);
    pbf.copy_f32_from_host(wh, nullptr);
    pbf.sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
    Vf hdl = make_rand(rng, sz(hb.cand_cap), -0.25F, 0.25F);
    std::fill(hdl.begin() + hb.total_cands, hdl.end(), 0.0F);
    Df dlog(hdl), dv4(make_rand(rng, sz(hb.batch * 4), -0.25F, 0.25F));
    Df dvhl(make_rand(rng, sz(hb.batch * 21), -0.2F, 0.2F));
    Df db1(make_rand(rng, sz(hb.batch * 34 * 4), -0.15F, 0.15F));
    V71BackwardGrads gr{dlog, dv4, dvhl, db1, nullptr, nullptr, nullptr, nullptr, false, true};
    V71PolicyTrainer tr;
    auto run = [&](const V71PolicyParams& p) {
        V71TrainWorkspace ws(cfg, hb.batch, hb.cand_cap, p.precision());
        V71OptimState opt(p);
        tr.forward(p, ws, gb.in, nullptr);
        tr.backward(p, ws, opt, gb.in, gr, nullptr);
        sync_gpu();
        Vf lo = d2h(ws.logits, sz(hb.cand_cap)), go = d2h(opt.grad_base(), p.total_numel());
        return std::make_pair(std::move(lo), std::move(go));
    };
    const auto [l32, g32] = run(p32);
    const auto [lt32, gt32] = run(pt32);
    const auto [lbf, gbf] = run(pbf);
    EXPECT_LT(policy_kl_and_tv(l32, lt32, hb.offsets, hb.lc).second, 2.0e-3);
    EXPECT_GT(cosine_sim(g32, gt32), 0.9995);
    EXPECT_LT(policy_kl_and_tv(l32, lbf, hb.offsets, hb.lc).second, 1.5e-2);
    EXPECT_GT(cosine_sim(g32, gbf), 0.99);
}

TEST(V71Fp32, GradAccumInvariance) {
    Rng rng(404ULL);
    const V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    constexpr int kB = 16, kAcc = 4, kMb = kB / kAcc;
    const HostBatch full = make_batch(kB, cfg.token_width, 0, rng);
    const Vf rdl = make_rand(rng, sz(full.total_cands), -0.5F, 0.5F);
    const Vf rdv = make_rand(rng, sz(kB * 4), -0.5F, 0.5F);
    V71PolicyParams ps(cfg, PrecisionMode::Fp32), pa(cfg, PrecisionMode::Fp32);
    ps.init_seeded(404ULL, nullptr);
    Vf w0, ws_h, wa_h;
    ps.copy_f32_to_host(w0, nullptr);
    pa.copy_f32_from_host(w0, nullptr);
    V71OptimConfig oc{};
    oc.lr_enc = oc.lr_scorer = oc.lr_critic = 1.0e-3F;
    oc.eps = 1.0e-4F;  // Avoid 1e8 amplification of 1e-9 FP32 GEMM noise at |g|~1e-9 on step 1.
    auto scl = [](const Vf& s, std::size_t o, std::size_t c, float d) {
        Vf out(c);
        for (std::size_t i = 0; i < c; ++i) {
            out[i] = s[o + i] / d;
        }
        return out;
    };
    Vf gs_h;
    float single_grad_norm = 0.0F;
    V71PolicyTrainer tr;
    {
        const GpuBatch gb(full);
        Df dl(scl(rdl, 0U, rdl.size(), static_cast<float>(kB)));
        Df dv(scl(rdv, 0U, rdv.size(), static_cast<float>(kB)));
        V71TrainWorkspace ws(cfg, kB, full.cand_cap, PrecisionMode::Fp32);
        V71OptimState opt(ps);
        V71GraphedMinibatchTrainer loop(tr, ws, opt);
        const auto st = loop.run_microbatch(ps, gb.in, make_grads(dl, dv), oc, 0, false);
        EXPECT_TRUE(st.stepped);
        EXPECT_EQ(st.opt_step, 1U);
        single_grad_norm = st.grad_norm;
        gs_h = d2h(opt.grad_base(), ps.total_numel());
    }
    oc.grad_accum = kAcc;
    V71TrainWorkspace wsa(cfg, kMb, full.cand_cap, PrecisionMode::Fp32);
    V71OptimState opta(pa);
    V71GraphedMinibatchTrainer loopa(tr, wsa, opta);
    const std::size_t ts = sz(kTokenCount * cfg.token_width);
    const auto tb = full.tokens.begin();
    const auto db = full.desc_i8.begin();
    float acc_grad_norm = 0.0F;
    for (int m = 0; m < kAcc; ++m) {
        const int b0 = m * kMb;
        const std::size_t c0 = full.offsets[sz(b0)];
        HostBatch mb{kMb, 0, 0, {}, {}, std::vector<u32>(sz(kMb)), std::vector<u8>(sz(kMb))};
        int mc = 0;
        for (int j = 0; j < kMb; ++j) {
            mb.offsets[sz(j)] = static_cast<u32>(mc);
            mb.lc[sz(j)] = full.lc[sz(b0 + j)];
            mc += static_cast<int>(mb.lc[sz(j)]);
        }
        mb.total_cands = mb.cand_cap = mc;
        mb.tokens.assign(
            tb + static_cast<std::ptrdiff_t>(sz(b0) * ts),
            tb + static_cast<std::ptrdiff_t>(sz(b0 + kMb) * ts)
        );
        mb.desc_i8.assign(
            db + static_cast<std::ptrdiff_t>(c0 * sz(kActionWidth)),
            db + static_cast<std::ptrdiff_t>((c0 + sz(mc)) * sz(kActionWidth))
        );
        const GpuBatch gb(mb);
        Df dl(scl(rdl, c0, sz(mc), static_cast<float>(kMb)));
        Df dv(scl(rdv, sz(b0 * 4), sz(kMb * 4), static_cast<float>(kMb)));
        const auto sta = loopa.run_microbatch(pa, gb.in, make_grads(dl, dv), oc, m, false);
        EXPECT_EQ(sta.stepped, m == kAcc - 1);
        if (sta.stepped) {
            acc_grad_norm = sta.grad_norm;
        }
    }
    sync_gpu();
    Vf ga_h = d2h(opta.grad_base(), pa.total_numel());
    // On Hopper, finalize_accumulated_step fuses 1/grad_accum into step_cfg.grad_scale inside
    // grad_norm_sq and the optimizer step rather than rewriting grad_base() in-place.
    if (hydra3::query_device_profile().is_h100) {
        for (float& g : ga_h) {
            g /= static_cast<float>(kAcc);
        }
    }
    ps.copy_f32_to_host(ws_h, nullptr);
    pa.copy_f32_to_host(wa_h, nullptr);
    EXPECT_NEAR(single_grad_norm, acc_grad_norm, 1.0e-5F);
    EXPECT_LT(max_abs_diff(gs_h, ga_h), 1.0e-5F);
    EXPECT_GT(max_abs_diff(ws_h, w0), 1.0e-5F);
    EXPECT_LT(max_abs_diff(ws_h, wa_h), 1.0e-5F);
}

TEST(V71Fp32, PaddingInvariance) {
    Rng rng(505ULL);
    const V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    HostBatch clean = make_batch(4, cfg.token_width, 10, rng), dirty = clean;
    for (int r = dirty.total_cands; r < dirty.cand_cap; ++r) {
        for (int k = 0; k < kActionWidth; ++k) {
            dirty.desc_i8[sz(r * kActionWidth + k)] = static_cast<i8>((k & 1) ? -127 : 127);
        }
    }
    Vf dlc = make_rand(rng, sz(clean.cand_cap), -0.4F, 0.4F);
    std::fill(dlc.begin() + clean.total_cands, dlc.end(), 0.0F);
    Vf dld = dlc;
    for (int r = dirty.total_cands; r < dirty.cand_cap; ++r) {
        dld[sz(r)] = ((r & 1) == 0) ? std::numeric_limits<float>::quiet_NaN() : 1.0e6F;
    }
    const Vf dv4_h = make_rand(rng, sz(clean.batch * 4), -0.3F, 0.3F);
    V71PolicyParams params(cfg, PrecisionMode::Fp32);
    params.init_seeded(505ULL, nullptr);
    V71PolicyTrainer tr;
    auto run = [&](const HostBatch& hb, const Vf& dl_h) {
        const GpuBatch gb(hb);
        Df dl(dl_h), dv(dv4_h);
        V71TrainWorkspace ws(cfg, hb.batch, hb.cand_cap, PrecisionMode::Fp32);
        V71OptimState opt(params);
        tr.forward(params, ws, gb.in, nullptr);
        tr.backward(params, ws, opt, gb.in, make_grads(dl, dv, true), nullptr);
        sync_gpu();
        Vf lo = d2h(ws.logits, sz(hb.cand_cap)), vo = d2h(ws.value_4c, sz(hb.batch * 4));
        Vf go = d2h(opt.grad_base(), params.total_numel());
        return std::make_tuple(std::move(lo), std::move(vo), std::move(go));
    };
    const auto [la, va, grad_a] = run(clean, dlc);
    const auto [lb, vb, grad_b] = run(dirty, dld);
    for (int r = clean.total_cands; r < clean.cand_cap; ++r) {
        EXPECT_EQ(lb[sz(r)], 0.0F);
    }
    for (float g : grad_b) {
        ASSERT_TRUE(std::isfinite(g));
    }
    EXPECT_EQ(max_abs_diff(la, lb), 0.0F);
    EXPECT_EQ(max_abs_diff(va, vb), 0.0F);
    // Backward uses cross-CTA atomicAdd (~1-2 ULP scheduling order jitter); any padded NaN/1e6
    // leak would fail finiteness or diverge by >> 1e-5.
    EXPECT_LE(max_abs_diff(grad_a, grad_b), 2.0e-6F);
}

TEST(V71Fp32, ApplyWdAndAnchorWdMaskEnforcement) {
    const V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    V71PolicyParams params(cfg, PrecisionMode::Fp32), anchor(cfg, PrecisionMode::Fp32);
    const auto& ids = params.ids();
    const auto& specs = params.specs();
    constexpr u8 kWdNone = 0U, kWdZero = 1U, kWdNorm = 2U;
    auto chk_wd = [&](std::initializer_list<int> list, bool exp_apply, u8 exp_mode) {
        for (int id : list) {
            EXPECT_EQ(specs[sz(id)].apply_wd, exp_apply) << specs[sz(id)].name;
            EXPECT_EQ(specs[sz(id)].wd_mode, exp_mode) << specs[sz(id)].name;
        }
    };
    chk_wd(
        {ids.feat_b,
         ids.roles,
         ids.edit0_b,
         ids.desc_b,
         ids.score1_b,
         ids.pma_q,
         ids.pma_out_b,
         ids.simba_w1,
         ids.simba_w2,
         ids.simba_alpha,
         ids.critic_4c_b,
         ids.critic_hl_b,
         ids.b1_bias,
         ids.b2a_b,
         ids.b2b_bias,
         ids.b3_in_b,
         ids.b3_hl_b,
         ids.b3_cls_b},
        false,
        kWdNone
    );
    chk_wd({ids.stem_norm, ids.final_norm}, false, kWdNorm);
    chk_wd(
        {ids.feat_w,    ids.attnres_q, ids.kind_emb,    ids.null_tile,   ids.edit0_w,
         ids.edit2_w,   ids.desc_w,    ids.score1_w,    ids.score3_w,    ids.pma_k_w,
         ids.pma_v_w,   ids.pma_out_w, ids.critic_4c_w, ids.critic_hl_w, ids.b1_tile_w,
         ids.b1_seat_w, ids.b2a_w,     ids.b2b_tile_w,  ids.b2b_seat_w,  ids.b3_in_w,
         ids.b3_hl_w,   ids.b3_cls_w},
        true,
        kWdZero
    );
    for (const auto& b : ids.blocks) {
        chk_wd({b.ff0_b}, false, kWdNone);
        chk_wd(
            {b.norm_attn, b.q_norm, b.k_norm, b.post_attn_norm, b.norm_ff, b.post_ff_norm},
            false,
            kWdNorm
        );
        chk_wd({b.qgkv_w, b.attn_out_w, b.ff0_w, b.ff2_w}, true, kWdZero);
    }
    const Vf w0(params.total_numel(), 0.5F);
    anchor.copy_f32_from_host(Vf(params.total_numel(), 1.5F), nullptr);
    V71OptimState optim(params);
    optim.zero_grad(nullptr);
    V71OptimConfig oc{};
    oc.lr_enc = oc.lr_scorer = oc.lr_critic = 0.1F;
    oc.weight_decay = 0.1F;
    oc.cautious = false;
    V71PolicyTrainer tr;
    const float inv_sqrt_w = 1.0F / std::sqrt(static_cast<float>(cfg.width));
    auto check_step = [&](const V71PolicyParams* anc, bool inc, bool expect_norm_inc) {
        params.copy_f32_from_host(w0, nullptr);
        tr.optimizer_step(params, optim, oc, anc, nullptr);
        sync_gpu();
        Vf wa;
        params.copy_f32_to_host(wa, nullptr);
        for (std::size_t idx = 0U; idx < specs.size(); ++idx) {
            const auto& sp = specs[idx];
            const int id = static_cast<int>(idx);
            if (id == ids.simba_w1 || id == ids.simba_w2) {
                for (std::size_t k = 0; k < sp.numel; ++k) {
                    EXPECT_NEAR(wa[sp.offset_elems + k], inv_sqrt_w, 1.0e-6F) << sp.name;
                }
            } else if (sp.wd_mode == kWdNorm) {
                for (std::size_t k = 0; k < sp.numel; ++k) {
                    if (expect_norm_inc) {
                        EXPECT_GT(wa[sp.offset_elems + k], 0.502F) << sp.name;
                    } else {
                        EXPECT_EQ(wa[sp.offset_elems + k], 0.5F) << sp.name;
                    }
                }
            } else if (sp.wd_mode == kWdNone) {
                for (std::size_t k = 0; k < sp.numel; ++k) {
                    EXPECT_EQ(wa[sp.offset_elems + k], 0.5F) << sp.name;
                }
            } else {
                EXPECT_TRUE(inc ? (wa[sp.offset_elems] > 0.502F) : (wa[sp.offset_elems] < 0.498F))
                    << sp.name;
            }
        }
    };
    check_step(nullptr, false, false);
    oc.anchor_wd = 0.1F;
    check_step(&anchor, true, false);
    oc.anchor_wd = 0.0F;
    oc.norm_wd = 0.1F;
    check_step(nullptr, false, true);

    params.init_seeded(707ULL, nullptr);
    Vf w_init;
    params.copy_f32_to_host(w_init, nullptr);
    for (const int id : {ids.simba_w1, ids.simba_w2}) {
        const auto& sp = specs[sz(id)];
        const std::size_t w = sz(cfg.width);
        for (std::size_t r = 0U; r < w; ++r) {
            double sq = 0.0;
            for (std::size_t c = 0U; c < w; ++c) {
                const double v = static_cast<double>(w_init[sp.offset_elems + r * w + c]);
                sq += v * v;
            }
            EXPECT_NEAR(std::sqrt(sq), 1.0, 1.0e-5) << sp.name << " row " << r;
        }
    }
}

TEST(V71Fp32, FairCastStochasticRoundingKillsWeightFreeze) {
    constexpr std::size_t kN = 4096U;
    constexpr int kSteps = 100;
    const float w0 = __bfloat162float(__float2bfloat16(0.1F));
    const Vf h0(kN, w0);
    const std::vector<__nv_bfloat16> hbf(kN, __float2bfloat16(w0));
    Df pr(h0), mr(kN), vr(kN), pn(h0), mn(kN), vn(kN), ps(h0), ms(kN), vs(kN);
    DevVec<__nv_bfloat16> bn(hbf), bs(hbf);
    Df gr(Vf(kN, 1.0e-3F)), nsq(1U);
    DevVec<u8> z8(kN);
    DevVec<u32> nf(1U);
    launch_v71_grad_norm_sq(gr, kN, nsq, nf, nullptr);
    CautiousAdamWConfig cfg{};
    cfg.total_numel = kN;
    cfg.lr_enc = cfg.lr_scorer = cfg.lr_critic = 2.5e-5F;
    cfg.weight_decay = 0.0F;
    cfg.sr_seed = 0xCAFEBABE12345678ULL;
    const CautiousAdamWViews vr_v{pr, nullptr, gr, mr, vr, nullptr, z8, z8, nsq, nf};
    const CautiousAdamWViews vn_v{pn, bn, gr, mn, vn, nullptr, z8, z8, nsq, nf};
    const CautiousAdamWViews vs_v{ps, bs, gr, ms, vs, nullptr, z8, z8, nsq, nf};
    for (int s = 1; s <= kSteps; ++s) {
        cfg.step = static_cast<u32>(s);
        cfg.fair_cast_sr = false;
        launch_v71_cautious_adamw_step(cfg, vr_v, nullptr);
        launch_v71_cast_bf16_to_f32(bn, pn, kN, nullptr);
        launch_v71_cautious_adamw_step(cfg, vn_v, nullptr);
        launch_v71_cast_bf16_to_f32(bs, ps, kN, nullptr);
        cfg.fair_cast_sr = true;
        launch_v71_cautious_adamw_step(cfg, vs_v, nullptr);
    }
    sync_gpu();
    const Vf wr = d2h<float>(pr, kN);
    const auto wn = d2h<__nv_bfloat16>(bn, kN), ws = d2h<__nv_bfloat16>(bs, kN);
    std::size_t rn_f = 0U, sr_f = 0U;
    double dr = 0.0, ds = 0.0;
    for (std::size_t i = 0; i < kN; ++i) {
        const float nfv = __bfloat162float(wn[i]), sfv = __bfloat162float(ws[i]);
        rn_f += (nfv == w0) ? 1U : 0U;
        sr_f += (sfv == w0) ? 1U : 0U;
        dr += static_cast<double>(wr[i] - w0);
        ds += static_cast<double>(sfv - w0);
    }
    dr /= static_cast<double>(kN);
    ds /= static_cast<double>(kN);
    EXPECT_GT(static_cast<double>(rn_f) / static_cast<double>(kN), 0.50);
    EXPECT_LT(static_cast<double>(sr_f) / static_cast<double>(kN), 0.05);
    EXPECT_NEAR(ds, dr, 0.10 * std::fabs(dr));
}

}  // namespace
