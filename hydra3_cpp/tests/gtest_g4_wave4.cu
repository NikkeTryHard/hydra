#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "hydra3/checkpoint.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/mxfp8_dw_g4.cuh"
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

struct GraphCapture {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    ~GraphCapture() {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
        if (graph != nullptr) {
            (void)cudaGraphDestroy(graph);
        }
    }

    template <typename Fn>
    void capture_and_launch(cudaStream_t stream, int launches, Fn&& fn) {
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
        fn();
        cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        for (int i = 0; i < launches; ++i) {
            cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
        }
        cuda_check(cudaStreamSynchronize(stream), "graph sync");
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

template <typename Fp8T>
std::pair<std::vector<u8>, vf> make_fp8(std::mt19937_64& rng, int r, int c, float sc) {
    const sz n = static_cast<sz>(r) * static_cast<sz>(c);
    std::vector<u8> raw(n);
    vf dq(n);
    std::uniform_real_distribution<float> d(-1.5f, 1.5f);
    for (sz i = 0U; i < n; ++i) {
        const Fp8T q(d(rng) / sc);
        raw[i] = q.__x;
        dq[i] = static_cast<float>(q) * sc;
    }
    return {raw, dq};
}

std::vector<u8> transpose_u8(const std::vector<u8>& src, int rows, int cols) {
    std::vector<u8> dst(src.size());
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[static_cast<sz>(c) * static_cast<sz>(rows) + static_cast<sz>(r)] =
                src[static_cast<sz>(r) * static_cast<sz>(cols) + static_cast<sz>(c)];
        }
    }
    return dst;
}

vf matmul_ref(const vf& a, const vf& b, int m, int n, int k, bool ta, bool tb) {
    vf c(static_cast<sz>(m) * static_cast<sz>(n), 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) {
            const float av =
                a[ta ? (static_cast<sz>(p) * static_cast<sz>(m) + static_cast<sz>(i))
                     : (static_cast<sz>(i) * static_cast<sz>(k) + static_cast<sz>(p))];
            for (int j = 0; j < n; ++j) {
                const float bv =
                    b[tb ? (static_cast<sz>(j) * static_cast<sz>(k) + static_cast<sz>(p))
                         : (static_cast<sz>(p) * static_cast<sz>(n) + static_cast<sz>(j))];
                c[static_cast<sz>(i) * static_cast<sz>(n) + static_cast<sz>(j)] += av * bv;
            }
        }
    }
    return c;
}

template <typename G>
void check_vec(const G& got, const vf& ref, double min_cos, double max_rel_l2, const char* tag) {
    ASSERT_EQ(got.size(), ref.size()) << tag;
    double dot = 0.0, ng = 0.0, nr = 0.0, esq = 0.0;
    for (sz i = 0U; i < got.size(); ++i) {
        const double g = std::is_same_v<typename G::value_type, Bf16>
            ? static_cast<double>(__bfloat162float(*reinterpret_cast<const Bf16*>(&got[i])))
            : static_cast<double>(got[i]);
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

void check_wt(const u8* w_dev, const u8* wt_dev, int rows, int cols, const char* tag) {
    std::vector<u8> h_w(static_cast<sz>(rows) * static_cast<sz>(cols));
    std::vector<u8> h_wt(h_w.size());
    cpy(h_w.data(), w_dev, h_w.size(), cudaMemcpyDeviceToHost);
    cpy(h_wt.data(), wt_dev, h_wt.size(), cudaMemcpyDeviceToHost);
    EXPECT_EQ(h_wt, transpose_u8(h_w, rows, cols)) << tag;
}

TEST(G4Wave4, Mxfp8DwTmaG4ParityAndAccumulate) {
    if (!mxfp8_dw_g4_available()) {
        GTEST_SKIP() << "sm_120a TMA dW requires Blackwell sm_120";
    }
    const std::array<std::array<int, 3>, 6> shapes{{
        {128, 1536, 512},
        {624, 1536, 512},
        {624, 512, 512},
        {624, 1408, 512},
        {624, 512, 1408},
        {135, 512, 512},
    }};
    std::mt19937_64 rng(0x4A01ULL);
    for (const auto& s : shapes) {
        constexpr float kSa = 0.125f, kSb = 0.25f;
        const auto [dy_q, dy_f] = make_fp8<__nv_fp8_e5m2>(rng, s[0], s[1], kSa);
        const auto [x_q, x_f] = make_fp8<__nv_fp8_e4m3>(rng, s[0], s[2], kSb);
        const vf ref_dw = matmul_ref(dy_f, x_f, s[1], s[2], s[0], true, false);
        const sz dw_n = ref_dw.size();
        Buf<u8> d_dy(dy_q), d_x(x_q);
        Buf<float> d_sa(vf{kSa}), d_sb(vf{kSb}), d_dw(vf(dw_n, 7.5f));
        ASSERT_TRUE(mxfp8_dw_g4_supported(s[0], s[1], s[2], d_dy, d_x, d_dw));

        Mxfp8DwG4Params p{d_dy, d_sa, d_x, d_sb, d_dw, s[0], s[1], s[2], false};
        launch_mxfp8_dw_fp32_g4(p, nullptr);
        cuda_check(cudaDeviceSynchronize(), "dw g4 overwrite");
        check_vec(d_dw.get(), ref_dw, 0.9999, 1e-3, "overwrite");

        const vf init_dw = make_rand(rng, dw_n, -2.0f, 2.0f);
        vf ref_acc(dw_n);
        for (sz i = 0U; i < dw_n; ++i) {
            ref_acc[i] = init_dw[i] + ref_dw[i];
        }
        d_dw.put(init_dw);
        p.accumulate = true;
        launch_mxfp8_dw_fp32_g4(p, nullptr);
        cuda_check(cudaDeviceSynchronize(), "dw g4 accumulate");
        check_vec(d_dw.get(), ref_acc, 0.9999, 1e-3, "accumulate");
    }

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "stream");
    const auto [dy_q, dy_f] = make_fp8<__nv_fp8_e5m2>(rng, 256, 512, 0.25f);
    const auto [x_q, x_f] = make_fp8<__nv_fp8_e4m3>(rng, 256, 512, 0.25f);
    const vf ref = matmul_ref(dy_f, x_f, 512, 512, 256, true, false);
    Buf<u8> d_dy(dy_q), d_x(x_q);
    Buf<float> d_sa(vf{0.25f}), d_sb(vf{0.25f}), d_dw(vf(512U * 512U, -3.0f));
    GraphCapture gc;
    gc.capture_and_launch(stream, 2, [&]() {
        launch_mxfp8_dw_fp32_g4({d_dy, d_sa, d_x, d_sb, d_dw, 256, 512, 512, false}, stream);
        launch_mxfp8_dw_fp32_g4({d_dy, d_sa, d_x, d_sb, d_dw, 256, 512, 512, true}, stream);
    });
    vf ref2(ref.size());
    for (sz i = 0U; i < ref2.size(); ++i) {
        ref2[i] = 2.0f * ref[i];
    }
    check_vec(d_dw.get(), ref2, 0.9999, 1e-3, "dw_g4_graph");
    cuda_check(cudaStreamDestroy(stream), "destroy stream");
}

TEST(G4Wave4, LinearBwdDxFp8WtParity) {
    std::mt19937_64 rng(0x4A02ULL);
    PolicyParams p128(ModelConfig{128, 1, 4, 256, ScorerKind::Edit, 4, false, false});
    init_policy_seeded(p128, 0x4A12ULL);
    p128.sync_bf16_and_derived();
    cuda_check(cudaDeviceSynchronize(), "p128 sync");
    const auto& fb128 = p128.fp8().blocks[0];
    ASSERT_NE(fb128.qkv_wt, nullptr);
    ASSERT_NE(p128.fp8().w_tile_all_wt, nullptr);
    check_wt(fb128.qkv_w, fb128.qkv_wt, 384, 128, "qkv_128");
    check_wt(fb128.attn_out_w, fb128.attn_out_wt, 128, 128, "ao_128");
    check_wt(fb128.ff0_w, fb128.ff0_wt, 256, 128, "ff0_128");
    check_wt(fb128.ff2_w, fb128.ff2_wt, 128, 256, "ff2_128");
    check_wt(p128.fp8().w_tile_all, p128.fp8().w_tile_all_wt, 384, 128, "tile_128");

    if (query_device_profile().is_g4) {
        PolicyParams pv7(ModelConfig{512, 2, 8, 1408, ScorerKind::Edit, 4, true, true});
        init_policy_seeded(pv7, 0x4A22ULL);
        pv7.sync_bf16_and_derived();
        cuda_check(cudaDeviceSynchronize(), "pv7 sync");
        const auto& fb7 = pv7.fp8().blocks[0];
        ASSERT_NE(fb7.qkv_wt, nullptr);
        ASSERT_NE(pv7.fp8().w_tile_all_wt, nullptr);
        check_wt(fb7.qkv_w, fb7.qkv_wt, 1536, 512, "qkv_v7");
        check_wt(fb7.ff0_w, fb7.ff0_wt, 1408, 512, "ff0_v7");
        check_wt(pv7.fp8().w_tile_all, pv7.fp8().w_tile_all_wt, 1536, 512, "tile_v7");
    }

    CublasLtContext ctx(32U * 1024U * 1024U, true);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "dx_wt stream");
    const std::array<std::array<int, 3>, 4> shapes{{
        {256, 1536, 512},
        {256, 512, 512},
        {256, 1408, 512},
        {256, 512, 1408},
    }};
    for (const auto& s : shapes) {
        constexpr float kSa = 0.25f, kSb = 0.125f;
        const auto [dy_q, dy_f] = make_fp8<__nv_fp8_e5m2>(rng, s[0], s[1], kSa);
        const auto [w_q, w_f] = make_fp8<__nv_fp8_e4m3>(rng, s[1], s[2], kSb);
        const vf ref_dx = matmul_ref(dy_f, w_f, s[0], s[2], s[1], false, false);
        Buf<u8> d_dy(dy_q), d_w(w_q), d_wt(transpose_u8(w_q, s[1], s[2]));
        Buf<float> d_sa(vf{kSa}), d_sb(vf{kSb});
        Buf<Bf16> d_dx(ref_dx.size()), d_dx_wt(ref_dx.size());
        for (const bool tb : {false, true}) {
            ctx.prepare(
                {s[0],
                 s[2],
                 s[1],
                 GemmDtype::FP8_E5M2_E4M3_BF16,
                 false,
                 tb,
                 GemmEpilogue::Default,
                 false},
                stream
            );
        }
        ctx.linear_bwd_dx_fp8(s[0], s[1], s[2], d_dy, d_sa, d_w, d_sb, d_dx, false, stream);
        ctx.linear_bwd_dx_fp8_wt(s[0], s[1], s[2], d_dy, d_sa, d_wt, d_sb, d_dx_wt, false, stream);
        cuda_check(cudaStreamSynchronize(stream), "dx_wt sync");
        check_vec(d_dx_wt.get(), ref_dx, 0.9999, 2e-2, "dx_wt_vs_ref");
        const auto got_nn = d_dx.get();
        vf got_nn_f(got_nn.size());
        for (sz i = 0U; i < got_nn.size(); ++i) {
            got_nn_f[i] = __bfloat162float(got_nn[i]);
        }
        check_vec(d_dx_wt.get(), got_nn_f, 0.9999, 5e-3, "dx_wt_vs_nn");
    }

    const auto [dy_q, dy_f] = make_fp8<__nv_fp8_e5m2>(rng, 128, 512, 0.25f);
    const auto [w_q, w_f] = make_fp8<__nv_fp8_e4m3>(rng, 512, 256, 0.25f);
    const vf ref_g = matmul_ref(dy_f, w_f, 128, 256, 512, false, false);
    Buf<u8> d_dy(dy_q), d_wt(transpose_u8(w_q, 512, 256));
    Buf<float> d_sa(vf{0.25f}), d_sb(vf{0.25f});
    Buf<Bf16> d_dx(ref_g.size());
    GraphCapture gc;
    ctx.prepare(
        {128, 256, 512, GemmDtype::FP8_E5M2_E4M3_BF16, false, true, GemmEpilogue::Default, false},
        stream
    );
    gc.capture_and_launch(stream, 2, [&]() {
        ctx.linear_bwd_dx_fp8_wt(128, 512, 256, d_dy, d_sa, d_wt, d_sb, d_dx, false, stream);
    });
    check_vec(d_dx.get(), ref_g, 0.9999, 2e-2, "dx_wt_graph");
    cuda_check(cudaStreamDestroy(stream), "destroy dx_wt stream");
}

TEST(G4Wave4, CublasFp8NonTnFallbackParity) {
    std::mt19937_64 rng(0x4A03ULL);
    constexpr int kM = 128, kN = 256, kK = 192;
    constexpr float kSa = 0.25f, kSb = 0.125f;
    const auto [a_q, a_f] = make_fp8<__nv_fp8_e5m2>(rng, kM, kN, kSa);
    const auto [b_q, b_f] = make_fp8<__nv_fp8_e4m3>(rng, kN, kK, kSb);
    const auto [x_q, x_f] = make_fp8<__nv_fp8_e4m3>(rng, kM, kK, kSb);
    const vf ref_dx = matmul_ref(a_f, b_f, kM, kK, kN, false, false);
    const vf ref_dw = matmul_ref(a_f, x_f, kN, kK, kM, true, false);

    CublasLtContext ctx(32U * 1024U * 1024U, true), cloned(32U * 1024U * 1024U, true);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "nontn stream");
    const GemmKey
        k_tt{kM, kN, kK, GemmDtype::FP8_E4M3_BF16, true, true, GemmEpilogue::Default, false};
    ctx.prepare(
        {kM, kK, kN, GemmDtype::FP8_E5M2_E4M3_BF16, false, false, GemmEpilogue::Default, false},
        stream
    );
    ctx.prepare(
        {kN, kK, kM, GemmDtype::FP8_E5M2_E4M3_FP32, true, false, GemmEpilogue::Default, false},
        stream
    );
    ctx.prepare(
        {kN, kK, kM, GemmDtype::FP8_E5M2_E4M3_FP32, true, false, GemmEpilogue::Default, true},
        stream
    );
    ASSERT_TRUE(ctx.try_prepare(k_tt, stream));
    cloned.copy_plan_cache_from(ctx);

    Buf<u8> d_a(a_q), d_b(b_q), d_x(x_q);
    Buf<float> d_sa(vf{kSa}), d_sb(vf{kSb}), d_dw(ref_dw.size());
    Buf<Bf16> d_dx(ref_dx.size());
    cloned.linear_bwd_dx_fp8(kM, kN, kK, d_a, d_sa, d_b, d_sb, d_dx, false, stream);
    cloned.linear_bwd_dw_fp8_f32(kM, kN, kK, d_a, d_sa, d_x, d_sb, d_dw, false, stream);
    cloned.linear_bwd_dw_fp8_f32(kM, kN, kK, d_a, d_sa, d_x, d_sb, d_dw, true, stream);
    cuda_check(cudaStreamSynchronize(stream), "nontn sync");
    check_vec(d_dx.get(), ref_dx, 0.9999, 2e-2, "nontn_dx");
    vf ref_dw2(ref_dw.size());
    for (sz i = 0U; i < ref_dw.size(); ++i) {
        ref_dw2[i] = 2.0f * ref_dw[i];
    }
    check_vec(d_dw.get(), ref_dw2, 0.9999, 5e-3, "nontn_dw2");

    const auto [ta_q, ta_f] = make_fp8<__nv_fp8_e4m3>(rng, kK, kM, kSa);
    const auto [tb_q, tb_f] = make_fp8<__nv_fp8_e4m3>(rng, kK, kN, kSb);
    const vf ref_tt = matmul_ref(ta_f, tb_f, kM, kN, kK, true, true);
    Buf<u8> d_tta(ta_q), d_ttb(tb_q);
    Buf<Bf16> d_ttc(ref_tt.size());
    GraphCapture gc;
    gc.capture_and_launch(stream, 2, [&]() {
        cloned.gemm_fp8(k_tt, d_tta, d_ttb, d_ttc, d_sa, d_sb, nullptr, stream);
    });
    check_vec(d_ttc.get(), ref_tt, 0.9999, 2e-2, "tt_graph");
    cuda_check(cudaStreamDestroy(stream), "destroy nontn stream");
}

TEST(G4Wave4, FullV7TrainerStepG4Wave4Parity) {
    const ModelConfig cfg{512, 4, 8, 1408, ScorerKind::Edit, 4, true, true};
    constexpr int kB = 16, kLc = 8, kN = kB * kLc, kCap = 256;
    constexpr sz kBu = static_cast<sz>(kB), kNu = static_cast<sz>(kN);
    std::mt19937_64 rng(0x4A04ULL);
    vf h_tokf = make_rand(rng, kBu * static_cast<sz>(kTokenCount * kTokenWidth), -0.35f, 0.35f);
    std::vector<i8> h_desc(kNu * static_cast<sz>(kActionWidth), -1);
    for (int r = 0; r < kN; ++r) {
        h_desc[static_cast<sz>(r) * static_cast<sz>(kActionWidth) + 1U] = static_cast<i8>(r % 13);
        h_desc[static_cast<sz>(r) * static_cast<sz>(kActionWidth) + 3U] =
            static_cast<i8>(r % kTileFaces);
    }
    std::vector<Bf16> h_tokb(h_tokf.size());
    vf h_tokq(h_tokf.size());
    for (sz i = 0U; i < h_tokf.size(); ++i) {
        h_tokq[i] = __bfloat162float(h_tokb[i] = __float2bfloat16_rn(h_tokf[i]));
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
    Buf<float> d_tf(h_tokq), d_tgt(h_tgt), d_olp(h_olp), d_ov(h_ov), d_adv(h_adv), d_one(h_one);
    Buf<Bf16> d_tb(h_tokb);
    Buf<i8> d_desc(h_desc);
    Buf<u32> d_off(h_off);
    Buf<u8> d_lc(h_lc), d_ch(h_ch);
    Buf<__half> d_anc(h_anc);

    PolicyParams params(cfg);
    init_policy_seeded(params, 0x4A44ULL);
    const vf qi = make_rand(rng, static_cast<sz>((cfg.depth + 1) * cfg.width), -0.02f, 0.02f);
    cpy(params.fp32(params.ids().attn_res_q), qi.data(), qi.size() * 4U, cudaMemcpyHostToDevice);
    params.sync_bf16_and_derived();
    params.sync_fp32_derived();

    PolicyOptimState optim(params);
    PolicyTrainWorkspace ws(cfg, kB, kCap, true, true);
    PolicyTrainer tr(32U * 1024U * 1024U, true);
    tr.prepare_bf16(cfg, kB, kN, nullptr, false);
    const PpoConfig ppo{0.2f, 0.5f, 0.01f};
    auto get_g = [&]() {
        vf g(params.padded_numel());
        cpy(g.data(), optim.grad_base(), g.size() * 4U, cudaMemcpyDeviceToHost);
        return g;
    };

    tr.forward_backward_fp32(
        params,
        optim,
        ws,
        d_tf,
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
        nullptr
    );
    const vf gf32 = get_g();
    launch_fp8_init_delayed_scales(ws.fp8_scales, nullptr);
    for (int w = 0; w < 4; ++w) {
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
    }
    const u32 freeze = 1U;
    cpy(ws.fp8_scales.freeze_flag, &freeze, sizeof(u32), cudaMemcpyHostToDevice);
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
    const vf gf8 = get_g();
    ws.overwrite_enc_dw_on_c0 = true;
    optim.zero_non_enc_dw_grads_async(params, nullptr);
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
        false,
        nullptr
    );
    ws.overwrite_enc_dw_on_c0 = false;
    const vf gow = get_g();
    cuda_check(cudaDeviceSynchronize(), "v7_w4 parity sync");

    check_vec(gf8, gf32, 0.98, 0.25, "v7_w4_all_grads");
    check_vec(gow, gf8, 0.999, 5e-2, "v7_w4_ow_grads");
    for (const auto& sp : params.specs()) {
        const float* r0 = gf32.data() + sp.offset_elems;
        const float* e0 = gf8.data() + sp.offset_elems;
        const double r2 = std::inner_product(r0, r0 + sp.numel, r0, 0.0);
        const double e2 = std::inner_product(e0, e0 + sp.numel, e0, 0.0);
        const double dt = std::inner_product(r0, r0 + sp.numel, e0, 0.0);
        EXPECT_TRUE(std::isfinite(e2) && (r2 <= 1e-4 || dt / std::sqrt(r2 * e2) > 0.95)) << sp.name;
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
