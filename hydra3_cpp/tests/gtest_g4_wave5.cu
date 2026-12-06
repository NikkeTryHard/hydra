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
#include <cstdlib>
#include <random>
#include <vector>

#include "hydra3/checkpoint.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/kernels/g4/mxfp8_ffn_g4.cuh"
#include "hydra3/kernels/g4/mxfp8_gemm_g4.cuh"
#include "hydra3/kernels/g4/v7_ln_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace {

using namespace hydra3;
using namespace hydra3::kernels;
using Bf16 = __nv_bfloat16;
using u8 = std::uint8_t;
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

template <typename Fp8T>
std::pair<std::vector<u8>, vf> make_fp8(std::mt19937_64& rng, int r, int c, float sc) {
    const sz n = static_cast<sz>(r) * static_cast<sz>(c);
    std::vector<u8> raw(n);
    vf dq(n);
    std::uniform_real_distribution<float> d(-0.5f, 0.5f);
    for (sz i = 0U; i < n; ++i) {
        const Fp8T q(d(rng) / sc);
        raw[i] = q.__x;
        dq[i] = static_cast<float>(q) * sc;
    }
    return {raw, dq};
}

std::pair<std::vector<Bf16>, vf> make_bf16(std::mt19937_64& rng, sz n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<Bf16> raw(n);
    vf flt(n);
    for (sz i = 0U; i < n; ++i) {
        raw[i] = __float2bfloat16(d(rng));
        flt[i] = __bfloat162float(raw[i]);
    }
    return {raw, flt};
}

vf matmul_ref_nt(const vf& a, const vf& b, int m, int n, int k, const vf* bias = nullptr) {
    const auto sm = static_cast<sz>(m), sn = static_cast<sz>(n), sk = static_cast<sz>(k);
    vf c(sm * sn, 0.0f);
    for (sz i = 0U; i < sm; ++i) {
        for (sz j = 0U; j < sn; ++j) {
            double acc = 0.0;
            for (sz p = 0U; p < sk; ++p) {
                acc += static_cast<double>(a[i * sk + p]) * static_cast<double>(b[j * sk + p]);
            }
            if (bias != nullptr) {
                acc += static_cast<double>((*bias)[j]);
            }
            c[i * sn + j] = static_cast<float>(acc);
        }
    }
    return c;
}

template <typename G>
void check_vec(const G& got, const vf& ref, double min_cos, double max_rel_l2, const char* tag) {
    ASSERT_EQ(got.size(), ref.size()) << tag;
    double dot = 0.0, ng = 0.0, nr = 0.0, esq = 0.0;
    for (sz i = 0U; i < got.size(); ++i) {
        double g = 0.0;
        if constexpr (std::is_same_v<typename G::value_type, Bf16>) {
            g = static_cast<double>(__bfloat162float(got[i]));
        } else {
            g = static_cast<double>(got[i]);
        }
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

vf bf16_to_f32(const std::vector<Bf16>& v) {
    vf o(v.size());
    for (sz i = 0U; i < v.size(); ++i) {
        o[i] = __bfloat162float(v[i]);
    }
    return o;
}

vf decode_e4m3(const std::vector<u8>& v, float inv_s) {
    vf o(v.size());
    for (sz i = 0U; i < v.size(); ++i) {
        o[i] = static_cast<float>(std::bit_cast<__nv_fp8_e4m3>(v[i])) / inv_s;
    }
    return o;
}

TEST(G4Wave5, Mxfp8GemmG4DxParityAllShapes) {
    if (!sm120a_ffn_fused_available()) {
        GTEST_SKIP() << "sm_120a TMA GEMM requires Blackwell sm_120";
    }
    const std::array<std::array<int, 3>, 4> shapes{{
        {390, 512, 512},
        {256, 512, 1408},
        {256, 512, 1536},
        {137, 512, 192},
    }};
    CublasLtContext ctx(32U * 1024U * 1024U, true);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "dx stream");
    std::mt19937_64 rng(0x5A01ULL);

    for (const auto& s : shapes) {
        constexpr float kSa = 0.0625f, kSb = 0.03125f;
        const auto [a_q, a_f] = make_fp8<__nv_fp8_e5m2>(rng, s[0], s[2], kSa);
        const auto [w_q, w_f] = make_fp8<__nv_fp8_e4m3>(rng, s[1], s[2], kSb);
        const vf ref = matmul_ref_nt(a_f, w_f, s[0], s[1], s[2]);
        Buf<u8> d_a(a_q), d_w(w_q);
        Buf<float> d_sa(vf{kSa}), d_sb(vf{kSb});
        Buf<Bf16> d_out_nat(ref.size()), d_out_cb(ref.size());

        const Mxfp8GemmG4Params gp{
            d_a,
            d_w,
            d_sa,
            d_sb,
            nullptr,
            d_out_nat,
            nullptr,
            nullptr,
            s[0],
            s[1],
            s[2],
            true,
            false
        };
        ASSERT_TRUE(mxfp8_gemm_g4_supported(gp));
        launch_mxfp8_gemm_g4(gp, stream);
        ctx.prepare(
            {s[0],
             s[1],
             s[2],
             GemmDtype::FP8_E5M2_E4M3_BF16,
             false,
             true,
             GemmEpilogue::Default,
             false},
            stream
        );
        ctx.linear_bwd_dx_fp8_wt(s[0], s[2], s[1], d_a, d_sa, d_w, d_sb, d_out_cb, false, stream);
        cuda_check(cudaStreamSynchronize(stream), "dx parity sync");

        const auto nat = d_out_nat.get();
        const vf cb_f = bf16_to_f32(d_out_cb.get());
        check_vec(nat, ref, 0.9999, 2e-2, "dx_nat_vs_ref");
        check_vec(nat, cb_f, 0.99999, 5e-3, "dx_nat_vs_cb");
    }

    Buf<u8> dummy(4096U);
    Buf<float> d_sc(vf{1.0f});
    EXPECT_FALSE(mxfp8_gemm_g4_supported(
        {dummy, dummy, d_sc, d_sc, nullptr, dummy, nullptr, nullptr, 128, 128, 96, true, false}
    ));
    EXPECT_FALSE(mxfp8_gemm_g4_supported(
        {dummy, dummy, d_sc, d_sc, nullptr, dummy, d_sc, nullptr, 128, 128, 128, true, true}
    ));
    cuda_check(cudaStreamDestroy(stream), "dx destroy stream");
}

TEST(G4Wave5, Mxfp8GemmG4FwdBf16AndE4M3Parity) {
    if (!sm120a_ffn_fused_available()) {
        GTEST_SKIP() << "sm_120a TMA GEMM requires Blackwell sm_120";
    }
    const std::array<std::array<int, 3>, 2> shapes{{{137, 1536, 512}, {257, 512, 1408}}};
    CublasLtContext ctx(32U * 1024U * 1024U, true);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "fwd stream");
    std::mt19937_64 rng(0x5A02ULL);

    for (const auto& s : shapes) {
        constexpr float kSa = 0.0625f, kSb = 0.03125f, kInvS = 16.0f;
        const auto [a_q, a_f] = make_fp8<__nv_fp8_e4m3>(rng, s[0], s[2], kSa);
        const auto [w_q, w_f] = make_fp8<__nv_fp8_e4m3>(rng, s[1], s[2], kSb);
        const auto [bias_bf, bias_f] = make_bf16(rng, static_cast<sz>(s[1]), -0.3f, 0.3f);
        Buf<u8> d_a(a_q), d_w(w_q);
        Buf<Bf16> d_bias(bias_bf);
        Buf<float> d_sa(vf{kSa}), d_sb(vf{kSb}), d_invs(vf{kInvS});

        for (const bool with_bias : {false, true}) {
            const vf ref = matmul_ref_nt(a_f, w_f, s[0], s[1], s[2], with_bias ? &bias_f : nullptr);
            Buf<Bf16> d_y_nat(ref.size()), d_y_cb(ref.size());
            const auto ep = with_bias ? GemmEpilogue::Bias : GemmEpilogue::Default;
            ctx.prepare(
                {s[0], s[1], s[2], GemmDtype::FP8_E4M3_BF16, false, true, ep, false},
                stream
            );
            launch_mxfp8_gemm_g4(
                {d_a,
                 d_w,
                 d_sa,
                 d_sb,
                 with_bias ? static_cast<const Bf16*>(d_bias) : nullptr,
                 d_y_nat,
                 nullptr,
                 nullptr,
                 s[0],
                 s[1],
                 s[2],
                 false,
                 false},
                stream
            );
            ctx.linear_fp8_e4m3(
                s[0],
                s[1],
                s[2],
                d_a,
                d_sa,
                d_w,
                d_sb,
                with_bias ? static_cast<const Bf16*>(d_bias) : nullptr,
                d_y_cb,
                ep,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "fwd bf16 sync");
            const auto nat = d_y_nat.get();
            check_vec(nat, ref, 0.9999, 2e-2, "fwd_bf16_vs_ref");
            check_vec(nat, bf16_to_f32(d_y_cb.get()), 0.99999, 5e-3, "fwd_bf16_vs_cb");
        }

        const vf ref_b = matmul_ref_nt(a_f, w_f, s[0], s[1], s[2], &bias_f);
        Buf<u8> d_e4_nat(ref_b.size()), d_e4_cb(ref_b.size());
        Buf<u32> d_am_nat(1U), d_am_cb(1U);
        cuda_check(cudaMemsetAsync(d_am_nat, 0, sizeof(float), stream), "zero amax");
        ctx.prepare(
            {s[0], s[1], s[2], GemmDtype::FP8_E4M3_E4M3, false, true, GemmEpilogue::Bias, false},
            stream
        );
        launch_mxfp8_gemm_g4(
            {d_a,
             d_w,
             d_sa,
             d_sb,
             d_bias,
             d_e4_nat,
             d_invs,
             d_am_nat,
             s[0],
             s[1],
             s[2],
             false,
             true},
            stream
        );
        ctx.linear_fp8_e4m3_to_e4m3(
            s[0],
            s[1],
            s[2],
            d_a,
            d_sa,
            d_w,
            d_sb,
            d_bias,
            d_e4_cb,
            d_invs,
            reinterpret_cast<float*>(static_cast<u32*>(d_am_cb)),
            GemmEpilogue::Bias,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "fwd e4m3 sync");

        const vf nat_f = decode_e4m3(d_e4_nat.get(), kInvS);
        const vf cb_f = decode_e4m3(d_e4_cb.get(), kInvS);
        check_vec(nat_f, cb_f, 0.9995, 2e-2, "e4_nat_vs_cb");
        check_vec(nat_f, ref_b, 0.995, 8e-2, "e4_nat_vs_ref");
        const float am_nat = std::bit_cast<float>(d_am_nat.get()[0U]);
        const float am_cb = std::bit_cast<float>(d_am_cb.get()[0U]);
        EXPECT_NEAR(am_nat, am_cb, 1e-3f * std::max(1.0f, am_cb));
    }
    cuda_check(cudaStreamDestroy(stream), "fwd destroy stream");
}

TEST(G4Wave5, CublasExecG4DispatchParityAndGraphCapture) {
    if (!sm120a_ffn_fused_available()) {
        GTEST_SKIP() << "sm_120a TMA GEMM requires Blackwell sm_120";
    }
    std::mt19937_64 rng(0x5A03ULL);
    constexpr float kSa = 0.0625f, kSb = 0.03125f, kInvS = 16.0f;
    constexpr int kM = 137, kN = 1536, kK = 512;
    const auto [a_q, a_f] = make_fp8<__nv_fp8_e4m3>(rng, kM, kK, kSa);
    const auto [w_q, w_f] = make_fp8<__nv_fp8_e4m3>(rng, kN, kK, kSb);
    const auto [bias_bf, bias_f] = make_bf16(rng, static_cast<sz>(kN), -0.3f, 0.3f);
    const vf ref = matmul_ref_nt(a_f, w_f, kM, kN, kK, &bias_f);

    Buf<u8> d_a(a_q), d_w(w_q), d_out_cb(ref.size()), d_out_nat(ref.size());
    Buf<Bf16> d_bias(bias_bf);
    Buf<float> d_sa(vf{kSa}), d_sb(vf{kSb}), d_invs(vf{kInvS}), d_am_cb(vf{999.0f});
    Buf<u32> d_am_nat(1U);

    CublasLtContext ctx(32U * 1024U * 1024U, true);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "gc stream");
    const GemmKey key{kM, kN, kK, GemmDtype::FP8_E4M3_E4M3, false, true, GemmEpilogue::Bias, false};
    ctx.prepare(key, stream);

    GraphCapture gc_cb, gc_nat;
    gc_cb.capture_and_launch(stream, 2, [&]() {
        ctx.gemm_fp8(key, d_a, d_w, d_out_cb, d_sa, d_sb, d_bias, stream, d_invs, d_am_cb, nullptr);
    });
    gc_nat.capture_and_launch(stream, 2, [&]() {
        cuda_check(cudaMemsetAsync(d_am_nat, 0, sizeof(float), stream), "gc zero amax");
        launch_mxfp8_gemm_g4(
            {d_a, d_w, d_sa, d_sb, d_bias, d_out_nat, d_invs, d_am_nat, kM, kN, kK, false, true},
            stream
        );
    });
    const vf nat_f = decode_e4m3(d_out_nat.get(), kInvS);
    const vf cb_f = decode_e4m3(d_out_cb.get(), kInvS);
    check_vec(cb_f, nat_f, 0.9995, 2e-2, "gc_cb_vs_nat");
    check_vec(cb_f, ref, 0.995, 8e-2, "gc_cb_vs_ref");
    const float am_cb = d_am_cb.get()[0U];
    const float am_nat = std::bit_cast<float>(d_am_nat.get()[0U]);
    EXPECT_LT(am_cb, 900.0f);
    EXPECT_NEAR(am_cb, am_nat, 1e-3f * std::max(1.0f, am_nat));
    cuda_check(cudaStreamDestroy(stream), "gc destroy stream");
}

TEST(G4Wave5, G1GateProjDwG4SinglePassParity) {
    std::mt19937_64 rng(0x5A04ULL);
    constexpr int kR = 515, kW = 512;
    constexpr sz kRu = static_cast<sz>(kR), kWu = static_cast<sz>(kW);
    const auto [x_bf, x_f] = make_bf16(rng, kRu * kWu, -1.2f, 1.2f);
    Buf<Bf16> d_x(x_bf);
    for (const int h_cnt : {4, 8}) {
        const auto hu = static_cast<sz>(h_cnt);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        vf dz_f(kRu * hu);
        for (float& v : dz_f) {
            v = d(rng);
        }
        vf dw_init(hu * kWu);
        for (float& v : dw_init) {
            v = d(rng);
        }
        vf ref = dw_init;
        for (sz r = 0U; r < kRu; ++r) {
            for (sz h = 0U; h < hu; ++h) {
                for (sz c = 0U; c < kWu; ++c) {
                    ref[h * kWu + c] += dz_f[r * hu + h] * x_f[r * kWu + c];
                }
            }
        }
        Buf<float> d_dz(dz_f), d_dw(dw_init);
        ASSERT_TRUE(launch_g1_gate_proj_dw_g4({d_dz, d_x, d_dw, kR, kW, h_cnt}, nullptr));
        cuda_check(cudaDeviceSynchronize(), "g1_dw sync");
        check_vec(d_dw.get(), ref, 0.9999, 1e-3, "g1_gate_dw");
    }
}

TEST(G4Wave5, Mxfp8GemmG4FullMSpecAndPdlParity) {
    if (!sm120a_ffn_fused_available()) {
        GTEST_SKIP() << "sm_120a TMA GEMM requires Blackwell sm_120";
    }
    constexpr int kM = 256, kN = 256, kK = 256;
    constexpr float kSa = 0.25f, kSb = 0.5f, kInvS = 2.0f;
    CublasLtContext ctx(32U * 1024U * 1024U, true);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "fullm stream");
    std::mt19937_64 rng(0x5A05ULL);

    const auto [a4_q, a4_f] = make_fp8<__nv_fp8_e4m3>(rng, kM, kK, kSa);
    const auto [a5_q, a5_f] = make_fp8<__nv_fp8_e5m2>(rng, kM, kK, kSa);
    const auto [w_q, w_f] = make_fp8<__nv_fp8_e4m3>(rng, kN, kK, kSb);
    const auto [b_bf, b_f] = make_bf16(rng, static_cast<sz>(kN), -0.5f, 0.5f);
    Buf<u8> d_a4(a4_q), d_a5(a5_q), d_w(w_q), d_fp8(static_cast<sz>(kM) * kN);
    Buf<Bf16> d_b(b_bf), d_bf_out(static_cast<sz>(kM) * kN), d_cb(static_cast<sz>(kM) * kN);
    Buf<float> d_sa(vf{kSa}), d_sb(vf{kSb}), d_invs(vf{kInvS});
    Buf<u32> d_am(1U);

    // 1. E4M3 -> BF16 with bias == nullptr (kFullM=true, kHasBias=false)
    const vf ref_nb = matmul_ref_nt(a4_f, w_f, kM, kN, kK);
    launch_mxfp8_gemm_g4(
        {d_a4, d_w, d_sa, d_sb, nullptr, d_bf_out, nullptr, nullptr, kM, kN, kK, false, false},
        stream
    );
    const GemmKey
        k_nb{kM, kN, kK, GemmDtype::FP8_E4M3_BF16, false, true, GemmEpilogue::Default, false};
    ctx.prepare(k_nb, stream);
    ctx.gemm_fp8(k_nb, d_a4, d_w, d_cb, d_sa, d_sb, nullptr, stream);
    cuda_check(cudaStreamSynchronize(stream), "fullm bf16 nb");
    check_vec(bf16_to_f32(d_bf_out.get()), ref_nb, 0.9999, 2e-2, "fullm_bf16_nb_ref");
    check_vec(
        bf16_to_f32(d_bf_out.get()),
        bf16_to_f32(d_cb.get()),
        0.99999,
        5e-3,
        "fullm_bf16_nb_cb"
    );

    // 2. E4M3 -> BF16 with bias != nullptr (kFullM=true, kHasBias=true)
    const vf ref_wb = matmul_ref_nt(a4_f, w_f, kM, kN, kK, &b_f);
    launch_mxfp8_gemm_g4(
        {d_a4, d_w, d_sa, d_sb, d_b, d_bf_out, nullptr, nullptr, kM, kN, kK, false, false},
        stream
    );
    const GemmKey
        k_wb{kM, kN, kK, GemmDtype::FP8_E4M3_BF16, false, true, GemmEpilogue::Bias, false};
    ctx.prepare(k_wb, stream);
    ctx.gemm_fp8(k_wb, d_a4, d_w, d_cb, d_sa, d_sb, d_b, stream);
    cuda_check(cudaStreamSynchronize(stream), "fullm bf16 wb");
    check_vec(bf16_to_f32(d_bf_out.get()), ref_wb, 0.9999, 2e-2, "fullm_bf16_wb_ref");
    check_vec(
        bf16_to_f32(d_bf_out.get()),
        bf16_to_f32(d_cb.get()),
        0.99999,
        5e-3,
        "fullm_bf16_wb_cb"
    );

    // 3. E4M3 -> E4M3 with bias != nullptr (kFullM=true, kHasBias=true, kFp8Out=true)
    d_am.a.zero_async(stream);
    launch_mxfp8_gemm_g4(
        {d_a4, d_w, d_sa, d_sb, d_b, d_fp8, d_invs, d_am, kM, kN, kK, false, true},
        stream
    );
    cuda_check(cudaStreamSynchronize(stream), "fullm fp8 wb");
    check_vec(decode_e4m3(d_fp8.get(), kInvS), ref_wb, 0.995, 8e-2, "fullm_fp8_wb_ref");

    // 4. E5M2 -> BF16 with bias == nullptr (kFullM=true, kAIsE5M2=true, kHasBias=false)
    const vf ref_dx = matmul_ref_nt(a5_f, w_f, kM, kN, kK);
    launch_mxfp8_gemm_g4(
        {d_a5, d_w, d_sa, d_sb, nullptr, d_bf_out, nullptr, nullptr, kM, kN, kK, true, false},
        stream
    );
    cuda_check(cudaStreamSynchronize(stream), "fullm dx");
    check_vec(bf16_to_f32(d_bf_out.get()), ref_dx, 0.9999, 2e-2, "fullm_dx_ref");
    cuda_check(cudaStreamDestroy(stream), "fullm destroy");
}

TEST(G4Wave5, Mxfp8FfnFwdG4Parity) {
    if (!sm120a_ffn_fused_available()) {
        GTEST_SKIP() << "sm_120a FFN fwd requires Blackwell sm_120";
    }
    constexpr int kK = 256, kN = 256;
    constexpr float kSx = 0.25f, kSw = 0.25f, kInvS = 2.0f;
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "ffnfwd stream");
    std::mt19937_64 rng(0x5A06ULL);
    for (const int m : {256, 130}) {
        const bool save_i8 = (m == 256);
        const auto x_q = make_fp8<__nv_fp8_e4m3>(rng, m, kK, kSx).first;
        const auto w_q = make_fp8<__nv_fp8_e4m3>(rng, kN, kK, kSw).first;
        const auto b_bf = make_bf16(rng, static_cast<sz>(kN), -0.5f, 0.5f).first;
        const sz out_n = static_cast<sz>(m) * kN;
        Buf<u8> d_x(x_q), d_w(w_q), d_yg(out_n), d_yr(out_n);
        Buf<Bf16> d_b(b_bf);
        Buf<std::int8_t> d_ig(out_n), d_ir(out_n);
        auto* pi8_g = save_i8 ? static_cast<std::int8_t*>(d_ig) : nullptr;
        auto* pi8_r = save_i8 ? static_cast<std::int8_t*>(d_ir) : nullptr;
        Buf<float> d_sx(vf{kSx}), d_sw(vf{kSw}), d_invs(vf{kInvS});
        Buf<u32> d_amg(1U), d_amr(1U);
        d_amg.a.zero_async(stream);
        d_amr.a.zero_async(stream);
        launch_mxfp8_ff0_fwd_gelu_fp8_sm120a_g4(
            {d_x, d_sx, d_w, d_sw, d_b, d_yg, pi8_g, d_invs, d_amg, m, kK, kN},
            stream
        );
        launch_mxfp8_ff0_fwd_gelu_fp8_sm120a(
            d_x,
            d_sx,
            d_w,
            d_sw,
            d_b,
            d_yr,
            pi8_r,
            d_invs,
            d_amr,
            m,
            kK,
            kN,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "ffnfwd sync");
        check_vec(
            decode_e4m3(d_yg.get(), kInvS),
            decode_e4m3(d_yr.get(), kInvS),
            0.99999,
            5e-3,
            "ffn"
        );
        if (save_i8) {
            const auto ig = d_ig.get(), ir = d_ir.get();
            for (sz i = 0U; i < ig.size(); ++i) {
                EXPECT_LE(std::abs(int{ig[i]} - int{ir[i]}), 1) << "i=" << i;
            }
        }
        const float ag = std::bit_cast<float>(d_amg.get()[0]);
        const float ar = std::bit_cast<float>(d_amr.get()[0]);
        EXPECT_NEAR(ag, ar, 1e-3f);
    }
    cuda_check(cudaStreamDestroy(stream), "ffnfwd destroy");
}

}  // namespace
