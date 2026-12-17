// Smoke + legality + sanitizer GTests for 100% GPU native mahcu adapters
// (Mortal v4 `0308` + Epsilon-Prism v760 `epsilon-prism-v2`).
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "hydra3/ext/epsilon_prism_gpu.hpp"
#include "hydra3/ext/mortal_v4_gpu.hpp"
#include "mahcu/action.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using namespace mahcu;
using hydra3::ext::EpsilonPrecision;
using hydra3::ext::EpsilonPrismConfig;
using hydra3::ext::EpsilonPrismGpuEngine;
using hydra3::ext::MortalPrecision;
using hydra3::ext::MortalV4Config;
using hydra3::ext::MortalV4GpuEngine;

template <typename T>
struct CudaDevPtr {
    T* ptr = nullptr;

    CudaDevPtr() = default;
    CudaDevPtr(const CudaDevPtr&) = delete;
    CudaDevPtr& operator=(const CudaDevPtr&) = delete;

    ~CudaDevPtr() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
};

struct ScopedCudaStream {
    cudaStream_t stream = nullptr;

    ScopedCudaStream() = default;
    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;

    ~ScopedCudaStream() {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamDestroy(stream);
        }
    }
};

struct ScopedTempFile {
    std::filesystem::path path;

    ScopedTempFile() = default;
    ScopedTempFile(const ScopedTempFile&) = delete;
    ScopedTempFile& operator=(const ScopedTempFile&) = delete;

    ~ScopedTempFile() {
        if (!path.empty()) {
            std::error_code ec;
            (void)std::filesystem::remove(path, ec);
        }
    }
};

// Emit a minimal valid Big-Endian DJL weights.bin matching EpsilonNetWeights::load() so
// compute-sanitizer always instruments every Epsilon-Prism GPU kernel even without real ckpts.
void write_synthetic_epsilon_weights(const std::filesystem::path& path) {
    std::ofstream ofs(path, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "failed to create temp weights file: " << path;

    auto put_u8 = [&](std::uint8_t v) {
        ofs.put(static_cast<char>(v));
    };
    auto put_u16_be = [&](std::uint16_t v) {
        put_u8(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
        put_u8(static_cast<std::uint8_t>(v & 0xFFU));
    };
    auto put_i32_be = [&](std::int32_t v) {
        const auto u = static_cast<std::uint32_t>(v);
        put_u8(static_cast<std::uint8_t>((u >> 24U) & 0xFFU));
        put_u8(static_cast<std::uint8_t>((u >> 16U) & 0xFFU));
        put_u8(static_cast<std::uint8_t>((u >> 8U) & 0xFFU));
        put_u8(static_cast<std::uint8_t>(u & 0xFFU));
    };
    auto put_i64_be = [&](std::int64_t v) {
        const auto u = static_cast<std::uint64_t>(v);
        put_i32_be(static_cast<std::int32_t>((u >> 32U) & 0xFFFFFFFFULL));
        put_i32_be(static_cast<std::int32_t>(u & 0xFFFFFFFFULL));
    };
    auto put_utf = [&](const char* s) {
        const std::string str(s);
        put_u16_be(static_cast<std::uint16_t>(str.size()));
        ofs.write(str.data(), static_cast<std::streamsize>(str.size()));
    };
    auto put_block = [&]() {
        put_u8(1U);
        put_i32_be(0);
    };
    auto put_param = [&](const char* name, std::size_t numel, float fill_val) {
        put_u16_be(0x0050U);
        put_u8(1U);
        put_utf(name);
        put_utf("NDAR");
        put_i32_be(2);
        put_u8(0U);
        put_utf("DENSE");
        put_utf("FLOAT32");
        put_i32_be(1);
        put_i64_be(static_cast<std::int64_t>(numel));
        put_i32_be(0);
        put_u8(0x3CU);  // '<' little-endian IEEE FP32
        put_i32_be(static_cast<std::int32_t>(numel * sizeof(float)));
        std::vector<float> buf(numel, fill_val);
        if (fill_val > 0.0F && fill_val < 0.5F) {
            for (std::size_t i = 0U; i < numel; ++i) {
                const int sgn = ((i & 1U) == 0U) ? 1 : -1;
                buf[i] = fill_val * static_cast<float>(sgn);
            }
        }
        ofs.write(
            reinterpret_cast<const char*>(buf.data()),
            static_cast<std::streamsize>(numel * sizeof(float))
        );
    };

    constexpr std::size_t kProjInG = 187U;
    constexpr std::size_t kProjInP = 248U;
    constexpr std::size_t kProjInT = 102U;
    constexpr std::size_t kProjInE = 69U;
    constexpr std::size_t kProjInC = 144U;
    constexpr std::size_t kCandCodes = 109U;
    constexpr std::size_t kGateKinds = 6U;

    put_block();  // Root PrismNetwork
    put_block();  // 1. stateEmbedding
    put_param("tableG", 149U * 16U, 0.01F);
    put_param("projectG", 256U * kProjInG, 0.005F);
    put_param("projectGBias", 256U, 0.0F);
    put_param("tableP", 238U * 16U, 0.01F);
    put_param("projectP", 256U * kProjInP, 0.005F);
    put_param("projectPBias", 256U, 0.0F);
    put_param("tableT", 91U * 8U, 0.01F);
    put_param("projectT", 256U * kProjInT, 0.005F);
    put_param("projectTBias", 256U, 0.0F);
    put_param("tableE", 193U * 8U, 0.01F);
    put_param("projectE", 256U * kProjInE, 0.005F);
    put_param("projectEBias", 256U, 0.0F);
    for (int e = 0; e < 2; ++e) {
        put_block();  // 2 & 3. encoder0, encoder1
        put_param("attentionNorm", 256U, 1.0F);
        put_param("qkv", 384U * 256U, 0.005F);
        put_param("qkvBias", 384U, 0.0F);
        put_param("relation", 112U * 8U, 0.01F);
        put_param("output", 256U * 128U, 0.005F);
        put_param("outputBias", 256U, 0.0F);
        put_param("ffnNorm", 256U, 1.0F);
        put_param("up", 512U * 256U, 0.005F);
        put_param("upBias", 512U, 0.0F);
        put_param("down", 256U * 512U, 0.005F);
        put_param("downBias", 256U, 0.0F);
    }
    put_block();  // 4. finalNorm
    put_param("gain", 256U, 1.0F);
    put_block();  // 5. candidate
    put_param("table", 255U * 8U, 0.01F);
    put_param("project", 256U * kProjInC, 0.005F);
    put_param("projectBias", 256U, 0.0F);
    put_param("tileEntry", 256U * 256U, 0.005F);
    put_param("queryNorm", 256U, 1.0F);
    put_param("query", 128U * 256U, 0.005F);
    put_param("queryBias", 128U, 0.0F);
    put_param("keyValue", 256U * 256U, 0.005F);
    put_param("keyValueBias", 256U, 0.0F);
    put_param("codeKey", kCandCodes * 128U, 0.01F);
    put_param("codeValue", kCandCodes * 128U, 0.01F);
    put_param("output", 256U * 128U, 0.005F);
    put_param("outputBias", 256U, 0.0F);
    put_param("ffnNorm", 256U, 1.0F);
    put_param("up", 512U * 256U, 0.005F);
    put_param("upBias", 512U, 0.0F);
    put_param("down", 256U * 512U, 0.005F);
    put_param("downBias", 256U, 0.0F);
    put_block();  // 6. discardValue
    put_param("norm", 256U, 1.0F);
    put_param("hidden", 256U * 256U, 0.005F);
    put_param("hiddenBias", 256U, 0.0F);
    put_param("output", 256U, 0.01F);
    put_param("exact", 8U, 0.01F);
    put_block();  // 7. gates
    put_param("norm", 256U, 1.0F);
    put_param("hidden", 256U * 768U, 0.005F);
    put_param("hiddenBias", 256U, 0.0F);
    put_param("kindOffset", kGateKinds * 256U, 0.0F);
    put_param("exactProjection", kGateKinds * 256U * 10U, 0.005F);
    put_param("output", kGateKinds * 256U, 0.01F);
    put_param("outputBias", kGateKinds, 0.0F);
    put_param("exactOutput", kGateKinds * 10U, 0.01F);
    ofs.flush();
    ASSERT_TRUE(ofs.good());
}

std::string find_mortal_weights() {
    if (const char* env_p = std::getenv("MORTAL_V4_WEIGHTS");
        env_p != nullptr && *env_p != '\0' && std::filesystem::exists(env_p)) {
        return std::string(env_p);
    }
    if (const char* env_dir = std::getenv("HYDRA3_EXT_WEIGHTS_DIR");
        env_dir != nullptr && *env_dir != '\0') {
        const std::filesystem::path cand =
            std::filesystem::path(env_dir) / "mortal_0308.safetensors";
        if (std::filesystem::exists(cand)) {
            return cand.string();
        }
    }
    const std::string p = std::string(HYDRA3_TEST_ASSETS_DIR) +
        "/../../v7/v7.2/eval/ext_weights/mortal_0308.safetensors";
    if (std::filesystem::exists(p))
        return p;
    return "";
}

std::string find_epsilon_weights() {
    if (const char* env_p = std::getenv("EPSILON_PRISM_WEIGHTS");
        env_p != nullptr && *env_p != '\0' && std::filesystem::exists(env_p)) {
        return std::string(env_p);
    }
    if (const char* env_dir = std::getenv("HYDRA3_EXT_WEIGHTS_DIR");
        env_dir != nullptr && *env_dir != '\0') {
        const std::filesystem::path cand =
            std::filesystem::path(env_dir) / "epsilon_v760.weights.bin";
        if (std::filesystem::exists(cand)) {
            return cand.string();
        }
    }
    const std::string p1 = std::string(HYDRA3_TEST_ASSETS_DIR) +
        "/../../v7/v7.2/eval/ext_weights/epsilon_v760.weights.bin";
    if (std::filesystem::exists(p1))
        return p1;
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        const std::filesystem::path p2 = std::filesystem::path(home) / "tmp" / "epsilon-prism" /
            "epsilon-prism-v760" / "m0" / "weights.bin";
        if (std::filesystem::exists(p2)) {
            return p2.string();
        }
    }
    return "";
}

bool action_is_legal_fused(const State& s, int act) {
    if (act >= 0 && act < kMaxActions) {
        return s.legal_action_mask[act] != 0U;
    }
    if (is_fused_riichi_action(act)) {
        if (s.legal_action_mask[kActionRiichi] == 0U)
            return false;
        const int d = fused_riichi_discard_action(act);
        return (d >= 0 && d < kMaxActions && s.legal_action_mask[d] != 0U);
    }
    return false;
}

TEST(ExtAdaptersGpu, MortalV4SyntheticSanitizerSmoke) {
    // Always runs (never GTEST_SKIPs) so compute-sanitizer ALWAYS instruments Mortal encode, SP,
    // net, post-Pass1, and Pass-2 kernels even when external checkpoint files are absent!
    TableSet ts{};
    std::string err;
    ASSERT_TRUE(load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    constexpr int kB = 8;
    CudaBatch batch(ts.view, ecfg, kB, 54321ULL, false);
    batch.reset();

    MortalV4Config cfg{};
    cfg.weights_safetensors = "__synthetic__";
    cfg.precision = MortalPrecision::Bf16;
    MortalV4GpuEngine eng(cfg, kB);

    std::int32_t* d_act = nullptr;
    ASSERT_EQ(cudaMalloc(&d_act, kB * sizeof(std::int32_t)), cudaSuccess);
    std::vector<std::int32_t> h_act(kB);
    std::vector<State> states(kB);

    for (int step = 0; step < 32; ++step) {
        batch.download_states(states.data());
        eng.infer_batch_actions_async(batch, nullptr, d_act, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_act.data(), d_act, kB * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int i = 0; i < kB; ++i) {
            if (!states[static_cast<std::size_t>(i)].terminated) {
                EXPECT_TRUE(action_is_legal_fused(
                    states[static_cast<std::size_t>(i)],
                    h_act[static_cast<std::size_t>(i)]
                )) << "step="
                   << step << " lane=" << i << " act=" << h_act[static_cast<std::size_t>(i)];
            }
        }
        batch.step_cohort_async(d_act, nullptr, true);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    (void)cudaFree(d_act);
}

TEST(ExtAdaptersGpu, MortalV4Batch128NonNullStreamParitySmoke) {
    // Exercises Tier-1 Hopper WGMMA/SP (B >= 64), non-null-stream CUDA Graph capture & replay,
    // real chunking, and canonical no-splitK Step-4 FP32 head without ever GTEST_SKIPping.
    TableSet ts{};
    std::string err;
    ASSERT_TRUE(load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    constexpr int kB = 128;
    CudaBatch batch(ts.view, ecfg, kB, 54329ULL, false);
    batch.reset();

    ScopedCudaStream stream_guard{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream_guard.stream, cudaStreamNonBlocking), cudaSuccess);

    MortalV4Config cfg{};
    cfg.weights_safetensors = "__synthetic__";
    cfg.precision = MortalPrecision::Bf16;
    MortalV4GpuEngine eng(cfg, kB);

    CudaDevPtr<std::int32_t> d_act;
    ASSERT_EQ(cudaMalloc(&d_act.ptr, kB * sizeof(std::int32_t)), cudaSuccess);
    std::vector<std::int32_t> h_act(kB);
    std::vector<std::int32_t> h_act_repeat(kB);
    std::vector<State> states(kB);

    // Repeat inference twice on step 0 to verify eager capture vs CUDA Graph replay bit-exactness.
    eng.infer_batch_actions_async(batch, nullptr, d_act.ptr, stream_guard.stream);
    ASSERT_EQ(
        cudaMemcpyAsync(
            h_act.data(),
            d_act.ptr,
            kB * sizeof(std::int32_t),
            cudaMemcpyDeviceToHost,
            stream_guard.stream
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaStreamSynchronize(stream_guard.stream), cudaSuccess);

    eng.infer_batch_actions_async(batch, nullptr, d_act.ptr, stream_guard.stream);
    ASSERT_EQ(
        cudaMemcpyAsync(
            h_act_repeat.data(),
            d_act.ptr,
            kB * sizeof(std::int32_t),
            cudaMemcpyDeviceToHost,
            stream_guard.stream
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaStreamSynchronize(stream_guard.stream), cudaSuccess);
    EXPECT_EQ(h_act, h_act_repeat);

    for (int step = 0; step < 8; ++step) {
        batch.download_states_on_stream(states.data(), stream_guard.stream);
        eng.infer_batch_actions_async(batch, nullptr, d_act.ptr, stream_guard.stream);
        ASSERT_EQ(
            cudaMemcpyAsync(
                h_act.data(),
                d_act.ptr,
                kB * sizeof(std::int32_t),
                cudaMemcpyDeviceToHost,
                stream_guard.stream
            ),
            cudaSuccess
        );
        ASSERT_EQ(cudaStreamSynchronize(stream_guard.stream), cudaSuccess);
        for (int i = 0; i < kB; ++i) {
            if (!states[static_cast<std::size_t>(i)].terminated) {
                EXPECT_TRUE(action_is_legal_fused(
                    states[static_cast<std::size_t>(i)],
                    h_act[static_cast<std::size_t>(i)]
                )) << "step="
                   << step << " lane=" << i << " act=" << h_act[static_cast<std::size_t>(i)];
            }
        }
        batch.step_cohort_async(d_act.ptr, stream_guard.stream, true);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_guard.stream), cudaSuccess);
}

TEST(ExtAdaptersGpu, EpsilonPrismSyntheticSanitizerSmoke) {
    // Always runs (never GTEST_SKIPs) so compute-sanitizer instruments every Epsilon-Prism obs,
    // transition, relational attention, candidate cross-attention, and head kernel on a non-null
    // stream even when external checkpoints are absent.
    ScopedTempFile tmp_weights{};
    tmp_weights.path = std::filesystem::temp_directory_path() /
        ("hydra3_gtest_eps_synth_" + std::to_string(static_cast<long>(::getpid())) +
         ".weights.bin");
    write_synthetic_epsilon_weights(tmp_weights.path);

    TableSet ts{};
    std::string err;
    ASSERT_TRUE(load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    constexpr int kB = 16;
    CudaBatch batch(ts.view, ecfg, kB, 67891ULL, false);
    batch.reset();

    ScopedCudaStream stream_guard{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream_guard.stream, cudaStreamNonBlocking), cudaSuccess);

    EpsilonPrismConfig cfg{};
    cfg.weights_bin = tmp_weights.path.string();
    cfg.precision = EpsilonPrecision::Bf16;
    EpsilonPrismGpuEngine eng(cfg, kB);

    CudaDevPtr<std::int32_t> d_act;
    ASSERT_EQ(cudaMalloc(&d_act.ptr, kB * sizeof(std::int32_t)), cudaSuccess);
    std::vector<std::int32_t> h_act(kB);
    std::vector<State> states(kB);

    for (int step = 0; step < 16; ++step) {
        batch.download_states_on_stream(states.data(), stream_guard.stream);
        eng.infer_batch_actions_async(batch, nullptr, d_act.ptr, stream_guard.stream);
        ASSERT_EQ(
            cudaMemcpyAsync(
                h_act.data(),
                d_act.ptr,
                kB * sizeof(std::int32_t),
                cudaMemcpyDeviceToHost,
                stream_guard.stream
            ),
            cudaSuccess
        );
        ASSERT_EQ(cudaStreamSynchronize(stream_guard.stream), cudaSuccess);
        for (int i = 0; i < kB; ++i) {
            if (!states[static_cast<std::size_t>(i)].terminated) {
                EXPECT_TRUE(action_is_legal_fused(
                    states[static_cast<std::size_t>(i)],
                    h_act[static_cast<std::size_t>(i)]
                )) << "step="
                   << step << " lane=" << i << " act=" << h_act[static_cast<std::size_t>(i)];
            }
        }
        batch.step_cohort_async(d_act.ptr, stream_guard.stream, true);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_guard.stream), cudaSuccess);
}

TEST(ExtAdaptersGpu, MortalV4MahcuRolloutLegalitySmoke) {
    const std::string w = find_mortal_weights();
    if (w.empty()) {
        GTEST_SKIP() << "mortal_0308.safetensors not present";
    }
    TableSet ts{};
    std::string err;
    ASSERT_TRUE(load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    constexpr int kB = 16;
    CudaBatch batch(ts.view, ecfg, kB, 12345ULL, false);
    batch.reset();

    MortalV4Config cfg{};
    cfg.weights_safetensors = w;
    cfg.precision = MortalPrecision::Bf16;
    MortalV4GpuEngine eng(cfg, kB);

    CudaDevPtr<std::int32_t> d_act;
    ASSERT_EQ(cudaMalloc(&d_act.ptr, kB * sizeof(std::int32_t)), cudaSuccess);
    std::vector<std::int32_t> h_act(kB);
    std::vector<State> states(kB);

    for (int step = 0; step < 80; ++step) {
        batch.download_states(states.data());
        eng.infer_batch_actions_async(batch, nullptr, d_act.ptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_act.data(), d_act.ptr, kB * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int i = 0; i < kB; ++i) {
            if (!states[static_cast<std::size_t>(i)].terminated) {
                EXPECT_TRUE(action_is_legal_fused(
                    states[static_cast<std::size_t>(i)],
                    h_act[static_cast<std::size_t>(i)]
                )) << "step="
                   << step << " lane=" << i << " act=" << h_act[static_cast<std::size_t>(i)];
            }
        }
        batch.step_cohort_async(d_act.ptr, nullptr, true);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(ExtAdaptersGpu, EpsilonPrismMahcuRolloutLegalitySmoke) {
    const std::string w = find_epsilon_weights();
    if (w.empty()) {
        GTEST_SKIP() << "epsilon v760 weights.bin not present";
    }
    TableSet ts{};
    std::string err;
    ASSERT_TRUE(load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    constexpr int kB = 16;
    CudaBatch batch(ts.view, ecfg, kB, 67890ULL, false);
    batch.reset();

    EpsilonPrismConfig cfg{};
    cfg.weights_bin = w;
    cfg.precision = EpsilonPrecision::Bf16;
    EpsilonPrismGpuEngine eng(cfg, kB);

    CudaDevPtr<std::int32_t> d_act;
    ASSERT_EQ(cudaMalloc(&d_act.ptr, kB * sizeof(std::int32_t)), cudaSuccess);
    std::vector<std::int32_t> h_act(kB);
    std::vector<State> states(kB);

    for (int step = 0; step < 80; ++step) {
        batch.download_states(states.data());
        eng.infer_batch_actions_async(batch, nullptr, d_act.ptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_act.data(), d_act.ptr, kB * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int i = 0; i < kB; ++i) {
            if (!states[static_cast<std::size_t>(i)].terminated) {
                EXPECT_TRUE(action_is_legal_fused(
                    states[static_cast<std::size_t>(i)],
                    h_act[static_cast<std::size_t>(i)]
                )) << "step="
                   << step << " lane=" << i << " act=" << h_act[static_cast<std::size_t>(i)];
            }
        }
        batch.step_cohort_async(d_act.ptr, nullptr, true);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

}  // namespace
