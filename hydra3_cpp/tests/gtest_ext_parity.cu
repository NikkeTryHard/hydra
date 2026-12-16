// Smoke + legality + sanitizer GTests for 100% GPU native mahcu adapters
// (Mortal v4 `0308` + Epsilon-Prism v760 `epsilon-prism-v2`).
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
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
