#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71::test_ddp {

struct StreamGuard {
    cudaStream_t s = nullptr;

    StreamGuard() {
        hydra3::cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "test stream");
    }

    ~StreamGuard() {
        if (s != nullptr) {
            (void)cudaStreamDestroy(s);
        }
    }

    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
};

template <typename T>
inline std::vector<T> d2h(const T* ptr, std::size_t n, cudaStream_t s) {
    std::vector<T> out(n);
    hydra3::cuda_check(
        cudaMemcpyAsync(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost, s),
        "test d2h"
    );
    hydra3::cuda_check(cudaStreamSynchronize(s), "test d2h sync");
    return out;
}

template <typename T>
inline void h2d(T* dst, const std::vector<T>& src, cudaStream_t s) {
    hydra3::cuda_check(
        cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, s),
        "test h2d"
    );
    hydra3::cuda_check(cudaStreamSynchronize(s), "test h2d sync");
}

struct SyntheticMicrobatch {
    int batch = 4;
    int total_cands = 24;
    int cand_cap = 32;
    hydra3::GpuArena tok;
    hydra3::GpuArena desc;
    hydra3::GpuArena off;
    hydra3::GpuArena lc;
    hydra3::GpuArena d_logits;
    hydra3::GpuArena d_val4;

    SyntheticMicrobatch(const V71ModelConfig& cfg, std::uint64_t seed, cudaStream_t s) {
        const auto bt = static_cast<std::size_t>(batch) * static_cast<std::size_t>(kTokenCount);
        const auto tw = static_cast<std::size_t>(cfg.token_width);
        const auto cc = static_cast<std::size_t>(cand_cap);
        tok.allocate(bt * tw * sizeof(float));
        desc.allocate(cc * static_cast<std::size_t>(kActionWidth));
        off.allocate(static_cast<std::size_t>(batch) * sizeof(std::uint32_t));
        lc.allocate(static_cast<std::size_t>(batch));
        d_logits.allocate(cc * sizeof(float));
        d_val4.allocate(static_cast<std::size_t>(batch) * 4U * sizeof(float));

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
        std::vector<float> h_tok(bt * tw);
        for (float& x : h_tok) {
            x = dist(rng);
        }
        std::vector<std::int8_t> h_desc(cc * static_cast<std::size_t>(kActionWidth), 0);
        for (int i = 0; i < total_cands; ++i) {
            const auto base = static_cast<std::size_t>(i) * static_cast<std::size_t>(kActionWidth);
            h_desc[base + 0U] = static_cast<std::int8_t>(i % 34);
            h_desc[base + 1U] = 1;
            h_desc[base + 2U] = 4;
            h_desc[base + 3U] = static_cast<std::int8_t>(i % 34);
            h_desc[base + 7U] = static_cast<std::int8_t>(i % 34);
            for (std::size_t c = 8U; c <= 10U; ++c) {
                h_desc[base + c] = -1;
            }
        }
        std::vector<std::uint32_t> h_off{0U, 6U, 12U, 18U};
        std::vector<std::uint8_t> h_lc{6U, 6U, 6U, 6U};
        std::vector<float> h_dl(cc, 0.0F);
        for (int i = 0; i < total_cands; ++i) {
            h_dl[static_cast<std::size_t>(i)] = dist(rng) * 0.2F;
        }
        std::vector<float> h_dv(static_cast<std::size_t>(batch) * 4U);
        for (float& x : h_dv) {
            x = dist(rng) * 0.2F;
        }

        h2d(tok.at<float>(0U), h_tok, s);
        h2d(desc.at<std::int8_t>(0U), h_desc, s);
        h2d(off.at<std::uint32_t>(0U), h_off, s);
        h2d(lc.at<std::uint8_t>(0U), h_lc, s);
        h2d(d_logits.at<float>(0U), h_dl, s);
        h2d(d_val4.at<float>(0U), h_dv, s);
    }

    [[nodiscard]] V71ForwardInputs fwd_in() const noexcept {
        return {
            tok.at<float>(0U),
            desc.at<std::int8_t>(0U),
            off.at<std::uint32_t>(0U),
            lc.at<std::uint8_t>(0U),
            nullptr,
            batch,
            total_cands,
            cand_cap
        };
    }

    [[nodiscard]] V71BackwardGrads bwd_grads(bool zero_first) const noexcept {
        return {
            d_logits.at<float>(0U),
            d_val4.at<float>(0U),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            false,
            zero_first
        };
    }
};

}  // namespace hydra3::v71::test_ddp
