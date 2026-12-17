#pragma once
// Bit-exact multi-threaded CPU host encoder for Hydra 7.1.1 ([39, 64] wire + [40, 16] action
// descriptors) used by the native TPU v6e-1 external evaluator (ADR-V72-054).
// Directly reuses mahcu/include/mahcu/token_wire_v71.hpp for exact 1:1 CUDA parity.

#include <algorithm>
#include <atomic>
#include <barrier>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mahcu/token_wire_v71.hpp"

namespace hydra3::tpu_ext {

using GameState = mahcu::State;

inline constexpr int kV71TokenCount = mahcu::kTokenCountV71;
inline constexpr int kV71TokenWidth = mahcu::kTokenWidthV71;
inline constexpr int kV71TokenFloats = mahcu::kTokenFloatsV71;
inline constexpr int kV71MaxLegalCands = 40;
inline constexpr int kV71CandWidth = mahcu::kActionWidthV71;
inline constexpr int kV71CandFloats = kV71MaxLegalCands * kV71CandWidth;

[[nodiscard]] inline float bfloat16_bits_to_float(mahcu::u16 bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    return std::bit_cast<float>(u);
}

// Bit-exact single-state Hydra 7.1.1 encoder producing:
//   - out_tokens_39x64:    [39, 64] FP32 values unpacked from exact BF16 wire bits
//                          (bit-identical to CUDA v72_eval_gather_hydra_tok_kernel)
//   - out_cands_40x16:     [40, 16] FP32 compact legal descriptors (-1.0F on padded slots)
//   - out_cand_actions_40: [40] int32 legal MahCu action IDs in 0..124 (-1 on padded slots)
//   - out_n_legal:         scalar int32 count of legal candidates in [0, 40]
inline void encode_v71_single(
    const GameState& state,
    const mahcu::Tables& tables,
    float* out_tokens_39x64,
    float* out_cands_40x16,
    std::int32_t* out_cand_actions_40,
    std::int32_t* out_n_legal,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig{}
) noexcept {
    mahcu::u16 tok_bf16[kV71TokenFloats];
    mahcu::ShantenOutV71 sh{};
    mahcu::encode_actor_tokens_v71(tables, state, rules, false, tok_bf16, &sh);

    if (out_tokens_39x64 != nullptr) {
        for (int i = 0; i < kV71TokenFloats; ++i) {
            out_tokens_39x64[i] = bfloat16_bits_to_float(tok_bf16[i]);
        }
    }

    mahcu::i8 compact_i8[mahcu::kActionDescriptorIntsV71];
    const int raw_n =
        mahcu::encode_action_descriptors_v71(state, sh.riichi_tenpai_mask, nullptr, compact_i8);
    const int n_legal = std::clamp(raw_n, 0, kV71MaxLegalCands);

    if (out_cands_40x16 != nullptr) {
        for (int k = 0; k < n_legal; ++k) {
            const mahcu::i8* src = compact_i8 + static_cast<std::size_t>(k) * kV71CandWidth;
            float* dst = out_cands_40x16 + static_cast<std::size_t>(k) * kV71CandWidth;
            for (int c = 0; c < kV71CandWidth; ++c) {
                dst[c] = static_cast<float>(src[c]);
            }
        }
        for (int k = n_legal; k < kV71MaxLegalCands; ++k) {
            float* dst = out_cands_40x16 + static_cast<std::size_t>(k) * kV71CandWidth;
            for (int c = 0; c < kV71CandWidth; ++c) {
                dst[c] = -1.0F;
            }
        }
    }

    if (out_cand_actions_40 != nullptr) {
        for (int k = 0; k < n_legal; ++k) {
            const mahcu::i8 act_raw = compact_i8[static_cast<std::size_t>(k) * kV71CandWidth];
            out_cand_actions_40[k] = static_cast<std::int32_t>(static_cast<std::uint8_t>(act_raw));
        }
        for (int k = n_legal; k < kV71MaxLegalCands; ++k) {
            out_cand_actions_40[k] = -1;
        }
    }

    if (out_n_legal != nullptr) {
        *out_n_legal = static_cast<std::int32_t>(n_legal);
    }
}

// Low-bandwidth compact single-state variant emitting raw BF16 uint16 tokens [39, 64] and
// int8 descriptors [40, 16] (2.23x fewer host-to-TPU PCIe DMA bytes with bit-identical math).
inline void encode_v71_single_bf16_i8(
    const GameState& state,
    const mahcu::Tables& tables,
    mahcu::u16* out_tokens_bf16_39x64,
    mahcu::i8* out_cands_i8_40x16,
    std::int32_t* out_cand_actions_40,
    std::int32_t* out_n_legal,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig{}
) noexcept {
    mahcu::u16 local_tok[kV71TokenFloats];
    mahcu::u16* tok_dst = (out_tokens_bf16_39x64 != nullptr) ? out_tokens_bf16_39x64 : local_tok;
    mahcu::ShantenOutV71 sh{};
    mahcu::encode_actor_tokens_v71(tables, state, rules, false, tok_dst, &sh);

    mahcu::i8 compact_i8[mahcu::kActionDescriptorIntsV71];
    const int raw_n =
        mahcu::encode_action_descriptors_v71(state, sh.riichi_tenpai_mask, nullptr, compact_i8);
    const int n_legal = std::clamp(raw_n, 0, kV71MaxLegalCands);

    if (out_cands_i8_40x16 != nullptr) {
        if (n_legal > 0) {
            std::memcpy(
                out_cands_i8_40x16,
                compact_i8,
                static_cast<std::size_t>(n_legal) * static_cast<std::size_t>(kV71CandWidth)
            );
        }
        if (n_legal < kV71MaxLegalCands) {
            const std::size_t pad_off =
                static_cast<std::size_t>(n_legal) * static_cast<std::size_t>(kV71CandWidth);
            const std::size_t pad_bytes = static_cast<std::size_t>(kV71MaxLegalCands - n_legal) *
                static_cast<std::size_t>(kV71CandWidth);
            std::memset(out_cands_i8_40x16 + pad_off, -1, pad_bytes);
        }
    }

    if (out_cand_actions_40 != nullptr) {
        for (int k = 0; k < n_legal; ++k) {
            const mahcu::i8 act_raw = compact_i8[static_cast<std::size_t>(k) * kV71CandWidth];
            out_cand_actions_40[k] = static_cast<std::int32_t>(static_cast<std::uint8_t>(act_raw));
        }
        for (int k = n_legal; k < kV71MaxLegalCands; ++k) {
            out_cand_actions_40[k] = -1;
        }
    }

    if (out_n_legal != nullptr) {
        *out_n_legal = static_cast<std::int32_t>(n_legal);
    }
}

// Zero/sentinel-fill padded batch tail slots [n_active, b_pad) for static TPU batch buckets.
inline void pad_v71_batch_tail(
    int n_active,
    int b_pad,
    float* out_tokens_39x64,
    float* out_cands_40x16,
    std::int32_t* out_cand_actions_40,
    std::int32_t* out_n_legal
) noexcept {
    if (b_pad <= n_active) {
        return;
    }
    const std::size_t start = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - start;
    if (out_tokens_39x64 != nullptr) {
        std::memset(
            out_tokens_39x64 + start * static_cast<std::size_t>(kV71TokenFloats),
            0,
            tail * static_cast<std::size_t>(kV71TokenFloats) * sizeof(float)
        );
    }
    if (out_cands_40x16 != nullptr) {
        float* p = out_cands_40x16 + start * static_cast<std::size_t>(kV71CandFloats);
        std::fill_n(p, tail * static_cast<std::size_t>(kV71CandFloats), -1.0F);
    }
    if (out_cand_actions_40 != nullptr) {
        std::int32_t* p = out_cand_actions_40 + start * static_cast<std::size_t>(kV71MaxLegalCands);
        std::fill_n(p, tail * static_cast<std::size_t>(kV71MaxLegalCands), -1);
    }
    if (out_n_legal != nullptr) {
        std::memset(out_n_legal + start, 0, tail * sizeof(std::int32_t));
    }
}

inline void pad_v71_batch_tail_bf16_i8(
    int n_active,
    int b_pad,
    mahcu::u16* out_tokens_bf16_39x64,
    mahcu::i8* out_cands_i8_40x16,
    std::int32_t* out_cand_actions_40,
    std::int32_t* out_n_legal
) noexcept {
    if (b_pad <= n_active) {
        return;
    }
    const std::size_t start = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - start;
    if (out_tokens_bf16_39x64 != nullptr) {
        std::memset(
            out_tokens_bf16_39x64 + start * static_cast<std::size_t>(kV71TokenFloats),
            0,
            tail * static_cast<std::size_t>(kV71TokenFloats) * sizeof(mahcu::u16)
        );
    }
    if (out_cands_i8_40x16 != nullptr) {
        std::memset(
            out_cands_i8_40x16 + start * static_cast<std::size_t>(kV71CandFloats),
            -1,
            tail * static_cast<std::size_t>(kV71CandFloats)
        );
    }
    if (out_cand_actions_40 != nullptr) {
        std::int32_t* p = out_cand_actions_40 + start * static_cast<std::size_t>(kV71MaxLegalCands);
        std::fill_n(p, tail * static_cast<std::size_t>(kV71MaxLegalCands), -1);
    }
    if (out_n_legal != nullptr) {
        std::memset(out_n_legal + start, 0, tail * sizeof(std::int32_t));
    }
}

// Reusable barrier-synchronized worker pool for zero-spawn multi-threaded batch encoding.
class V71EncoderPool {
public:
    explicit V71EncoderPool(int num_threads = 0)
        : n_(resolve_threads(num_threads)), start_b_(n_), done_b_(n_) {
        if (n_ > 1) {
            workers_.reserve(static_cast<std::size_t>(n_ - 1));
            for (int t = 1; t < n_; ++t) {
                workers_.emplace_back([this] {
                    while (true) {
                        start_b_.arrive_and_wait();
                        if (stop_.load(std::memory_order_acquire)) {
                            break;
                        }
                        run_loop();
                        done_b_.arrive_and_wait();
                    }
                });
            }
        }
    }

    ~V71EncoderPool() {
        if (n_ > 1) {
            stop_.store(true, std::memory_order_release);
            start_b_.arrive_and_wait();
            for (auto& w : workers_) {
                w.join();
            }
        }
    }

    V71EncoderPool(const V71EncoderPool&) = delete;
    V71EncoderPool& operator=(const V71EncoderPool&) = delete;

    void parallel_for(int total, int chunk, const std::function<void(int, int)>& fn) {
        if (total <= 0) {
            return;
        }
        const int eff_chunk = std::max(1, chunk);
        if (n_ <= 1 || total <= eff_chunk) {
            fn(0, total);
            return;
        }
        bool expected = false;
        if (!busy_.compare_exchange_strong(
                expected,
                true,
                std::memory_order_acq_rel,
                std::memory_order_acquire
            )) {
            throw std::logic_error("V71EncoderPool::parallel_for: concurrent reentrancy");
        }

        struct BusyGuard {
            std::atomic<bool>& flag;

            ~BusyGuard() {
                flag.store(false, std::memory_order_release);
            }
        } guard{busy_};

        fn_ = &fn;
        total_ = total;
        chunk_ = eff_chunk;
        first_exc_ = nullptr;
        next_.store(0, std::memory_order_relaxed);
        start_b_.arrive_and_wait();
        run_loop();
        done_b_.arrive_and_wait();
        if (first_exc_) {
            std::exception_ptr ex = first_exc_;
            first_exc_ = nullptr;
            std::rethrow_exception(ex);
        }
    }

    [[nodiscard]] int num_threads() const noexcept {
        return n_;
    }

    [[nodiscard]] static int resolve_threads(int req) noexcept {
        if (req > 0) {
            return req;
        }
        const unsigned int hw = std::thread::hardware_concurrency();
        return std::max(1, static_cast<int>(hw > 0U ? hw : 4U));
    }

private:
    void run_loop() noexcept {
        const int tot = total_;
        const int ch = chunk_;
        const auto* fn = fn_;
        try {
            while (true) {
                const int lo = next_.fetch_add(ch, std::memory_order_relaxed);
                if (lo >= tot) {
                    break;
                }
                const int hi = std::min(lo + ch, tot);
                (*fn)(lo, hi);
            }
        } catch (...) {
            next_.store(tot, std::memory_order_relaxed);
            const std::lock_guard<std::mutex> lock(exc_mu_);
            if (!first_exc_) {
                first_exc_ = std::current_exception();
            }
        }
    }

    int n_ = 1;
    std::barrier<> start_b_;
    std::barrier<> done_b_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> busy_{false};
    std::mutex exc_mu_;
    std::exception_ptr first_exc_{};
    std::atomic<int> next_{0};
    int total_ = 0;
    int chunk_ = 4;
    const std::function<void(int, int)>* fn_ = nullptr;
};

// Caller-supplied parallel executor overload (allows MahCuTpuPool to reuse its existing WorkPool
// with zero thread-spawn overhead).
template <typename ParallelForFn>
inline void encode_v71_batch_with_executor(
    const GameState* states,
    const mahcu::Tables& tables,
    const int* active_lanes,
    int n_active,
    float* out_tokens_39x64,
    float* out_cands_40x16,
    std::int32_t* out_cand_actions_40,
    std::int32_t* out_n_legal,
    ParallelForFn&& parallel_for_fn,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig{},
    int chunk = 4
) {
    if (n_active <= 0 || states == nullptr) {
        return;
    }
    parallel_for_fn(n_active, chunk, [&](int lo, int hi) {
        for (int i = lo; i < hi; ++i) {
            const int lane = (active_lanes != nullptr) ? active_lanes[i] : i;
            const auto iu = static_cast<std::size_t>(i);
            encode_v71_single(
                states[lane],
                tables,
                (out_tokens_39x64 != nullptr) ? (out_tokens_39x64 + iu * kV71TokenFloats) : nullptr,
                (out_cands_40x16 != nullptr) ? (out_cands_40x16 + iu * kV71CandFloats) : nullptr,
                (out_cand_actions_40 != nullptr) ? (out_cand_actions_40 + iu * kV71MaxLegalCands)
                                                 : nullptr,
                (out_n_legal != nullptr) ? (out_n_legal + iu) : nullptr,
                rules
            );
        }
    });
}

template <typename ParallelForFn>
inline void encode_v71_batch_bf16_i8_with_executor(
    const GameState* states,
    const mahcu::Tables& tables,
    const int* active_lanes,
    int n_active,
    mahcu::u16* out_tokens_bf16_39x64,
    mahcu::i8* out_cands_i8_40x16,
    std::int32_t* out_cand_actions_40,
    std::int32_t* out_n_legal,
    ParallelForFn&& parallel_for_fn,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig{},
    int chunk = 4
) {
    if (n_active <= 0 || states == nullptr) {
        return;
    }
    parallel_for_fn(n_active, chunk, [&](int lo, int hi) {
        for (int i = lo; i < hi; ++i) {
            const int lane = (active_lanes != nullptr) ? active_lanes[i] : i;
            const auto iu = static_cast<std::size_t>(i);
            encode_v71_single_bf16_i8(
                states[lane],
                tables,
                (out_tokens_bf16_39x64 != nullptr) ? (out_tokens_bf16_39x64 + iu * kV71TokenFloats)
                                                   : nullptr,
                (out_cands_i8_40x16 != nullptr) ? (out_cands_i8_40x16 + iu * kV71CandFloats)
                                                : nullptr,
                (out_cand_actions_40 != nullptr) ? (out_cand_actions_40 + iu * kV71MaxLegalCands)
                                                 : nullptr,
                (out_n_legal != nullptr) ? (out_n_legal + iu) : nullptr,
                rules
            );
        }
    });
}

// Multi-threaded host CPU batch encoder for Hydra 7.1.1 (exact ADR-V72-054 Ext-Slice 4 contract).
inline void encode_v71_batch_mt(
    const GameState* states,
    const mahcu::Tables& tables,
    const int* active_lanes,
    int n_active,
    float* out_tokens_39x64,
    float* out_cands_40x16,
    std::int32_t* out_cand_actions_40,
    std::int32_t* out_n_legal,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig{},
    int num_threads = 0
) {
    if (n_active <= 0 || states == nullptr) {
        return;
    }
    constexpr int kChunk = 4;
    const int max_t = V71EncoderPool::resolve_threads(num_threads);
    const int n_threads = std::min(max_t, (n_active + kChunk - 1) / kChunk);
    auto encode_range = [&](int lo, int hi) {
        for (int i = lo; i < hi; ++i) {
            const int lane = (active_lanes != nullptr) ? active_lanes[i] : i;
            const auto iu = static_cast<std::size_t>(i);
            encode_v71_single(
                states[lane],
                tables,
                (out_tokens_39x64 != nullptr) ? (out_tokens_39x64 + iu * kV71TokenFloats) : nullptr,
                (out_cands_40x16 != nullptr) ? (out_cands_40x16 + iu * kV71CandFloats) : nullptr,
                (out_cand_actions_40 != nullptr) ? (out_cand_actions_40 + iu * kV71MaxLegalCands)
                                                 : nullptr,
                (out_n_legal != nullptr) ? (out_n_legal + iu) : nullptr,
                rules
            );
        }
    };
    if (n_threads <= 1) {
        encode_range(0, n_active);
        return;
    }
    std::atomic<int> next_idx{0};
    auto worker = [&]() {
        while (true) {
            const int lo = next_idx.fetch_add(kChunk, std::memory_order_relaxed);
            if (lo >= n_active) {
                break;
            }
            encode_range(lo, std::min(lo + kChunk, n_active));
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(n_threads - 1));
    for (int t = 1; t < n_threads; ++t) {
        threads.emplace_back(worker);
    }
    worker();
    for (auto& th : threads) {
        th.join();
    }
}

inline void encode_v71_batch_bf16_i8_mt(
    const GameState* states,
    const mahcu::Tables& tables,
    const int* active_lanes,
    int n_active,
    mahcu::u16* out_tokens_bf16_39x64,
    mahcu::i8* out_cands_i8_40x16,
    std::int32_t* out_cand_actions_40,
    std::int32_t* out_n_legal,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig{},
    int num_threads = 0
) {
    if (n_active <= 0 || states == nullptr) {
        return;
    }
    constexpr int kChunk = 4;
    const int max_t = V71EncoderPool::resolve_threads(num_threads);
    const int n_threads = std::min(max_t, (n_active + kChunk - 1) / kChunk);
    auto encode_range = [&](int lo, int hi) {
        for (int i = lo; i < hi; ++i) {
            const int lane = (active_lanes != nullptr) ? active_lanes[i] : i;
            const auto iu = static_cast<std::size_t>(i);
            encode_v71_single_bf16_i8(
                states[lane],
                tables,
                (out_tokens_bf16_39x64 != nullptr) ? (out_tokens_bf16_39x64 + iu * kV71TokenFloats)
                                                   : nullptr,
                (out_cands_i8_40x16 != nullptr) ? (out_cands_i8_40x16 + iu * kV71CandFloats)
                                                : nullptr,
                (out_cand_actions_40 != nullptr) ? (out_cand_actions_40 + iu * kV71MaxLegalCands)
                                                 : nullptr,
                (out_n_legal != nullptr) ? (out_n_legal + iu) : nullptr,
                rules
            );
        }
    };
    if (n_threads <= 1) {
        encode_range(0, n_active);
        return;
    }
    std::atomic<int> next_idx{0};
    auto worker = [&]() {
        while (true) {
            const int lo = next_idx.fetch_add(kChunk, std::memory_order_relaxed);
            if (lo >= n_active) {
                break;
            }
            encode_range(lo, std::min(lo + kChunk, n_active));
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(n_threads - 1));
    for (int t = 1; t < n_threads; ++t) {
        threads.emplace_back(worker);
    }
    worker();
    for (auto& th : threads) {
        th.join();
    }
}

}  // namespace hydra3::tpu_ext
