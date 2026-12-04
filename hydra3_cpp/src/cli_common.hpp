#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/io_corpus.hpp"
#include "hydra3/kernels.cuh"
#include "mahcu/tables_io.hpp"

namespace hydra3::cli {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept;

void fast_shuffle_u32(std::uint32_t* data, std::size_t n, std::uint64_t seed) noexcept;
[[nodiscard]] std::string json_escape(std::string_view s);
[[nodiscard]] std::vector<std::string> expand_args(std::span<char*> raw_args);

[[nodiscard]] std::string_view require_arg(
    const std::vector<std::string>& args,
    std::size_t& idx,
    const char* flag
);
[[nodiscard]] int parse_pos_int(std::string_view val, const char* flag);
[[nodiscard]] std::uint64_t parse_u64(std::string_view val, const char* flag);
[[nodiscard]] float parse_pos_float(std::string_view val, const char* flag);
[[nodiscard]] bool parse_precision_fp8(std::string_view val);

[[nodiscard]] std::filesystem::path generation_record_path(
    const std::filesystem::path& base,
    std::uint64_t generation,
    int total_generations
);
[[nodiscard]] mahcu::TableSet load_mahcu_tables(const std::string& tables_dir);

struct RolloutArchiveBuffers {
    hydra3::GpuArena arena;
    hydra3::kernels::EpisodeAppendViews ep{};
    hydra3::kernels::ArchiveGatherSrc gather{};
    hydra3::H3CorpGpuViews corp{};
    float* d_target = nullptr;
    std::int32_t* d_scores4 = nullptr;
    std::uint8_t* d_ranks4 = nullptr;
    std::uint32_t* d_cursors = nullptr;
    std::uint32_t cap_dec = 0U;
    std::uint32_t cap_act = 0U;

    RolloutArchiveBuffers(
        int games,
        std::uint32_t cap_dec_in,
        std::uint32_t cap_act_in,
        bool pack_tokens = true
    );
    void reset_cursors_async(cudaStream_t stream) const;
};

template <typename T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(std::size_t count) : count_(count) {
        if (count_ > 0U) {
            hydra3::cuda_check(
                cudaHostAlloc(
                    reinterpret_cast<void**>(&ptr_),
                    count_ * sizeof(T),
                    cudaHostAllocDefault
                ),
                "PinnedBuffer cudaHostAlloc"
            );
        }
    }

    ~PinnedBuffer() {
        if (ptr_ != nullptr) {
            (void)cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
    }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&&) = delete;
    PinnedBuffer& operator=(PinnedBuffer&&) = delete;

    [[nodiscard]] T* data() const noexcept {
        return ptr_;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return count_;
    }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0U;
};

void print_usage();
int cmd_init(const std::vector<std::string>& args);
int cmd_eval(const std::vector<std::string>& args);
int cmd_ppo(const std::vector<std::string>& args);
int cmd_bc(const std::vector<std::string>& args);
int cmd_bench(const std::vector<std::string>& args);

}  // namespace hydra3::cli
