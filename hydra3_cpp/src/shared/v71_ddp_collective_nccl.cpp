#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "v71_ddp_collective_internal.hpp"

namespace hydra3::v71::ddp_collective_detail {

[[nodiscard]] int resolve_nccl_ctas(int max_ctas) noexcept {
    const char* const env = std::getenv("HYDRA3_NCCL_CTAS");
    if (env == nullptr || env[0] == '\0') {
        return max_ctas;
    }
    const std::string_view sv(env);
    int parsed = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
    if (ec == std::errc{} && ptr == (sv.data() + sv.size()) && parsed >= 0) {
        return parsed;
    }
    return max_ctas;
}

void abort_or_destroy_comms(
    const NcclApi& api,
    std::span<const int> devs,
    std::vector<ncclComm_t>& comms
) noexcept {
    for (std::size_t r = 0U; r < comms.size(); ++r) {
        if (comms[r] != nullptr) {
            if (r < devs.size()) {
                (void)cudaSetDevice(devs[r]);
            }
            if (api.comm_abort != nullptr) {
                (void)api.comm_abort(comms[r]);
            } else if (api.comm_destroy != nullptr) {
                (void)api.comm_destroy(comms[r]);
            }
            comms[r] = nullptr;
        }
    }
}

[[nodiscard]] ConfigInitStatus try_init_comms_with_config(
    const NcclApi& api,
    int nccl_ver,
    std::span<const int> devs,
    int ctas,
    std::vector<ncclComm_t>& comms
) noexcept {
    if (ctas <= 0 || nccl_ver < kNcclMinConfigVersion || api.get_unique_id == nullptr ||
        api.comm_init_rank_config == nullptr) {
        return ConfigInitStatus::FallbackToInitAll;
    }
    for (const int dev : devs) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return ConfigInitStatus::FallbackToInitAll;
        }
    }
    NcclUniqueId uid{};
    if (api.get_unique_id(&uid) != kNcclSuccess) {
        return ConfigInitStatus::FallbackToInitAll;
    }
    NcclConfigV229 cfg{};
    cfg.version =
        std::min<unsigned int>(static_cast<unsigned int>(nccl_ver), kNcclStructMaxVersion);
    cfg.min_ctas = ctas;
    cfg.max_ctas = ctas;

    if (api.group_start() != kNcclSuccess) {
        return ConfigInitStatus::FallbackToInitAll;
    }
    const int n_ranks = static_cast<int>(devs.size());
    int rank_rc = kNcclSuccess;
    int queued_ranks = 0;
    for (int r = 0; r < n_ranks; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        if (cudaSetDevice(devs[ru]) != cudaSuccess) {
            (void)cudaGetLastError();
            rank_rc = 1;
            break;
        }
        rank_rc = api.comm_init_rank_config(&comms[ru], n_ranks, uid, r, &cfg);
        if (rank_rc != kNcclSuccess) {
            break;
        }
        ++queued_ranks;
    }
    if (rank_rc != kNcclSuccess) {
        // Calling ncclGroupEnd() after queuing 1..n_ranks-1 ranks can hang NCCL bootstrap
        // waiting indefinitely for the missing peers. Only close an empty group (r == 0).
        if (queued_ranks == 0) {
            (void)api.group_end();
            abort_or_destroy_comms(api, devs, comms);
            return ConfigInitStatus::FallbackToInitAll;
        }
        abort_or_destroy_comms(api, devs, comms);
        return ConfigInitStatus::FailedPartialGroup;
    }
    const int end_rc = api.group_end();
    if (end_rc == kNcclSuccess) {
        return ConfigInitStatus::Succeeded;
    }
    abort_or_destroy_comms(api, devs, comms);
    return ConfigInitStatus::FallbackToInitAll;
}

void nccl_check(const NcclApi& api, int rc, const char* what) {
    if (rc != kNcclSuccess) {
        const char* const msg = (api.get_error_string != nullptr) ? api.get_error_string(rc) : "";
        throw std::runtime_error(
            std::string(what) + " failed (nccl rc=" + std::to_string(rc) +
            "): " + (msg != nullptr ? msg : "unknown")
        );
    }
}

[[nodiscard]] bool all_distinct(std::span<const int> ids) noexcept {
    for (std::size_t i = 0U; i < ids.size(); ++i) {
        for (std::size_t j = i + 1U; j < ids.size(); ++j) {
            if (ids[i] == ids[j]) {
                return false;
            }
        }
    }
    return true;
}

void sum_host_f32_parallel(std::vector<float*>& slots, std::size_t world, std::size_t numel) {
    if (world <= 1U || numel == 0U) {
        return;
    }
    constexpr std::size_t kParallelThreshold = 262144U;
    const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
    const std::size_t n_threads = (numel >= kParallelThreshold)
        ? std::min<std::size_t>(static_cast<std::size_t>(hw), 8U)
        : 1U;
    auto worker = [&](std::size_t begin, std::size_t end) noexcept {
        float* const dst = slots[0];
        for (std::size_t r = 1U; r < world; ++r) {
            const float* const src = slots[r];
            for (std::size_t i = begin; i < end; ++i) {
                dst[i] += src[i];
            }
        }
    };
    if (n_threads <= 1U) {
        worker(0U, numel);
        return;
    }
    std::vector<std::jthread> pool;
    pool.reserve(n_threads - 1U);
    const std::size_t chunk = (numel + n_threads - 1U) / n_threads;
    for (std::size_t t = 1U; t < n_threads; ++t) {
        const std::size_t b = std::min(t * chunk, numel);
        const std::size_t e = std::min(b + chunk, numel);
        if (b < e) {
            pool.emplace_back(worker, b, e);
        }
    }
    worker(0U, std::min(chunk, numel));
}

}  // namespace hydra3::v71::ddp_collective_detail
