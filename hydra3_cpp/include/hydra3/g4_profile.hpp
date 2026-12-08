#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hydra3 {

inline constexpr int kG4MinSmCount = 128;
inline constexpr std::size_t kG4MinL2Bytes = std::size_t{96U} * 1024U * 1024U;
inline constexpr std::size_t kG4LargeVramThresholdBytes = std::size_t{24U} * 1024U * 1024U * 1024U;
inline constexpr int kDatacenterMinSmCount = 108;
inline constexpr std::size_t kDatacenterMinVramBytes = std::size_t{48U} * 1024U * 1024U * 1024U;

enum class GpuArchTier : std::uint8_t {
    Generic = 0,  // RTX 5070 / consumer sm_120 / fallback
    // RTX PRO 6000 G4 (sm_120a, >=128 SMs, >=96 MiB L2) or HYDRA3_FORCE_G4_PROFILE=1
    BlackwellG4 = 1,
    HopperH100 = 2,  // Hopper H100 (sm_90a, cc_major == 9)
};

struct DeviceProfile {
    int sm_count = 48;
    int cc_major = 0;
    int cc_minor = 0;
    std::size_t l2_bytes = std::size_t{48U} * 1024U * 1024U;
    std::size_t max_persist_l2_bytes = 0U;
    std::size_t max_window_bytes = 0U;
    std::size_t total_vram_bytes = 0U;
    GpuArchTier arch_tier = GpuArchTier::Generic;
    bool has_large_l2 = false;
    bool has_large_vram = false;
    bool is_g4 = false;
    bool is_h100 = false;
    bool forced_g4_env = false;

    int enc_train_chunk_w512 = 256;
    int enc_rollout_chunk_w512 = 128;
    unsigned int grid_scale_sm = 48U;
    std::size_t cublas_ws_bytes = std::size_t{32U} * 1024U * 1024U;
    std::size_t cublas_splitk_max_ws = 0U;
    int cublas_splitk_sweep_lim = 4;
    int cublas_splitk_min_k = 4096;
    bool cublas_use_g4_splitk_grid = false;
    bool cublas_use_h100_splitk_grid = false;
    bool cublas_probe_hopper_clusters = false;
    bool cublas_probe_inplace_dw = false;
    int h100_enc_strip_batch = 0;
    std::size_t init_perm_cap = std::size_t{2U} * 1024U * 1024U;
    bool enable_w512_attnres_l2_persist = false;
    bool use_wide_bucket_steps = false;
    int anchor_chunk_b = 1024;
    int anchor_cand_cap = 16384;

    [[nodiscard]] constexpr unsigned int sm_grid(unsigned int mult) const noexcept {
        return grid_scale_sm * mult;
    }

    [[nodiscard]] constexpr int sm_grid_i(int mult) const noexcept {
        return static_cast<int>(grid_scale_sm) * mult;
    }
};

[[nodiscard]] constexpr DeviceProfile make_device_profile(
    int sm_count,
    std::size_t l2_bytes,
    std::size_t max_persist_l2_bytes,
    std::size_t max_window_bytes,
    std::size_t total_vram_bytes,
    bool force_g4_env = false,
    int cc_major = 0,
    int cc_minor = 0
) noexcept {
    DeviceProfile p{};
    p.sm_count = (sm_count > 0) ? sm_count : 48;
    p.cc_major = cc_major;
    p.cc_minor = cc_minor;
    p.l2_bytes = l2_bytes;
    p.max_persist_l2_bytes = max_persist_l2_bytes;
    p.max_window_bytes = max_window_bytes;
    p.total_vram_bytes = total_vram_bytes;
    p.is_h100 = (cc_major == 9);
    const bool large_l2 = (l2_bytes >= kG4MinL2Bytes);
    const bool large_vram = (total_vram_bytes >= kG4LargeVramThresholdBytes);
    p.has_large_l2 = large_l2;
    p.has_large_vram = large_vram;
    const bool native_datacenter =
        (p.sm_count >= kDatacenterMinSmCount) && (total_vram_bytes >= kDatacenterMinVramBytes);
    const bool native_g4 = ((p.sm_count >= kG4MinSmCount) && large_l2) || native_datacenter;
    p.is_g4 = native_g4 || force_g4_env;
    p.forced_g4_env = !native_g4 && force_g4_env;
    if (p.is_h100) {
        p.arch_tier = GpuArchTier::HopperH100;
    } else if (p.is_g4) {
        p.arch_tier = GpuArchTier::BlackwellG4;
    } else {
        p.arch_tier = GpuArchTier::Generic;
    }
    if (!p.is_g4) {
        return p;
    }
    p.enc_train_chunk_w512 = (large_l2 && large_vram) ? 1024 : (large_l2 ? 512 : 256);
    p.enc_rollout_chunk_w512 = large_l2 ? 256 : 128;
    p.grid_scale_sm = static_cast<unsigned int>(p.sm_count);
    p.cublas_ws_bytes =
        large_vram ? (std::size_t{128U} * 1024U * 1024U) : (std::size_t{32U} * 1024U * 1024U);
    // Keep COMPUTE_TYPE split-K partials well inside 50 MiB L2 on H100 (16 MiB <= 32% L2, avoiding
    // the 8.25 MiB ff0/ff2 sk=3 cliff at mb=1024 while multi-pass heuristics prefer zero-ws _badd_).
    p.cublas_splitk_max_ws = p.is_h100
        ? (std::size_t{16U} * 1024U * 1024U)
        : ((!large_l2 && large_vram)
               ? ((l2_bytes > 0U) ? (l2_bytes / 2U) : (std::size_t{24U} * 1024U * 1024U))
               : 0U);
    p.cublas_splitk_sweep_lim = 8;
    p.cublas_splitk_min_k = 2048;
    p.cublas_use_g4_splitk_grid = !p.is_h100;
    p.cublas_use_h100_splitk_grid = p.is_h100;
    p.cublas_probe_hopper_clusters = p.is_h100;
    p.cublas_probe_inplace_dw = true;
    p.h100_enc_strip_batch = 0;
    p.init_perm_cap =
        large_vram ? (std::size_t{8U} * 1024U * 1024U) : (std::size_t{2U} * 1024U * 1024U);
    p.enable_w512_attnres_l2_persist = large_l2;
    p.use_wide_bucket_steps = true;
    p.anchor_chunk_b = large_vram ? 2048 : 1024;
    p.anchor_cand_cap = large_vram ? 32768 : 16384;
    return p;
}

[[nodiscard]] const DeviceProfile& query_device_profile() noexcept;

/// Reserve SMs on Hopper DDP (`world > 1`) for concurrent NCCL CTAs so persistent
/// backward kernels do not spill into a 2nd wave (`sm_eff = sm_count - reserved`).
void set_h100_ddp_reserved_sms(int count) noexcept;
[[nodiscard]] int query_h100_ddp_reserved_sms() noexcept;

struct ScopedH100DdpReservedSms {
    int prev = 0;

    explicit ScopedH100DdpReservedSms(int count) noexcept : prev(query_h100_ddp_reserved_sms()) {
        set_h100_ddp_reserved_sms(count);
    }

    ~ScopedH100DdpReservedSms() noexcept {
        set_h100_ddp_reserved_sms(prev);
    }

    ScopedH100DdpReservedSms(const ScopedH100DdpReservedSms&) = delete;
    ScopedH100DdpReservedSms& operator=(const ScopedH100DdpReservedSms&) = delete;
    ScopedH100DdpReservedSms(ScopedH100DdpReservedSms&&) = delete;
    ScopedH100DdpReservedSms& operator=(ScopedH100DdpReservedSms&&) = delete;
};

/// Returns the main training stream priority:
/// - Non-G4: `greatest_pri`
/// - G4 (non-H100): one step below `greatest_pri` so `aux_stream_` (`greatest_pri`) outranks main
/// - H100: two steps below `greatest_pri` so 3-tier `nccl_s (-5) > aux_stream_ (-4) > train_s (-3)`
[[nodiscard]] inline int main_train_stream_priority(int least_pri, int greatest_pri) noexcept {
    const DeviceProfile& p = query_device_profile();
    if (!p.is_g4) {
        return greatest_pri;
    }
    return std::min(least_pri, greatest_pri + (p.is_h100 ? 2 : 1));
}

[[nodiscard]] inline int aux_train_stream_priority(int least_pri, int greatest_pri) noexcept {
    const DeviceProfile& p = query_device_profile();
    return p.is_h100 ? std::min(least_pri, greatest_pri + 1) : greatest_pri;
}

}  // namespace hydra3
