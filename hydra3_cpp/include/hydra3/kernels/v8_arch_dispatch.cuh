#pragma once

#include <cstdint>

// Device preprocessor PTX guards (HYDRA3_V8_SM90A, HYDRA3_V8_SM120A,
// HYDRA3_V8_HAS_PDL, HYDRA3_V8_HAS_TMA_CTA) live in cuda/detail/v8_ptx_guards.cuh
// so host-facing headers stay macro-free for clang-tidy.
#if defined(__CUDACC__)
#include "../../../cuda/detail/v8_ptx_guards.cuh"
#endif

namespace hydra3::kernels::v8 {

enum class V8Arch : std::uint8_t {
    Fallback = 0,
    Sm90a = 1,
    Sm120a = 2,
};

enum class V8Fp8ScaleGranularity : std::uint8_t {
    Native = 0,
    Block1x128Parity = 1,
};

// Cross-arch UE8M0 clamp bounds ([2^-126, 2^+126]). Both scale and inv_scale
// remain normal IEEE FP32 even under --ftz=true, guaranteeing branchless bit
// parity between sm_90a __uint_as_float(uint32_t(e) << 23U) and sm_120a
// mma.sync.kind::mxf8f6f4 hardware decoding (zero blocks emit fp8=0, e=127).
inline constexpr std::uint8_t kV8Ue8m0Min = 1U;
inline constexpr std::uint8_t kV8Ue8m0Max = 253U;
inline constexpr std::uint8_t kV8Ue8m0One = 127U;

// Usable dynamic shared memory ceilings per CTA (bytes).
inline constexpr int kV8Sm90aOptInSmemBytes = 232448;
inline constexpr int kV8Sm120aMaxCtaSmemBytes = 101376;

inline constexpr int kV8LargeL2ThresholdBytes = 96 * 1024 * 1024;

struct V8DeviceCaps {
    V8Arch arch = V8Arch::Fallback;
    int sm_count = 0;
    int l2_bytes = 0;
    int max_optin_smem_bytes = 0;
    int default_b_micro = 64;
    bool supports_cluster_2x1 = false;
    bool supports_pdl = false;
};

[[nodiscard]] constexpr V8DeviceCaps make_v8_device_caps(
    int cc_major,
    int cc_minor,
    int sm_count,
    int l2_bytes,
    int max_optin_smem_bytes
) noexcept {
    const int cc = cc_major * 10 + cc_minor;
    V8DeviceCaps caps{};
    caps.sm_count = sm_count;
    caps.l2_bytes = l2_bytes;
    caps.max_optin_smem_bytes = max_optin_smem_bytes;
    if (cc == 90) {
        caps.arch = V8Arch::Sm90a;
        caps.default_b_micro = 64;
        caps.supports_cluster_2x1 = true;
        caps.supports_pdl = true;
    } else if (cc >= 120 && cc < 130) {
        caps.arch = V8Arch::Sm120a;
        caps.default_b_micro = (l2_bytes >= kV8LargeL2ThresholdBytes) ? 128 : 64;
        caps.supports_cluster_2x1 = false;
        caps.supports_pdl = true;
    } else {
        caps.arch = V8Arch::Fallback;
        caps.default_b_micro = 64;
        caps.supports_cluster_2x1 = false;
        caps.supports_pdl = (cc >= 90);
    }
    return caps;
}

[[nodiscard]] constexpr int ceil_align_int(int value, int align) noexcept {
    if (value <= 0 || align <= 1) {
        return value > 0 ? value : 0;
    }
    return ((value + align - 1) / align) * align;
}

// Runtime CUDA device capability query (implemented in Slice 2A dispatcher TU).
// Maps cc==90 -> Sm90a (default_b_micro=64 on 50 MB L2 H100, cluster_2x1=true),
// cc==120 -> Sm120a (default_b_micro=64 on <=48 MB L2 RTX 5070, 128 on >=96 MB
// L2 RTX PRO 6000, cluster_2x1=false), and other arches -> Fallback.
[[nodiscard]] V8DeviceCaps query_v8_device_caps() noexcept;

}  // namespace hydra3::kernels::v8
