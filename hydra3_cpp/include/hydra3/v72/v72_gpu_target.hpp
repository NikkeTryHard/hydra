#pragma once

#include <cstdint>
#include <string_view>

namespace hydra3::v72 {

// Explicit hardware GPU target for Hydra3 v7.2.
// Hydra3 v7.2 refuses to execute until the caller explicitly selects an exact GPU target
// matching the physical CUDA device(s) — zero implicit fallback, zero env-var overrides.
enum class V72GpuTarget : std::uint8_t {
    Unset = 0,
    Rtx5070 = 1,  // NVIDIA GeForce RTX 5070 (GB205, sm_120, 48 SMs, 48 MiB L2)
    RtxPro6000 = 2,  // NVIDIA RTX PRO 6000 (Blackwell G4, sm_120, >=128 SMs)
    Gh200 = 3,  // NVIDIA GH200 Grace Hopper (sm_90a, >=90 GiB HBM3)
    H100 = 4,  // NVIDIA H100 (sm_90a, >=70 GiB HBM3)
};

// Parse exact CLI target name ("rtx5070" | "rtxpro6000" | "gh200" | "h100").
// Throws std::invalid_argument on empty or unknown names.
[[nodiscard]] V72GpuTarget v72_gpu_target_from_name(std::string_view name);

// Canonical lowercase CLI name for a V72GpuTarget ("unset" when Unset).
[[nodiscard]] const char* v72_gpu_target_name(V72GpuTarget target) noexcept;

// Detect the exact supported V72GpuTarget for CUDA device `dev` (-1 => current device).
// Throws std::runtime_error if the hardware is unrecognized (no generic fallback).
[[nodiscard]] V72GpuTarget v72_detect_exact_gpu_target(int dev = -1);

// Select and lock the active GPU target after proving the physical CUDA device matches it.
// Throws std::invalid_argument if target == Unset or std::runtime_error on hardware mismatch.
void v72_select_gpu_target(V72GpuTarget target);

// Parse `name` and lock the active GPU target (throws crisp error when empty/unknown/mismatched).
void v72_select_gpu_target_by_name(std::string_view name);

// Return the explicitly selected GPU target; throws std::runtime_error if Unset.
[[nodiscard]] V72GpuTarget v72_require_gpu_target();

// Reset selected target to Unset (strictly for unit-testing fail-fast enforcement).
void v72_reset_gpu_target_for_tests() noexcept;

}  // namespace hydra3::v72
