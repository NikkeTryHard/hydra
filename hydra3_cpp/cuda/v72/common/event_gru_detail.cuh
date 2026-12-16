#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/event_gru.hpp"

namespace hydra3::v72::detail {

inline constexpr int kDim = 128;
inline constexpr int kConvK = 5;
inline constexpr int kMaxLen = 72;
inline constexpr int kToks = 39;
inline constexpr int kMB = 16;  // Samples processed in lockstep per CTA (4 groups x 4).
inline constexpr int kGroups = 4;
inline constexpr int kMBPerGroup = 4;

inline constexpr int kOffSeat = 0;  // 4
inline constexpr int kOffKind = 4;  // 10
inline constexpr int kOffTile = 14;  // 38 (0..36 + 37=none)
inline constexpr int kOffTurn = 52;  // 8
inline constexpr int kOffPostRii = 60;  // 2
inline constexpr int kOffChiGeom = 62;  // 4 (0=non-chi, 1=lo, 2=mid, 3=hi)

__device__ __forceinline__ float sigmoidf_fast(float x) noexcept {
    return 1.0F / (1.0F + __expf(-x));
}

__device__ __forceinline__ float siluf_fast(float x) noexcept {
    return x * sigmoidf_fast(x);
}

__device__ __forceinline__ float dsilu_from_x(float x) noexcept {
    const float s = sigmoidf_fast(x);
    return s * (1.0F + x * (1.0F - s));
}

__device__ __forceinline__ int tile37_to_face(std::uint32_t t37) noexcept {
    if (t37 < 34U) {
        return static_cast<int>(t37);
    }
    if (t37 == 34U) {
        return 4;
    }
    if (t37 == 35U) {
        return 13;
    }
    if (t37 == 36U) {
        return 22;
    }
    return -1;
}

__device__ __forceinline__ void unpack_event(
    std::uint32_t packed,
    int& rel_seat,
    int& kind,
    int& tile37,
    int& post_rii,
    int& turn_b,
    int& chi_geom
) noexcept {
    rel_seat = static_cast<int>(packed & 3U);
    kind = static_cast<int>((packed >> 2U) & 15U);
    tile37 = static_cast<int>((packed >> 6U) & 63U);
    post_rii = static_cast<int>((packed >> 12U) & 1U);
    turn_b = static_cast<int>((packed >> 13U) & 7U);
    const int meld_lo = static_cast<int>((packed >> 16U) & 63U);
    if (kind > 9) {
        kind = 0;
    }
    if (tile37 > 37) {
        tile37 = 37;
    }
    chi_geom = 0;
    if (kind == 3) {  // kPubEvChi == 3U: disambiguate 345 vs 456 vs 567 around called tile
        const int face = tile37_to_face(static_cast<std::uint32_t>(tile37));
        const int diff = face - meld_lo;
        if (face >= 0 && face < 27 && meld_lo >= 0 && meld_lo < 27 && diff >= 0 && diff <= 2) {
            chi_geom = diff + 1;
        }
    }
}

__device__ __forceinline__ float load_event_emb(
    const float* __restrict__ emb,
    int rel_seat,
    int kind,
    int tile37,
    int post_rii,
    int turn_b,
    int chi_geom,
    int d
) noexcept {
    if (kind == 0) {
        return 0.0F;
    }
    return emb[(kOffSeat + rel_seat) * kDim + d] + emb[(kOffKind + kind) * kDim + d] +
        emb[(kOffTile + tile37) * kDim + d] + emb[(kOffTurn + turn_b) * kDim + d] +
        emb[(kOffPostRii + post_rii) * kDim + d] + emb[(kOffChiGeom + chi_geom) * kDim + d];
}

inline cublasComputeType_t gru_compute_type(bool allow_tf32) noexcept {
    return allow_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
}

inline void check_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

inline void check_cublas(cublasStatus_t st, const char* tag) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(tag) + ": cublas error " + std::to_string(st));
    }
}

}  // namespace hydra3::v72::detail
