#pragma once

#include <cmath>
#include <cstdint>

#include "hydra3/kernels/v8_belief_cd1.cuh"

#if defined(__CUDACC__)
#include "v8_ptx_guards.cuh"
#define HYDRA3_CD1_HD __host__ __device__ __forceinline__
#else
#define HYDRA3_CD1_HD inline
#endif

namespace hydra3::kernels::v8::detail {

inline constexpr int kCd1WarpSize = 32;
inline constexpr int kCd1WarpsPerCta = 4;
inline constexpr int kCd1BlockThreads = kCd1WarpSize * kCd1WarpsPerCta;
inline constexpr int kCd1SecondColCutoff = kCd1Faces37 - kCd1WarpSize;
inline constexpr unsigned kCd1FullWarpMask = 0xFFFFFFFFU;
inline constexpr float kCd1NegMax = -3.402823466e+38f;
inline constexpr float kCd1MinEps = 1.0e-30f;

static_assert(kCd1BlockThreads == 128);
static_assert(kCd1SecondColCutoff == 5);

template <typename Real>
struct SchurSystem4x4 {
    Real s00 = Real(0);
    Real s01 = Real(0);
    Real s02 = Real(0);
    Real s03 = Real(0);
    Real s11 = Real(0);
    Real s12 = Real(0);
    Real s13 = Real(0);
    Real s22 = Real(0);
    Real s23 = Real(0);
    Real s33 = Real(0);
    Real b0 = Real(0);
    Real b1 = Real(0);
    Real b2 = Real(0);
    Real b3 = Real(0);
};

template <typename Real>
struct SchurSolution4 {
    Real x0 = Real(0);
    Real x1 = Real(0);
    Real x2 = Real(0);
    Real x3 = Real(0);
};

// Builds the 4x4 Tikhonov-damped weighted-Laplacian Schur system from the 6
// strictly upper-triangular off-diagonals (s01..s23 <= 0) and 4 RHS terms.
// Exact diagonal identity S_ii = -sum_{k!=i} S_ik guarantees positive
// semi-definiteness across all connected-component counts k_comp in {1..4}.
template <typename Real>
HYDRA3_CD1_HD SchurSystem4x4<Real> make_laplacian_schur4(
    Real s01,
    Real s02,
    Real s03,
    Real s12,
    Real s13,
    Real s23,
    Real b0,
    Real b1,
    Real b2,
    Real b3,
    Real damp
) noexcept {
    SchurSystem4x4<Real> sys{};
    sys.s01 = s01;
    sys.s02 = s02;
    sys.s03 = s03;
    sys.s12 = s12;
    sys.s13 = s13;
    sys.s23 = s23;
    sys.s00 = -(s01 + s02 + s03) + damp;
    sys.s11 = -(s01 + s12 + s13) + damp;
    sys.s22 = -(s02 + s12 + s23) + damp;
    sys.s33 = -(s03 + s13 + s23) + damp;
    sys.b0 = b0;
    sys.b1 = b1;
    sys.b2 = b2;
    sys.b3 = b3;
    return sys;
}

template <typename Real>
HYDRA3_CD1_HD Real cd1_safe_sqrt(Real x) noexcept {
    const Real floor_val = Real(1.0e-30);
    const Real clamped = (x > floor_val) ? x : floor_val;
#if defined(__CUDA_ARCH__)
    return sqrtf(static_cast<float>(clamped));
#else
    return std::sqrt(clamped);
#endif
}

// Fully unrolled scalar 4x4 Cholesky solver (zero local arrays -> STACK: 0).
template <typename Real>
HYDRA3_CD1_HD SchurSolution4<Real> solve_spd_4x4_cholesky(
    const SchurSystem4x4<Real>& sys
) noexcept {
    const Real l00 = cd1_safe_sqrt(sys.s00);
    const Real inv00 = Real(1) / l00;

    const Real l10 = sys.s01 * inv00;
    const Real l11 = cd1_safe_sqrt(sys.s11 - l10 * l10);
    const Real inv11 = Real(1) / l11;

    const Real l20 = sys.s02 * inv00;
    const Real l21 = (sys.s12 - l20 * l10) * inv11;
    const Real l22 = cd1_safe_sqrt(sys.s22 - l20 * l20 - l21 * l21);
    const Real inv22 = Real(1) / l22;

    const Real l30 = sys.s03 * inv00;
    const Real l31 = (sys.s13 - l30 * l10) * inv11;
    const Real l32 = (sys.s23 - l30 * l20 - l31 * l21) * inv22;
    const Real l33 = cd1_safe_sqrt(sys.s33 - l30 * l30 - l31 * l31 - l32 * l32);
    const Real inv33 = Real(1) / l33;

    const Real y0 = sys.b0 * inv00;
    const Real y1 = (sys.b1 - l10 * y0) * inv11;
    const Real y2 = (sys.b2 - l20 * y0 - l21 * y1) * inv22;
    const Real y3 = (sys.b3 - l30 * y0 - l31 * y1 - l32 * y2) * inv33;

    SchurSolution4<Real> sol{};
    sol.x3 = y3 * inv33;
    sol.x2 = (y2 - l32 * sol.x3) * inv22;
    sol.x1 = (y1 - l21 * sol.x2 - l31 * sol.x3) * inv11;
    sol.x0 = (y0 - l10 * sol.x1 - l20 * sol.x2 - l30 * sol.x3) * inv00;
    return sol;
}

#if defined(__CUDACC__)

__device__ __forceinline__ float cd1_warp_reduce_sum(float val) noexcept {
    val += __shfl_xor_sync(kCd1FullWarpMask, val, 16);
    val += __shfl_xor_sync(kCd1FullWarpMask, val, 8);
    val += __shfl_xor_sync(kCd1FullWarpMask, val, 4);
    val += __shfl_xor_sync(kCd1FullWarpMask, val, 2);
    val += __shfl_xor_sync(kCd1FullWarpMask, val, 1);
    return val;
}

__device__ __forceinline__ float cd1_warp_reduce_max(float val) noexcept {
    val = fmaxf(val, __shfl_xor_sync(kCd1FullWarpMask, val, 16));
    val = fmaxf(val, __shfl_xor_sync(kCd1FullWarpMask, val, 8));
    val = fmaxf(val, __shfl_xor_sync(kCd1FullWarpMask, val, 4));
    val = fmaxf(val, __shfl_xor_sync(kCd1FullWarpMask, val, 2));
    val = fmaxf(val, __shfl_xor_sync(kCd1FullWarpMask, val, 1));
    return val;
}

#endif  // defined(__CUDACC__)

}  // namespace hydra3::kernels::v8::detail

#undef HYDRA3_CD1_HD
