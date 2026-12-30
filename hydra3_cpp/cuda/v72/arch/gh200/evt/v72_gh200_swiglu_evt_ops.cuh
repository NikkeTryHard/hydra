#pragma once

#include "v72_gh200_swiglu_evt_deps.cuh"

namespace hydra3::v72::gh200::evt_detail {

inline constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;
inline constexpr int kMaxCachedDevs = 16;

using TilePP64x128 = cute::Shape<cute::_64, cute::_128, cute::_64>;
using TilePP128 = cute::Shape<cute::_128, cute::_128, cute::_64>;
using TileCoop128 = cute::Shape<cute::_128, cute::_128, cute::_64>;
using TileCoop256 = cute::Shape<cute::_256, cute::_128, cute::_64>;
using EpiTile64x64 = cute::Shape<cute::_64, cute::_64>;
using Cluster2x1x1 = cute::Shape<cute::_2, cute::_1, cute::_1>;
using Cluster1x1x1 = cute::Shape<cute::_1, cute::_1, cute::_1>;

__device__ __forceinline__ float sigmoidf_fast(float x) noexcept {
    return __frcp_rn(1.0F + __expf(-x));
}

// SwiGLU forward compute op: silu(gate) * up (matches v72_swiglu_fwd_vec8_kernel bit-for-bit).
template <class T>
struct V72Gh200SwiGluFwdOp {
    __device__ __forceinline__ T operator()(T g, T u) const noexcept {
        const float gf = static_cast<float>(g);
        const float uf = static_cast<float>(u);
        return static_cast<T>(gf * sigmoidf_fast(gf) * uf);
    }
};

template <class T, int N>
struct V72Gh200SwiGluFwdOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& g,
        const cutlass::Array<T, N>& u
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float gf = static_cast<float>(g[i]);
            const float uf = static_cast<float>(u[i]);
            out[i] = static_cast<T>(gf * sigmoidf_fast(gf) * uf);
        }
        return out;
    }
};

// Shared sigmoid(gate) op for SwiGLU backward DAG (1 expf + 1 rcp per element across d_gate & d_up).
template <class T>
struct V72Gh200SigmoidOp {
    __device__ __forceinline__ T operator()(T g) const noexcept {
        return static_cast<T>(sigmoidf_fast(static_cast<float>(g)));
    }
};

template <class T, int N>
struct V72Gh200SigmoidOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& g
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            out[i] = static_cast<T>(sigmoidf_fast(static_cast<float>(g[i])));
        }
        return out;
    }
};

// SwiGLU backward d_up = d_act * gate * sigmoid(gate).
template <class T>
struct V72Gh200SwiGluDupOp {
    __device__ __forceinline__ T operator()(T dy, T g, T s) const noexcept {
        return static_cast<T>(
            static_cast<float>(dy) * static_cast<float>(g) * static_cast<float>(s)
        );
    }
};

template <class T, int N>
struct V72Gh200SwiGluDupOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& dy,
        const cutlass::Array<T, N>& g,
        const cutlass::Array<T, N>& s
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            out[i] = static_cast<T>(
                static_cast<float>(dy[i]) * static_cast<float>(g[i]) * static_cast<float>(s[i])
            );
        }
        return out;
    }
};

// SwiGLU backward d_gate = d_act * up * s * (1 + gate * (1 - s)).
template <class T>
struct V72Gh200SwiGluDgateOp {
    __device__ __forceinline__ T operator()(T dy, T g, T s, T u) const noexcept {
        const float dyf = static_cast<float>(dy);
        const float gf = static_cast<float>(g);
        const float sf = static_cast<float>(s);
        const float uf = static_cast<float>(u);
        const float dsilu = sf * fmaf(gf, 1.0F - sf, 1.0F);
        return static_cast<T>(dyf * uf * dsilu);
    }
};

template <class T, int N>
struct V72Gh200SwiGluDgateOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& dy,
        const cutlass::Array<T, N>& g,
        const cutlass::Array<T, N>& s,
        const cutlass::Array<T, N>& u
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float dyf = static_cast<float>(dy[i]);
            const float gf = static_cast<float>(g[i]);
            const float sf = static_cast<float>(s[i]);
            const float uf = static_cast<float>(u[i]);
            const float dsilu = sf * fmaf(gf, 1.0F - sf, 1.0F);
            out[i] = static_cast<T>(dyf * uf * dsilu);
        }
        return out;
    }
};

}  // namespace hydra3::v72::gh200::evt_detail
