#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kMuonThreads = 256;
constexpr int kMuonWarps = kMuonThreads / 32;
constexpr unsigned int kMaxMuonBlocks = 256U;
constexpr int kTile = 16;

// Remez-verified 5-step Polar Express minimax schedule (arXiv:2505.16932;
// l0 = 1e-2, safety cushion = 1.01 on initial Frobenius normalization).
constexpr float kPolarExpress5[5][3] = {
    {8.013236F, -22.925757F, 16.599415F},
    {3.607024F, -2.648598F, 0.511924F},
    {2.653628F, -1.939234F, 0.435039F},
    {1.949647F, -1.317431F, 0.371711F},
    {1.877922F, -1.255627F, 0.377704F},
};

constexpr float kStaticNsA = 3.4445F;
constexpr float kStaticNsB = -4.7750F;
constexpr float kStaticNsC = 2.0315F;

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ std::uint32_t splitmix64_rand16(
    std::uint64_t seed,
    std::uint32_t step,
    std::size_t idx
) {
    std::uint64_t z = seed ^ (static_cast<std::uint64_t>(step) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<std::uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL);
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31U);
    return static_cast<std::uint32_t>(z & 0xFFFFU);
}

__device__ __forceinline__ __nv_bfloat16 sr_cast_f32_to_bf16(float x, std::uint32_t rand16) {
    const std::uint32_t bits = __float_as_uint(x);
    const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits >= 0x7F800000U) {
        return __float2bfloat16(x);
    }
    if (abs_bits >= 0x7F7F0000U) {
        const std::uint32_t sign_hi = (bits >> 16U) & 0x8000U;
        return __ushort_as_bfloat16(static_cast<unsigned short>(sign_hi | 0x7F7FU));
    }
    const std::uint32_t rounded = bits + (rand16 & 0xFFFFU);
    return __ushort_as_bfloat16(static_cast<unsigned short>(rounded >> 16U));
}

__device__ __forceinline__ bool muon_should_skip(
    const std::uint32_t* nonfinite_flag,
    const float* grad_norm_sq
) {
    if (nonfinite_flag != nullptr && *nonfinite_flag != 0U) {
        return true;
    }
    if (grad_norm_sq != nullptr && !isfinite(*grad_norm_sq)) {
        return true;
    }
    return false;
}

struct MuonPrepArgs {
    const float* grad_f32;
    float* mom_f32;
    float* x_cur;
    float* d_frob_sq;
    float* d_grad_sq;
    const float* grad_norm_sq;
    const std::uint32_t* nonfinite_flag;
    std::size_t numel;
    float beta1;
    float max_grad_norm;
    float frob_cushion;
    float grad_scale;
};

struct MuonGramArgs {
    const float* x_cur;
    float* gram_out;
    const float* grad_norm_sq;
    const std::uint32_t* nonfinite_flag;
    int rows;
    int cols;
    bool wide;
};

struct MuonMatmulArgs {
    const float* p_mat;
    const float* q_mat;
    float* x_cur_io;
    float* y_buf;
    const float* grad_norm_sq;
    const std::uint32_t* nonfinite_flag;
    int m;
    int n;
    int k;
    float c_a;
    float c_b;
    float c_c;
};

}  // namespace

__global__ void __launch_bounds__(kMuonThreads, 4) v71_muon_prep_kernel(MuonPrepArgs a) {
    if (muon_should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    __shared__ double s_sq[kMuonWarps];
    __shared__ double s_grad_sq[kMuonWarps];

    float clip_scale = 1.0F;
    if (a.grad_norm_sq != nullptr && a.max_grad_norm > 0.0F) {
        const float gn = sqrtf(fmaxf(*a.grad_norm_sq, 0.0F));
        if (gn > a.max_grad_norm) {
            clip_scale = a.max_grad_norm / gn;
        }
    }
    const float eff_scale = clip_scale * a.grad_scale;

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const float one_m_b1 = 1.0F - a.beta1;

    double loc_sq = 0.0;
    double loc_grad_sq = 0.0;
    for (std::size_t i = tid; i < a.numel; i += stride) {
        const float g = a.grad_f32[i] * eff_scale;
        const double gd = static_cast<double>(g);
        loc_grad_sq += gd * gd;
        const float m_new = a.beta1 * a.mom_f32[i] + one_m_b1 * g;
        a.mom_f32[i] = m_new;
        const float x0 = a.beta1 * m_new + one_m_b1 * g;
        a.x_cur[i] = x0;
        const double xd = static_cast<double>(x0);
        loc_sq += xd * xd;
    }

    loc_sq = warp_sum_f64(loc_sq);
    loc_grad_sq = warp_sum_f64(loc_grad_sq);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_sq[warp] = loc_sq;
        s_grad_sq[warp] = loc_grad_sq;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        double tot = 0.0;
        double tot_grad = 0.0;
#pragma unroll
        for (int w = 0; w < kMuonWarps; ++w) {
            tot += s_sq[w];
            tot_grad += s_grad_sq[w];
        }
        const float tot_f = static_cast<float>(tot);
        if (tot_f > 0.0F) {
            atomicAdd(a.d_frob_sq, tot_f);
        }
        if (a.d_grad_sq != nullptr && tot_grad > 0.0) {
            const float tot_grad_f = fmaxf(static_cast<float>(tot_grad), 1.0e-30F);
            atomicAdd(a.d_grad_sq, tot_grad_f);
        }
    }
}

__global__ void __launch_bounds__(kMuonThreads, 4) v71_muon_frob_norm_kernel(MuonPrepArgs a) {
    if (muon_should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const bool has_grad = (a.d_grad_sq == nullptr) || (*a.d_grad_sq > 0.0F);
    const float frob = has_grad ? sqrtf(fmaxf(*a.d_frob_sq, 0.0F)) : 0.0F;
    const float inv_frob =
        (has_grad && frob > 1.0e-12F) ? (1.0F / (a.frob_cushion * frob + 1.0e-7F)) : 0.0F;

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < a.numel; i += stride) {
        a.x_cur[i] = (inv_frob > 0.0F) ? (a.x_cur[i] * inv_frob) : 0.0F;
    }
}

// 16x16 tiled FP32 Gram matrix: A = X @ X^T (wide: M<=N) or X^T @ X (tall: M>N).
__global__ void __launch_bounds__(kMuonThreads, 4) v71_muon_gram_kernel(MuonGramArgs a) {
    if (muon_should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    __shared__ float s_a[kTile][kTile + 1];
    __shared__ float s_b[kTile][kTile + 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int row = static_cast<int>(blockIdx.y) * kTile + ty;
    const int col = static_cast<int>(blockIdx.x) * kTile + tx;
    const int s_dim = a.wide ? a.rows : a.cols;
    const int k_dim = a.wide ? a.cols : a.rows;
    const std::size_t cols_sz = static_cast<std::size_t>(a.cols);

    float acc = 0.0F;
    for (int t = 0; t < k_dim; t += kTile) {
        if (a.wide) {
            const int r_a = static_cast<int>(blockIdx.y) * kTile + ty;
            const int r_b = static_cast<int>(blockIdx.x) * kTile + ty;
            const int k_ld = t + tx;
            s_a[ty][tx] = (r_a < a.rows && k_ld < a.cols)
                ? a.x_cur[static_cast<std::size_t>(r_a) * cols_sz + static_cast<std::size_t>(k_ld)]
                : 0.0F;
            s_b[tx][ty] = (r_b < a.rows && k_ld < a.cols)
                ? a.x_cur[static_cast<std::size_t>(r_b) * cols_sz + static_cast<std::size_t>(k_ld)]
                : 0.0F;
        } else {
            const int r_ld = t + ty;
            const int c_a = static_cast<int>(blockIdx.y) * kTile + tx;
            const int c_b = static_cast<int>(blockIdx.x) * kTile + tx;
            s_a[tx][ty] = (r_ld < a.rows && c_a < a.cols)
                ? a.x_cur[static_cast<std::size_t>(r_ld) * cols_sz + static_cast<std::size_t>(c_a)]
                : 0.0F;
            s_b[ty][tx] = (r_ld < a.rows && c_b < a.cols)
                ? a.x_cur[static_cast<std::size_t>(r_ld) * cols_sz + static_cast<std::size_t>(c_b)]
                : 0.0F;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc = fmaf(s_a[ty][k], s_b[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < s_dim && col < s_dim) {
        a.gram_out
            [static_cast<std::size_t>(row) * static_cast<std::size_t>(s_dim) +
             static_cast<std::size_t>(col)] = acc;
    }
}

// 16x16 tiled FP32 GEMM: y_buf = P[M, K] @ Q[K, N].
__global__ void __launch_bounds__(kMuonThreads, 4) v71_muon_ax_kernel(MuonMatmulArgs a) {
    if (muon_should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    __shared__ float s_a[kTile][kTile + 1];
    __shared__ float s_b[kTile][kTile + 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int row = static_cast<int>(blockIdx.y) * kTile + ty;
    const int col = static_cast<int>(blockIdx.x) * kTile + tx;
    const std::size_t k_sz = static_cast<std::size_t>(a.k);
    const std::size_t n_sz = static_cast<std::size_t>(a.n);

    float acc = 0.0F;
    for (int t = 0; t < a.k; t += kTile) {
        const int col_a = t + tx;
        const int row_b = t + ty;
        s_a[ty][tx] = (row < a.m && col_a < a.k)
            ? a.p_mat[static_cast<std::size_t>(row) * k_sz + static_cast<std::size_t>(col_a)]
            : 0.0F;
        s_b[ty][tx] = (row_b < a.k && col < a.n)
            ? a.q_mat[static_cast<std::size_t>(row_b) * n_sz + static_cast<std::size_t>(col)]
            : 0.0F;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc = fmaf(s_a[ty][k], s_b[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < a.m && col < a.n) {
        a.y_buf[static_cast<std::size_t>(row) * n_sz + static_cast<std::size_t>(col)] = acc;
    }
}

// 16x16 tiled quintic Newton-Schulz combine:
//   x_cur[r, c] = c_a * x_cur[r, c] + c_b * y_buf[r, c] + c_c * (P @ Q)[r, c].
__global__ void __launch_bounds__(kMuonThreads, 4) v71_muon_ns_combine_kernel(MuonMatmulArgs a) {
    if (muon_should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    __shared__ float s_a[kTile][kTile + 1];
    __shared__ float s_b[kTile][kTile + 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int row = static_cast<int>(blockIdx.y) * kTile + ty;
    const int col = static_cast<int>(blockIdx.x) * kTile + tx;
    const std::size_t k_sz = static_cast<std::size_t>(a.k);
    const std::size_t n_sz = static_cast<std::size_t>(a.n);

    float acc = 0.0F;
    for (int t = 0; t < a.k; t += kTile) {
        const int col_a = t + tx;
        const int row_b = t + ty;
        s_a[ty][tx] = (row < a.m && col_a < a.k)
            ? a.p_mat[static_cast<std::size_t>(row) * k_sz + static_cast<std::size_t>(col_a)]
            : 0.0F;
        s_b[ty][tx] = (row_b < a.k && col < a.n)
            ? a.q_mat[static_cast<std::size_t>(row_b) * n_sz + static_cast<std::size_t>(col)]
            : 0.0F;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc = fmaf(s_a[ty][k], s_b[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < a.m && col < a.n) {
        const std::size_t idx =
            static_cast<std::size_t>(row) * n_sz + static_cast<std::size_t>(col);
        a.x_cur_io[idx] = a.c_a * a.x_cur_io[idx] + a.c_b * a.y_buf[idx] + a.c_c * acc;
    }
}

__global__ void __launch_bounds__(
    kMuonThreads,
    4
) v71_muon_apply_kernel(MuonPionConfig cfg, MuonPionViews v, float eff_rms_scale) {
    if (muon_should_skip(v.nonfinite_flag, v.grad_norm_sq)) {
        return;
    }
    const std::size_t numel =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.cols);
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const std::uint32_t eff_step = (cfg.step > 0U) ? cfg.step : 1U;

    for (std::size_t i = tid; i < numel; i += stride) {
        const float u = v.scratch_f32[i] * eff_rms_scale;
        const float w_old = v.weight_f32[i];
        float wd_term = 0.0F;
        if (cfg.weight_decay > 0.0F) {
            const bool active_wd = cfg.cautious
                ? (u * w_old > 0.0F)
                : ((u != 0.0F) || (cfg.grad_scale != 0.0F && v.grad_f32[i] != 0.0F));
            if (active_wd) {
                wd_term = cfg.lr * cfg.weight_decay * w_old;
            }
        }
        const float w_new = w_old - cfg.lr * u - wd_term;
        if (w_new != w_old) {
            v.weight_f32[i] = w_new;
            if (v.weight_bf16 != nullptr) {
                if (cfg.fair_cast_sr) {
                    v.weight_bf16[i] =
                        sr_cast_f32_to_bf16(w_new, splitmix64_rand16(cfg.sr_seed, eff_step, i));
                } else {
                    v.weight_bf16[i] = __float2bfloat16(w_new);
                }
            }
        }
    }
}

void launch_v71_muon_pion_step(const MuonPionConfig& cfg, const MuonPionViews& v, cudaStream_t s) {
    if (cfg.rows <= 0 || cfg.cols <= 0 || cfg.lr <= 0.0F || v.weight_f32 == nullptr ||
        v.grad_f32 == nullptr || v.mom_f32 == nullptr || v.scratch_f32 == nullptr) {
        return;
    }

    const int m = cfg.rows;
    const int n = cfg.cols;
    const std::size_t numel = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    const bool wide = (m <= n);
    const int s_dim = wide ? m : n;
    const int max_dim = wide ? n : m;
    const bool use_polar_express = (cfg.ns_iters >= 5);

    float* x_cur = v.scratch_f32;
    float* y_buf = v.scratch_f32 + numel;
    float* gram = v.scratch_f32 + 2U * numel;

    const std::size_t need_1d = (numel + static_cast<std::size_t>(kMuonThreads) - 1U) /
        static_cast<std::size_t>(kMuonThreads);
    const unsigned int grid_1d = static_cast<unsigned int>(
        (need_1d < static_cast<std::size_t>(kMaxMuonBlocks)) ? need_1d : kMaxMuonBlocks
    );

    // Phase 0 & 1: Nesterov momentum update + exact Frobenius normalization.
    // Store d_frob_sq in gram[0] and d_grad_sq in gram[1] (or y_buf[0] for degenerate
    // s_dim == 1 matrices where gram has only 1 float); both are consumed before Phase 2
    // overwrites gram and y_buf.
    float* const d_frob_sq = gram;
    float* const d_grad_sq = (s_dim >= 2) ? (gram + 1) : y_buf;
    if (s_dim >= 2) {
        (void)cudaMemsetAsync(gram, 0, 2U * sizeof(float), s);
    } else {
        (void)cudaMemsetAsync(d_frob_sq, 0, sizeof(float), s);
        (void)cudaMemsetAsync(d_grad_sq, 0, sizeof(float), s);
    }
    const MuonPrepArgs prep_args{
        v.grad_f32,
        v.mom_f32,
        x_cur,
        d_frob_sq,
        d_grad_sq,
        v.grad_norm_sq,
        v.nonfinite_flag,
        numel,
        cfg.beta1,
        v.max_grad_norm,
        use_polar_express ? 1.01F : 1.0F,
        cfg.grad_scale
    };
    v71_muon_prep_kernel<<<grid_1d, kMuonThreads, 0, s>>>(prep_args);
    v71_muon_frob_norm_kernel<<<grid_1d, kMuonThreads, 0, s>>>(prep_args);

    // Phase 2: FP32 Polar-Express / Newton-Schulz orthogonalization iterations.
    const dim3 block_2d(static_cast<unsigned int>(kTile), static_cast<unsigned int>(kTile));
    const dim3 grid_gram(
        static_cast<unsigned int>((s_dim + kTile - 1) / kTile),
        static_cast<unsigned int>((s_dim + kTile - 1) / kTile)
    );
    const dim3 grid_mn(
        static_cast<unsigned int>((n + kTile - 1) / kTile),
        static_cast<unsigned int>((m + kTile - 1) / kTile)
    );
    const MuonGramArgs gram_args{x_cur, gram, v.grad_norm_sq, v.nonfinite_flag, m, n, wide};

    for (int it = 0; it < cfg.ns_iters; ++it) {
        const int pe_idx = (it < 5) ? it : 4;
        const float ca = use_polar_express ? kPolarExpress5[pe_idx][0] : kStaticNsA;
        const float cb = use_polar_express ? kPolarExpress5[pe_idx][1] : kStaticNsB;
        const float cc = use_polar_express ? kPolarExpress5[pe_idx][2] : kStaticNsC;

        v71_muon_gram_kernel<<<grid_gram, block_2d, 0, s>>>(gram_args);

        const MuonMatmulArgs ax_args{
            wide ? gram : x_cur,
            wide ? x_cur : gram,
            x_cur,
            y_buf,
            v.grad_norm_sq,
            v.nonfinite_flag,
            m,
            n,
            s_dim,
            ca,
            cb,
            cc
        };
        v71_muon_ax_kernel<<<grid_mn, block_2d, 0, s>>>(ax_args);

        const MuonMatmulArgs comb_args{
            wide ? gram : y_buf,
            wide ? y_buf : gram,
            x_cur,
            y_buf,
            v.grad_norm_sq,
            v.nonfinite_flag,
            m,
            n,
            s_dim,
            ca,
            cb,
            cc
        };
        v71_muon_ns_combine_kernel<<<grid_mn, block_2d, 0, s>>>(comb_args);
    }

    // Phase 3: Moonshot RMS-matched update + cautious/decoupled WD + optional Fair Cast SR.
    const float eff_rms_scale = cfg.rms_scale * std::sqrt(static_cast<float>(max_dim));
    v71_muon_apply_kernel<<<grid_1d, kMuonThreads, 0, s>>>(cfg, v, eff_rms_scale);
}

}  // namespace hydra3::v71::kernels
