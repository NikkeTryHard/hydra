#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

#include "detail/trainer_internal.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/kernels/nvfp4_opp.cuh"
#include "hydra3/model.hpp"

namespace hydra3::kernels {

namespace {

constexpr float kFp4E2M1Max = 6.0f;
constexpr float kFp8E4M3Max = 448.0f;
constexpr int kMaxNvfp4BatchMats = 96;
constexpr std::size_t kWeightBlocksPerChunk = 2048U;
constexpr std::size_t kWeightMaxChunks = 64U;

struct Nvfp4WeightBatch {
    const __nv_bfloat16* src[kMaxNvfp4BatchMats]{};
    std::uint8_t* dst_e2m1[kMaxNvfp4BatchMats]{};
    std::uint8_t* dst_sf[kMaxNvfp4BatchMats]{};
    int rows[kMaxNvfp4BatchMats]{};
    int cols[kMaxNvfp4BatchMats]{};
    int count = 0;
};

__host__ __device__ __forceinline__ std::size_t nvfp4_weight_chunks(int rows, int cols) noexcept {
    const std::size_t r_pad = ((static_cast<std::size_t>(rows) + 127U) / 128U) * 128U;
    const std::size_t kb_pad = ((static_cast<std::size_t>(cols / 16) + 3U) / 4U) * 4U;
    const std::size_t total = r_pad * kb_pad;
    const std::size_t c = (total + kWeightBlocksPerChunk - 1U) / kWeightBlocksPerChunk;
    return (c == 0U) ? 1U : ((c > kWeightMaxChunks) ? kWeightMaxChunks : c);
}

// Blackwell 128x4 swizzled VEC16_UE4M3 scale offset matching CUTLASS
// Sm1xxBlockScaledConfig::SfKMajorAtom + Step<_2, _1> and cuBLASLt 1D layout:
//   (((r / 128) * k_tiles + (kb / 4)) * 32 + (r % 32)) * 16 + ((r % 128) / 32) * 4 + (kb % 4)
__device__ __forceinline__ std::size_t nvfp4_sf_offset(
    std::size_t r,
    std::size_t kb,
    std::size_t k_tiles
) noexcept {
    const std::size_t m_tile = r >> 7U;
    const std::size_t r_sub_col = (r >> 5U) & 3U;
    const std::size_t r_sub_row = r & 31U;
    const std::size_t k_tile = kb >> 2U;
    const std::size_t k_in = kb & 3U;
    return (((m_tile * k_tiles + k_tile) * 32U + r_sub_row) * 4U + r_sub_col) * 4U + k_in;
}

#if !(                                                                  \
    defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && \
    (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000)                             \
)
__device__ __forceinline__ std::uint8_t cvt_f32_to_e2m1_sw(float x) noexcept {
    if (!isfinite(x)) {
        return isnan(x) ? 7U : (signbit(x) ? 15U : 7U);
    }
    // Use signbit(x) rather than (x < 0.0f) so -0.0f encodes as 0x8 matching hardware
    // `cvt.rn.satfinite.e2m1x2.f32` (used on family-specific sm_100a/f and sm_120a/f builds).
    const std::uint8_t sign = signbit(x) ? 8U : 0U;
    const float a = fabsf(x);
    const std::uint8_t mag = static_cast<std::uint8_t>(
        (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) +
        (a > 5.0f)
    );
    return static_cast<std::uint8_t>(sign | mag);
}
#endif

// Pack two FP32 values (x0 -> low nibble, x1 -> high nibble) into E2M1x2.
__device__ __forceinline__ std::uint8_t cvt_f32x2_to_e2m1x2(float x0, float x1) noexcept {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && \
    (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000)
    unsigned short packed = 0U;
    asm("{ .reg .b8 __tmp; cvt.rn.satfinite.e2m1x2.f32 __tmp, %2, %1; mov.b16 %0, {__tmp, 0}; }"
        : "=h"(packed)
        : "f"(x0), "f"(x1));
    return static_cast<std::uint8_t>(packed & 0xFFU);
#else
    return static_cast<std::uint8_t>(
        cvt_f32_to_e2m1_sw(x0) | static_cast<std::uint8_t>(cvt_f32_to_e2m1_sw(x1) << 4U)
    );
#endif
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 900)
__device__ __forceinline__ float fast_tanh_nvfp4(float x) noexcept {
    float y = 0.0f;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
#endif

__device__ __forceinline__ float2 fast_gelu_pair_nvfp4(float2 x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float i0 = kSqrt2OverPi * x.x * (1.0f + 0.044715f * x.x * x.x);
    const float i1 = kSqrt2OverPi * x.y * (1.0f + 0.044715f * x.y * x.y);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const __nv_bfloat162 in2 = __floats2bfloat162_rn(i0, i1);
    const std::uint32_t in_u = *reinterpret_cast<const std::uint32_t*>(&in2);
    std::uint32_t out_u = 0U;
    asm("tanh.approx.bf16x2 %0, %1;" : "=r"(out_u) : "r"(in_u));
    const float2 th = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&out_u));
    return make_float2(0.5f * x.x * (1.0f + th.x), 0.5f * x.y * (1.0f + th.y));
#else
    return make_float2(
        0.5f * x.x * (1.0f + fast_tanh_nvfp4(i0)),
        0.5f * x.y * (1.0f + fast_tanh_nvfp4(i1))
    );
#endif
}

__device__ __forceinline__ std::uint32_t pack_e2m1x8(
    float2 a,
    float2 b,
    float2 c,
    float2 d,
    float inv_s
) noexcept {
    const std::uint32_t b0 = cvt_f32x2_to_e2m1x2(a.x * inv_s, a.y * inv_s);
    const std::uint32_t b1 = cvt_f32x2_to_e2m1x2(b.x * inv_s, b.y * inv_s);
    const std::uint32_t b2 = cvt_f32x2_to_e2m1x2(c.x * inv_s, c.y * inv_s);
    const std::uint32_t b3 = cvt_f32x2_to_e2m1x2(d.x * inv_s, d.y * inv_s);
    return b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
}

template <bool kApplyGelu>
__device__ __forceinline__ void quantize_block16_nvfp4_dev(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_e2m1,
    std::uint8_t* __restrict__ dst_sf,
    std::size_t r,
    std::size_t kb,
    std::size_t rows,
    std::size_t cols,
    std::size_t k_tiles,
    float scale_enc
) noexcept {
    const std::size_t sf_idx = nvfp4_sf_offset(r, kb, k_tiles);
    const std::size_t k_blks = cols >> 4U;
    if (r >= rows || kb >= k_blks) {
        dst_sf[sf_idx] = 0U;
        return;
    }
    const auto* p4 = reinterpret_cast<const uint4*>(src + r * cols + (kb << 4U));
    const uint4 v0 = __ldg(p4);
    const uint4 v1 = __ldg(p4 + 1);
    const std::uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float2 f[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[i]));
        if constexpr (kApplyGelu) {
            p = fast_gelu_pair_nvfp4(p);
        }
        f[i] = p;
        amax = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
    const float raw_s = isfinite(amax)
        ? fminf(fmaxf(amax * (scale_enc * (1.0f / kFp4E2M1Max)), 0.0f), kFp8E4M3Max)
        : kFp8E4M3Max;
    const __nv_fp8_e4m3 q_s(raw_s);
    std::uint8_t sf_byte = static_cast<std::uint8_t>(q_s.__x & 0x7FU);
    if (sf_byte == 0x7FU) {
        sf_byte = 0x7EU;
    }
    dst_sf[sf_idx] = sf_byte;
    const float s_dec = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&sf_byte));
    const float inv_s = (s_dec > 0.0f) ? (scale_enc / s_dec) : 0.0f;
    const uint2 packed = make_uint2(
        pack_e2m1x8(f[0], f[1], f[2], f[3], inv_s),
        pack_e2m1x8(f[4], f[5], f[6], f[7], inv_s)
    );
    reinterpret_cast<uint2*>(dst_e2m1 + r * (cols >> 1U))[kb] = packed;
}

template <bool kApplyGelu>
__global__ __launch_bounds__(256) void quantize_bf16_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_e2m1,
    std::uint8_t* __restrict__ dst_sf,
    int rows,
    int cols,
    float scale_enc
) {
    const auto rows_u = static_cast<std::size_t>(rows);
    const auto cols_u = static_cast<std::size_t>(cols);
    const std::size_t r_pad = ((rows_u + 127U) / 128U) * 128U;
    const std::size_t kb_pad = (((cols_u >> 4U) + 3U) / 4U) * 4U;
    const std::size_t k_tiles = kb_pad >> 2U;
    const std::size_t total = r_pad * kb_pad;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    for (std::size_t idx =
             static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
         idx < total;
         idx += stride) {
        const std::size_t r = idx / kb_pad;
        const std::size_t kb = idx - r * kb_pad;
        quantize_block16_nvfp4_dev<
            kApplyGelu>(src, dst_e2m1, dst_sf, r, kb, rows_u, cols_u, k_tiles, scale_enc);
    }
}

__global__ __launch_bounds__(256) void quantize_nvfp4_weights_batch_kernel(Nvfp4WeightBatch batch) {
    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= batch.count) {
        return;
    }
    const auto rows_u = static_cast<std::size_t>(batch.rows[m_idx]);
    const auto cols_u = static_cast<std::size_t>(batch.cols[m_idx]);
    const std::size_t m_chunks = nvfp4_weight_chunks(batch.rows[m_idx], batch.cols[m_idx]);
    const std::size_t chunk = static_cast<std::size_t>(blockIdx.y);
    if (chunk >= m_chunks) {
        return;
    }
    const std::size_t r_pad = ((rows_u + 127U) / 128U) * 128U;
    const std::size_t kb_pad = (((cols_u >> 4U) + 3U) / 4U) * 4U;
    const std::size_t k_tiles = kb_pad >> 2U;
    const std::size_t total = r_pad * kb_pad;
    const std::size_t per_c = (total + m_chunks - 1U) / m_chunks;
    const std::size_t i0 = chunk * per_c;
    const std::size_t i1 = (i0 + per_c < total) ? (i0 + per_c) : total;
    for (std::size_t idx = i0 + static_cast<std::size_t>(threadIdx.x); idx < i1; idx += 256U) {
        const std::size_t r = idx / kb_pad;
        const std::size_t kb = idx - r * kb_pad;
        quantize_block16_nvfp4_dev<false>(
            batch.src[m_idx],
            batch.dst_e2m1[m_idx],
            batch.dst_sf[m_idx],
            r,
            kb,
            rows_u,
            cols_u,
            k_tiles,
            kNvfp4WeightScaleEnc
        );
    }
}

bool same_cfg_nvfp4(const ModelConfig& a, const ModelConfig& b) noexcept {
    return a.width == b.width && a.depth == b.depth && a.heads == b.heads && a.ff == b.ff &&
        a.scorer == b.scorer && a.critic_classes == b.critic_classes &&
        a.gated_attn == b.gated_attn && a.attn_res == b.attn_res;
}

void allocate_opp_cache(
    const ModelConfig& cfg,
    int max_bs_ch,
    std::unique_ptr<Nvfp4OppCache>& cache,
    cudaStream_t stream
) {
    auto next = std::make_unique<Nvfp4OppCache>();
    next->cfg = cfg;
    next->max_bs_ch = max_bs_ch;
    const auto L = static_cast<std::size_t>(cfg.depth);
    const auto W = static_cast<std::size_t>(cfg.width);
    const auto F = static_cast<std::size_t>(cfg.ff);
    const auto max_k = std::max(W, F);

    struct BlkOffs {
        std::size_t qkv, sf_qkv, ao, sf_ao, ff0, sf_ff0, ff2, sf_ff2;
    };

    ArenaPlanner p;
    std::vector<BlkOffs> bo(L);
    for (std::size_t l = 0U; l < L; ++l) {
        bo[l].qkv = p.reserve<std::uint8_t>((3U * W * W) / 2U, 256U);
        bo[l].sf_qkv =
            p.reserve<std::uint8_t>(nvfp4_swizzled_scale_bytes(3 * cfg.width, cfg.width), 256U);
        bo[l].ao = p.reserve<std::uint8_t>((W * W) / 2U, 256U);
        bo[l].sf_ao =
            p.reserve<std::uint8_t>(nvfp4_swizzled_scale_bytes(cfg.width, cfg.width), 256U);
        bo[l].ff0 = p.reserve<std::uint8_t>((F * W) / 2U, 256U);
        bo[l].sf_ff0 = p.reserve<std::uint8_t>(nvfp4_swizzled_scale_bytes(cfg.ff, cfg.width), 256U);
        bo[l].ff2 = p.reserve<std::uint8_t>((W * F) / 2U, 256U);
        bo[l].sf_ff2 = p.reserve<std::uint8_t>(nvfp4_swizzled_scale_bytes(cfg.width, cfg.ff), 256U);
    }
    const std::size_t off_act =
        p.reserve<std::uint8_t>((static_cast<std::size_t>(max_bs_ch) * max_k) / 2U, 256U);
    const std::size_t off_act_sf = p.reserve<std::uint8_t>(
        nvfp4_swizzled_scale_bytes(max_bs_ch, static_cast<int>(max_k)),
        256U
    );

    next->arena.allocate(p.total_bytes(256U));
    next->arena.zero_async(stream);
    next->blocks.resize(L);
    for (std::size_t l = 0U; l < L; ++l) {
        auto& b = next->blocks[l];
        b.qkv_w = next->arena.at<std::uint8_t>(bo[l].qkv);
        b.sf_qkv_w = next->arena.at<std::uint8_t>(bo[l].sf_qkv);
        b.attn_out_w = next->arena.at<std::uint8_t>(bo[l].ao);
        b.sf_attn_out_w = next->arena.at<std::uint8_t>(bo[l].sf_ao);
        b.ff0_w = next->arena.at<std::uint8_t>(bo[l].ff0);
        b.sf_ff0_w = next->arena.at<std::uint8_t>(bo[l].sf_ff0);
        b.ff2_w = next->arena.at<std::uint8_t>(bo[l].ff2);
        b.sf_ff2_w = next->arena.at<std::uint8_t>(bo[l].sf_ff2);
    }
    next->act_e2m1 = next->arena.at<std::uint8_t>(off_act);
    next->act_sf = next->arena.at<std::uint8_t>(off_act_sf);
    cache = std::move(next);
}

void flush_weight_batch(Nvfp4WeightBatch& wb, cudaStream_t stream) {
    if (wb.count <= 0) {
        return;
    }
    std::size_t max_chunks = 1U;
    for (int i = 0; i < wb.count; ++i) {
        max_chunks = std::max(max_chunks, nvfp4_weight_chunks(wb.rows[i], wb.cols[i]));
    }
    const dim3 grid(static_cast<unsigned int>(wb.count), static_cast<unsigned int>(max_chunks));
    quantize_nvfp4_weights_batch_kernel<<<grid, 256U, 0, stream>>>(wb);
    wb.count = 0;
}

}  // namespace

bool nvfp4_opp_available() noexcept {
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12080)
    return false;
#else
    static std::atomic<int> cached{-1};
    const int v = cached.load(std::memory_order_acquire);
    if (v >= 0) {
        return v != 0;
    }
    static std::once_flag once;
    std::call_once(once, []() {
        int rt_ver = 0;
        int dev = 0;
        int cc_major = 0;
        const bool ok = (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess) && (rt_ver >= 12080) &&
            (cudaGetDevice(&dev) == cudaSuccess) &&
            (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) ==
             cudaSuccess) &&
            (cc_major >= 12);
        cached.store(ok ? 1 : 0, std::memory_order_release);
    });
    return cached.load(std::memory_order_acquire) != 0;
#endif
}

bool nvfp4_opp_shape_supported(const ModelConfig& cfg, int batch) noexcept {
    if (cfg.depth <= 0 || batch <= 0 || (batch % 16) != 0) {
        return false;
    }
    const int W = cfg.width;
    const int F = cfg.ff;
    if (W < 256 || (W % 32) != 0 || F <= 0 || (F % 32) != 0 || ((3 * W) % 32) != 0) {
        return false;
    }
    const int chunks = detail::encoder_chunk_count(cfg, batch, true, false);
    if (chunks <= 0 || (batch % chunks) != 0) {
        return false;
    }
    const int bs_ch = (batch / chunks) * kTokenCount;
    return (bs_ch > 0) && ((bs_ch % 16) == 0);
}

void launch_quantize_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e2m1,
    std::uint8_t* dst_sf_ue4m3,
    int rows,
    int cols,
    float scale_enc,
    bool apply_gelu,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) {
        return;
    }
    const std::size_t r_pad = ((static_cast<std::size_t>(rows) + 127U) / 128U) * 128U;
    const std::size_t kb_pad = ((static_cast<std::size_t>(cols / 16) + 3U) / 4U) * 4U;
    const std::size_t need = (r_pad * kb_pad + 255U) / 256U;
    const std::size_t cap = query_device_profile().sm_grid(12U);
    const unsigned int blocks = static_cast<unsigned int>(need < cap ? need : cap);
    if (apply_gelu) {
        quantize_bf16_to_nvfp4_swizzled_kernel<true>
            <<<blocks, 256U, 0, stream>>>(src, dst_e2m1, dst_sf_ue4m3, rows, cols, scale_enc);
    } else {
        quantize_bf16_to_nvfp4_swizzled_kernel<false>
            <<<blocks, 256U, 0, stream>>>(src, dst_e2m1, dst_sf_ue4m3, rows, cols, scale_enc);
    }
}

void prepare_league_opp_nvfp4(
    PolicyRunner& runner,
    const PolicyParams& opp_params,
    const std::uint32_t* bucket_b,
    std::uint32_t bucket_count,
    std::unique_ptr<Nvfp4OppCache>& cache,
    cudaStream_t stream
) {
    if (cache != nullptr) {
        cache->active = false;
    }
    if (!runner.use_fp8() || !nvfp4_opp_available() || bucket_b == nullptr || bucket_count == 0U) {
        return;
    }
    const ModelConfig& cfg = opp_params.config();
    int max_bs_ch = 0;
    for (std::uint32_t k = 0U; k < bucket_count; ++k) {
        const int bb = static_cast<int>(bucket_b[k]);
        if (!nvfp4_opp_shape_supported(cfg, bb)) {
            return;
        }
        const int chunks = detail::encoder_chunk_count(cfg, bb, true, false);
        max_bs_ch = std::max(max_bs_ch, (bb / chunks) * kTokenCount);
    }
    if (max_bs_ch <= 0) {
        return;
    }
    CublasLtContext& cublas = runner.cublas();
    const int W = cfg.width;
    const int F = cfg.ff;
    auto try_p = [&](int m, int n, int k, GemmEpilogue ep) {
        return cublas.try_prepare(
            GemmKey{m, n, k, GemmDtype::NVFP4_E2M1_BF16, false, true, ep, false},
            stream
        );
    };
    for (std::uint32_t k = 0U; k < bucket_count; ++k) {
        const int bb = static_cast<int>(bucket_b[k]);
        const int chunks = detail::encoder_chunk_count(cfg, bb, true, false);
        const int bs_ch = (bb / chunks) * kTokenCount;
        if (!try_p(bs_ch, 3 * W, W, GemmEpilogue::Default) ||
            !try_p(bs_ch, W, W, GemmEpilogue::Default) || !try_p(bs_ch, F, W, GemmEpilogue::Bias) ||
            !try_p(bs_ch, W, F, GemmEpilogue::Default)) {
            return;
        }
    }
    if (cache == nullptr || !same_cfg_nvfp4(cache->cfg, cfg) || cache->max_bs_ch < max_bs_ch) {
        allocate_opp_cache(cfg, max_bs_ch, cache, stream);
    }
    cache->active = true;
}

void sync_league_opp_nvfp4_weights(
    const PolicyParams& opp_params,
    Nvfp4OppCache* cache,
    cudaStream_t stream
) {
    if (cache == nullptr || !cache->active) {
        return;
    }
    const ModelConfig& cfg = opp_params.config();
    const PolicyParamIds& ids = opp_params.ids();
    const int W = cfg.width;
    const int F = cfg.ff;
    Nvfp4WeightBatch wb{};
    auto push = [&](const __nv_bfloat16* src, std::uint8_t* dst, std::uint8_t* sf, int r, int c) {
        if (wb.count >= kMaxNvfp4BatchMats) {
            flush_weight_batch(wb, stream);
        }
        const int i = wb.count++;
        wb.src[i] = src;
        wb.dst_e2m1[i] = dst;
        wb.dst_sf[i] = sf;
        wb.rows[i] = r;
        wb.cols[i] = c;
    };
    for (int l = 0; l < cfg.depth; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& bid = ids.blocks[lu];
        const auto& nb = cache->blocks[lu];
        push(opp_params.bf16(bid.qkv_w), nb.qkv_w, nb.sf_qkv_w, 3 * W, W);
        push(opp_params.bf16(bid.attn_out_w), nb.attn_out_w, nb.sf_attn_out_w, W, W);
        push(opp_params.bf16(bid.ff0_w), nb.ff0_w, nb.sf_ff0_w, F, W);
        push(opp_params.bf16(bid.ff2_w), nb.ff2_w, nb.sf_ff2_w, W, F);
    }
    flush_weight_batch(wb, stream);
}

void forward_league_opp_nvfp4(
    PolicyRunner& runner,
    const PolicyParams& opp_params,
    PolicyForwardWorkspace& ws,
    const Nvfp4OppCache* cache,
    const __nv_bfloat16* tokens_bf16,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    int batch,
    int cand_rows,
    float* out_logits_f32,
    float* out_values_f32,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const ModelConfig& cfg = opp_params.config();
    const bool run_fp8 =
        runner.use_fp8() && ((cfg.width % 16) == 0) && ((batch % 16) == 0) && ((cfg.ff % 16) == 0);
    const int enc_chunks = detail::encoder_chunk_count(cfg, batch, true, false);
    const int b_ch = (enc_chunks > 0) ? (batch / enc_chunks) : 0;
    const int bs_ch = b_ch * kTokenCount;
    if (cache == nullptr || !cache->active || !run_fp8 || !nvfp4_opp_shape_supported(cfg, batch) ||
        bs_ch > cache->max_bs_ch) {
        runner.forward_ragged_bf16(
            opp_params,
            ws,
            tokens_bf16,
            desc_i8,
            offsets,
            legal_count,
            batch,
            cand_rows,
            out_logits_f32,
            out_values_f32,
            stream
        );
        return;
    }

    const int W = cfg.width;
    const int F = cfg.ff;

    CublasLtContext& cublas = runner.cublas();
    const PolicyParamIds& ids = opp_params.ids();
    __nv_bfloat16* ff_h1_buf = (F <= 3 * W) ? ws.qkv : ws.ff_h1;
    const int r_seglen = cfg.attn_res_seg_len();
    const int num_segs = (cfg.depth + r_seglen - 1) / r_seglen;
    auto* act4 = cache->act_e2m1;
    auto* actsf = cache->act_sf;
    auto bf = [&](int id) {
        return opp_params.bf16(id);
    };

    struct PendingDelta {
        bool active = false;
        const __nv_bfloat16* partial_in = nullptr;
        const __nv_bfloat16* x_in = nullptr;
        const __nv_bfloat16* x_mid = nullptr;
        const __nv_bfloat16* ff2_out = nullptr;
        const __nv_bfloat16* ff2_bias = nullptr;
        __nv_bfloat16* delta_dst = nullptr;
    };

    auto run_attnres_ln = [&](const AttnResPtrs<__nv_bfloat16>& ptrs,
                              int n_src,
                              PendingDelta& pd,
                              const __nv_bfloat16* q_ptr,
                              __nv_bfloat16* x_out,
                              const __nv_bfloat16* nw,
                              const __nv_bfloat16* nb_w,
                              __nv_bfloat16* ln_out) {
        if (pd.active) {
            launch_block_attnres_delta_fwd_ln_bf16(
                ptrs,
                n_src,
                pd.partial_in,
                pd.x_in,
                pd.x_mid,
                pd.ff2_out,
                pd.ff2_bias,
                pd.delta_dst,
                q_ptr,
                x_out,
                nullptr,
                nullptr,
                nw,
                nb_w,
                ln_out,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                bs_ch,
                W,
                stream
            );
            pd.active = false;
        } else {
            launch_block_attnres_fwd_ln_bf16(
                ptrs,
                n_src,
                q_ptr,
                x_out,
                nullptr,
                nullptr,
                nw,
                nb_w,
                ln_out,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                bs_ch,
                W,
                stream
            );
        }
    };
    auto nvfp4_gemm = [&](int n_out,
                          int k_in,
                          const std::uint8_t* w4,
                          const std::uint8_t* wsf,
                          const __nv_bfloat16* bias,
                          __nv_bfloat16* y,
                          GemmEpilogue ep) {
        cublas.linear_nvfp4_e2m1(
            bs_ch,
            n_out,
            k_in,
            act4,
            actsf,
            w4,
            wsf,
            bias,
            y,
            kNvfp4Alpha,
            ep,
            stream
        );
    };
    auto quant_act = [&](const __nv_bfloat16* src, int cols, bool gelu) {
        launch_quantize_bf16_to_nvfp4_swizzled(
            src,
            act4,
            actsf,
            bs_ch,
            cols,
            kNvfp4ActScaleEnc,
            gelu,
            stream
        );
    };
    auto add_ln = [&](__nv_bfloat16* res_out,
                      const __nv_bfloat16* nw,
                      const __nv_bfloat16* nb_w,
                      __nv_bfloat16* y_out,
                      const __nv_bfloat16* bias) {
        launch_add_ln_fwd_bf16(
            ws.x_a,
            ws.x_b,
            res_out,
            nw,
            nb_w,
            y_out,
            nullptr,
            nullptr,
            bs_ch,
            W,
            stream,
            bias
        );
    };

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);

        cublas.linear_bf16(
            bs_ch,
            W,
            kTokenWidth,
            tokens_bf16 + tok_off,
            bf(ids.features_w),
            bf(ids.features_b),
            ws.x_b,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        if (cfg.attn_res) {
            const auto& b0 = ids.blocks[0];
            launch_add_role_ln_attnres1_fwd_bf16(
                ws.x_b,
                opp_params.role_table_bf16(),
                bf(ids.norm_in_w),
                bf(ids.norm_in_b),
                nullptr,
                ws.res_summaries[0],
                ws.x_a,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                bf(b0.norm_attn_w),
                bf(b0.norm_attn_b),
                ws.ln_buf,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                b_ch,
                kTokenCount,
                W,
                stream
            );
        } else {
            launch_add_role_ln_fwd_bf16(
                ws.x_b,
                opp_params.role_table_bf16(),
                bf(ids.norm_in_w),
                bf(ids.norm_in_b),
                nullptr,
                ws.x_a,
                nullptr,
                nullptr,
                b_ch,
                kTokenCount,
                W,
                stream
            );
            launch_ln_fwd_bf16(
                ws.x_a,
                bf(ids.blocks[0].norm_attn_w),
                bf(ids.blocks[0].norm_attn_b),
                ws.ln_buf,
                nullptr,
                nullptr,
                bs_ch,
                W,
                stream
            );
        }

        PendingDelta pending_delta{};
        for (int l = 0; l < cfg.depth; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];
            const auto& nb = cache->blocks[lu];
            const int r_s = l / r_seglen;
            const bool r_seg_start = (l % r_seglen) == 0;
            const bool r_seg_end = ((l + 1) % r_seglen == 0) || (l == cfg.depth - 1);

            if (cfg.attn_res && l > 0) {
                AttnResPtrs<__nv_bfloat16> res_ptrs{};
                for (int i = 0; i <= r_s; ++i) {
                    res_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)];
                }
                int n_src = r_s + 1;
                if (!r_seg_start) {
                    res_ptrs.ptr[n_src++] = ws.res_seg_acc;
                }
                run_attnres_ln(
                    res_ptrs,
                    n_src,
                    pending_delta,
                    bf(ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                    ws.x_a,
                    bf(b.norm_attn_w),
                    bf(b.norm_attn_b),
                    ws.ln_buf
                );
            }

            // 1. QKV (NVFP4 -> BF16) + attention + optional G1 gate.
            quant_act(ws.ln_buf, W, false);
            nvfp4_gemm(3 * W, W, nb.qkv_w, nb.sf_qkv_w, nullptr, ws.qkv, GemmEpilogue::Default);
            launch_attn_fwd_qkv_bf16(
                ws.qkv,
                ws.attn_o,
                nullptr,
                b_ch,
                kTokenCount,
                cfg.heads,
                cfg.head_dim(),
                stream,
                bf(b.qkv_b)
            );
            if (cfg.gated_attn) {
                launch_g1_attn_gate_fwd_bf16(
                    ws.attn_o,
                    ws.x_a,
                    bf(b.attn_gate_w),
                    bf(b.attn_gate_b),
                    ws.attn_o,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    bs_ch,
                    W,
                    cfg.heads,
                    stream
                );
            }

            // 2. Attention output (NVFP4 -> BF16) + residual + norm_ff.
            quant_act(ws.attn_o, W, false);
            nvfp4_gemm(
                W,
                W,
                nb.attn_out_w,
                nb.sf_attn_out_w,
                nullptr,
                ws.x_b,
                GemmEpilogue::Default
            );
            add_ln(
                cfg.attn_res ? (ws.encoded + row_off) : ws.x_a,
                bf(b.norm_ff_w),
                bf(b.norm_ff_b),
                ws.ln_buf,
                bf(b.attn_out_b)
            );

            // 3. FF0 (NVFP4 -> BF16 Bias) + fused GELU/NVFP4 quantize -> FF2 (NVFP4 -> BF16).
            quant_act(ws.ln_buf, W, false);
            nvfp4_gemm(F, W, nb.ff0_w, nb.sf_ff0_w, bf(b.ff0_b), ff_h1_buf, GemmEpilogue::Bias);
            quant_act(ff_h1_buf, F, true);
            nvfp4_gemm(W, F, nb.ff2_w, nb.sf_ff2_w, nullptr, ws.x_b, GemmEpilogue::Default);

            if (cfg.attn_res) {
                __nv_bfloat16* p_dst = r_seg_end
                    ? ws.res_summaries[static_cast<std::size_t>(r_s + 1)]
                    : ws.res_seg_acc;
                pending_delta = {
                    true,
                    r_seg_start ? nullptr : ws.res_seg_acc,
                    ws.x_a,
                    ws.encoded + row_off,
                    ws.x_b,
                    bf(b.ff2_b),
                    (l == cfg.depth - 1 && (W == 256 || W == 512)) ? nullptr : p_dst,
                };
            } else if (l + 1 < cfg.depth) {
                const auto& nxt = ids.blocks[lu + 1U];
                add_ln(ws.x_a, bf(nxt.norm_attn_w), bf(nxt.norm_attn_b), ws.ln_buf, bf(b.ff2_b));
            } else {
                add_ln(
                    nullptr,
                    bf(ids.norm_out_w),
                    bf(ids.norm_out_b),
                    ws.encoded + row_off,
                    bf(b.ff2_b)
                );
            }
        }

        if (cfg.attn_res) {
            AttnResPtrs<__nv_bfloat16> final_ptrs{};
            for (int i = 0; i <= num_segs; ++i) {
                final_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)];
            }
            run_attnres_ln(
                final_ptrs,
                num_segs + 1,
                pending_delta,
                bf(ids.attn_res_q) +
                    static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
                nullptr,
                bf(ids.norm_out_w),
                bf(ids.norm_out_b),
                ws.encoded + row_off
            );
        }
    }

    detail::forward_bf16_model_post_encoder(
        cublas,
        opp_params,
        ws,
        tokens_bf16,
        desc_i8,
        offsets,
        legal_count,
        batch,
        cand_rows,
        run_fp8,
        out_logits_f32,
        out_values_f32,
        stream,
        nullptr
    );
}

}  // namespace hydra3::kernels
