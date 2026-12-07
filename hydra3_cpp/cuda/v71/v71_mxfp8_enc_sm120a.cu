#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "hydra3/arena.hpp"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_ffn_moe.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/mxfp8_sm120a.cuh"

namespace hydra3::v71 {

namespace detail {

struct V71LinearFwdArgs {
    CublasLtContext* cublas = nullptr;
    PrecisionMode precision = PrecisionMode::Fp32;
    int m = 0;
    int n = 0;
    int k = 0;
    const float* x_f32 = nullptr;
    const float* w_f32 = nullptr;
    const __nv_bfloat16* w_bf16 = nullptr;
    const float* bias_f32 = nullptr;
    float* y_f32 = nullptr;
    __nv_bfloat16* bf16_x = nullptr;
    bool accumulate = false;
};

void v71_add_roles_f32(
    float* stem,
    const float* roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t s
);
void v71_add_inplace_f32(float* dst, const float* src, std::size_t numel, cudaStream_t s);
void v71_linear_fwd(const V71LinearFwdArgs& a, cudaStream_t s);

}  // namespace detail

namespace {

constexpr float kE4m3Max = 448.0F;
constexpr float kInvSqrt2 = 0.70710678118654752440F;
constexpr unsigned int kFullWarpMask = 0xFFFFFFFFU;
constexpr int kQuantBlockThreads = 256;
constexpr int kWarpsPerBlock = kQuantBlockThreads / 32;
constexpr std::size_t kMaxWarpGridBlocks = 1048576U;

__device__ __forceinline__ float warp_sum_f32(float val) {
    val += __shfl_xor_sync(kFullWarpMask, val, 16);
    val += __shfl_xor_sync(kFullWarpMask, val, 8);
    val += __shfl_xor_sync(kFullWarpMask, val, 4);
    val += __shfl_xor_sync(kFullWarpMask, val, 2);
    val += __shfl_xor_sync(kFullWarpMask, val, 1);
    return val;
}

__device__ __forceinline__ float warp_max_f32(float val) {
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 16));
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 8));
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 4));
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 2));
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 1));
    return val;
}

// Strict-ceil UE8M0 encoder matching v8::detail::ue8m0_encode_from_amax_cpu bit-for-bit:
//   - !(amax > 0.0F) -> kV71Mxfp8Ue8m0ZeroBlock (127, 2^0 = 1.0f)
//   - otherwise strict ceil power-of-2 of (amax / 448.0F) clamped strictly to [1, 253].
__device__ __forceinline__ std::uint8_t encode_ue8m0_strict_ceil_dev(float amax) {
    if (!(amax > 0.0F)) {
        return kV71Mxfp8Ue8m0ZeroBlock;
    }
    const float scaled = amax / kE4m3Max;
#if HYDRA3_V8_SM120A
    std::uint16_t packed = 0U;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;\n" : "=h"(packed) : "f"(scaled));
    const std::uint32_t e = static_cast<std::uint32_t>(packed & 0xFFU);
    if (e < static_cast<std::uint32_t>(kV71Mxfp8Ue8m0Min)) {
        return kV71Mxfp8Ue8m0Min;
    }
    if (e > static_cast<std::uint32_t>(kV71Mxfp8Ue8m0Max)) {
        return kV71Mxfp8Ue8m0Max;
    }
    return static_cast<std::uint8_t>(e);
#else
    const std::uint32_t bits = __float_as_uint(scaled);
    const std::uint32_t exp_field = (bits >> 23U) & 0xFFU;
    if (exp_field == 0xFFU) {
        return kV71Mxfp8Ue8m0Max;
    }
    if (exp_field == 0U) {
        return kV71Mxfp8Ue8m0Min;
    }
    const std::uint32_t e = exp_field + (((bits & 0x007FFFFFU) != 0U) ? 1U : 0U);
    if (e < static_cast<std::uint32_t>(kV71Mxfp8Ue8m0Min)) {
        return kV71Mxfp8Ue8m0Min;
    }
    if (e > static_cast<std::uint32_t>(kV71Mxfp8Ue8m0Max)) {
        return kV71Mxfp8Ue8m0Max;
    }
    return static_cast<std::uint8_t>(e);
#endif
}

__device__ __forceinline__ float decode_ue8m0_inv_dev(std::uint8_t ue8m0) {
    const std::uint32_t inv_bits = (254U - static_cast<std::uint32_t>(ue8m0)) << 23U;
    return __uint_as_float(inv_bits);
}

__device__ __forceinline__ std::uint8_t quant_scaled_to_e4m3_dev(float val, float inv_scale) {
    const float clamped = fminf(fmaxf(val * inv_scale, -kE4m3Max), kE4m3Max);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    std::uint16_t packed = 0U;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;\n" : "=h"(packed) : "f"(clamped));
    return static_cast<std::uint8_t>(packed & 0xFFU);
#else
    const std::uint32_t bits = __float_as_uint(clamped);
    const std::uint32_t sign = (bits >> 24U) & 0x80U;
    const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits == 0U) {
        return static_cast<std::uint8_t>(sign);
    }
    const int exp_unbiased = static_cast<int>((abs_bits >> 23U) & 0xFFU) - 127;
    const std::uint32_t mant = abs_bits & 0x007FFFFFU;
    if (exp_unbiased < -10) {
        return static_cast<std::uint8_t>(sign);
    }
    if (exp_unbiased < -6) {
        const std::uint32_t full_m = 0x00800000U | mant;
        const int shift = (-6 - exp_unbiased) + 20;
        const std::uint32_t half = 1U << static_cast<unsigned int>(shift - 1);
        const std::uint32_t rem = full_m & ((1U << static_cast<unsigned int>(shift)) - 1U);
        std::uint32_t q = full_m >> static_cast<unsigned int>(shift);
        if (rem > half || (rem == half && (q & 1U) != 0U)) {
            ++q;
        }
        return static_cast<std::uint8_t>(sign | q);
    }
    std::uint32_t e_biased = static_cast<std::uint32_t>(exp_unbiased + 7);
    std::uint32_t m3 = mant >> 20U;
    const std::uint32_t rem = mant & 0x000FFFFFU;
    if (rem > 0x00080000U || (rem == 0x00080000U && (m3 & 1U) != 0U)) {
        ++m3;
        if (m3 == 8U) {
            m3 = 0U;
            ++e_biased;
        }
    }
    if (e_biased > 15U || (e_biased == 15U && m3 > 6U)) {
        return static_cast<std::uint8_t>(sign | 0x7EU);
    }
    return static_cast<std::uint8_t>(sign | (e_biased << 3U) | m3);
#endif
}

__global__ __launch_bounds__(kQuantBlockThreads, 4) void v71_rmsnorm_quant_ue8m0_1x32_kernel(
    kernels::V71RmsNormQuantConfig cfg,
    kernels::V71RmsNormQuantViews views
) {
    __shared__ float s_warp_sq[kWarpsPerBlock];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= cfg.rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int width = cfg.width;
    const int num_blocks = width >> 5;

    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    const float* x_row = views.x_f32 + row_off;

    float sq_sum = 0.0F;
    for (int blk = warp; blk < num_blocks; blk += kWarpsPerBlock) {
        const int col = (blk << 5) + lane;
        const float xv = x_row[col];
        sq_sum = fmaf(xv, xv, sq_sum);
    }
    sq_sum = warp_sum_f32(sq_sum);
    if (lane == 0) {
        s_warp_sq[warp] = sq_sum;
    }
    __syncthreads();

    const float total_sq = s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3] +
        s_warp_sq[4] + s_warp_sq[5] + s_warp_sq[6] + s_warp_sq[7];
    const float inv_w = 1.0F / static_cast<float>(width);
    const float rstd = rsqrtf(total_sq * inv_w + cfg.eps);

    std::uint8_t* out_e4m3_row = views.out_e4m3 + row_off;
    std::uint8_t* out_sf_row =
        views.out_ue8m0 + static_cast<std::size_t>(row) * static_cast<std::size_t>(num_blocks);
    __nv_bfloat16* out_bf16_row =
        (cfg.emit_bf16 && views.out_bf16_opt != nullptr) ? (views.out_bf16_opt + row_off) : nullptr;

    for (int blk = warp; blk < num_blocks; blk += kWarpsPerBlock) {
        const int col = (blk << 5) + lane;
        const float g = (views.gamma_f32 != nullptr) ? views.gamma_f32[col] : 1.0F;
        const float y = x_row[col] * rstd * g;
        if (out_bf16_row != nullptr) {
            out_bf16_row[col] = __float2bfloat16(y);
        }
        const float amax = warp_max_f32(fabsf(y));
        const bool zero_blk = !(amax > 0.0F);
        const std::uint8_t ue8m0 =
            zero_blk ? kV71Mxfp8Ue8m0ZeroBlock : encode_ue8m0_strict_ceil_dev(amax);
        const float inv_scale = decode_ue8m0_inv_dev(ue8m0);
        out_e4m3_row[col] = zero_blk ? 0U : quant_scaled_to_e4m3_dev(y, inv_scale);
        if (lane == 0) {
            out_sf_row[blk] = ue8m0;
        }
    }
}

__global__ __launch_bounds__(kQuantBlockThreads, 4) void v71_gelu_erff_quant_ue8m0_1x32_kernel(
    kernels::V71GeluQuantConfig cfg,
    kernels::V71GeluQuantViews views
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t blks_per_row = static_cast<std::size_t>(cfg.width >> 5);
    const std::size_t total_blks = static_cast<std::size_t>(cfg.rows) * blks_per_row;
    const std::size_t start_gw =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kWarpsPerBlock) +
        static_cast<std::size_t>(warp);
    const std::size_t stride_gw =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(kWarpsPerBlock);

    for (std::size_t gw = start_gw; gw < total_blks; gw += stride_gw) {
        const std::size_t elem_off = (gw << 5U) + static_cast<std::size_t>(lane);
        float x = __bfloat162float(views.x_bf16[elem_off]);
        if (views.bias_f32_opt != nullptr) {
            const std::size_t blk = gw % blks_per_row;
            const std::size_t col = (blk << 5U) + static_cast<std::size_t>(lane);
            x += views.bias_f32_opt[col];
        }
        const float y = 0.5F * x * (1.0F + erff(x * kInvSqrt2));
        const float amax = warp_max_f32(fabsf(y));
        const bool zero_blk = !(amax > 0.0F);
        const std::uint8_t ue8m0 =
            zero_blk ? kV71Mxfp8Ue8m0ZeroBlock : encode_ue8m0_strict_ceil_dev(amax);
        const float inv_scale = decode_ue8m0_inv_dev(ue8m0);
        views.out_e4m3[elem_off] = zero_blk ? 0U : quant_scaled_to_e4m3_dev(y, inv_scale);
        if (lane == 0) {
            views.out_ue8m0[gw] = ue8m0;
        }
    }
}

__global__ __launch_bounds__(kQuantBlockThreads, 4) void v71_quant_f32_to_ue8m0_1x32_kernel(
    kernels::V71QuantF32ToMxfp8Config cfg,
    kernels::V71QuantF32ToMxfp8Views views
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t blks_per_row = static_cast<std::size_t>(cfg.cols >> 5);
    const std::size_t total_blks = static_cast<std::size_t>(cfg.rows) * blks_per_row;
    const std::size_t start_gw =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kWarpsPerBlock) +
        static_cast<std::size_t>(warp);
    const std::size_t stride_gw =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(kWarpsPerBlock);

    for (std::size_t gw = start_gw; gw < total_blks; gw += stride_gw) {
        const std::size_t elem_off = (gw << 5U) + static_cast<std::size_t>(lane);
        const float val = views.src_f32[elem_off];
        const float amax = warp_max_f32(fabsf(val));
        const bool zero_blk = !(amax > 0.0F);
        const std::uint8_t ue8m0 =
            zero_blk ? kV71Mxfp8Ue8m0ZeroBlock : encode_ue8m0_strict_ceil_dev(amax);
        const float inv_scale = decode_ue8m0_inv_dev(ue8m0);
        views.dst_e4m3[elem_off] = zero_blk ? 0U : quant_scaled_to_e4m3_dev(val, inv_scale);
        if (lane == 0) {
            views.dst_ue8m0[gw] = ue8m0;
        }
    }
}

[[nodiscard]] unsigned int warp_grid_blocks(std::size_t total_blks) noexcept {
    const std::size_t need = (total_blks + static_cast<std::size_t>(kWarpsPerBlock) - 1U) /
        static_cast<std::size_t>(kWarpsPerBlock);
    return static_cast<unsigned int>(std::min<std::size_t>(need, kMaxWarpGridBlocks));
}

struct Mxfp8GemmCallArgs {
    int m = 0;
    int n = 0;
    int k = 0;
    const std::uint8_t* a_e4m3 = nullptr;
    const std::uint8_t* a_sf = nullptr;
    const std::uint8_t* b_e4m3 = nullptr;
    const std::uint8_t* b_sf = nullptr;
};

// Note: v8_mxfp8_fwd_dx_sm120a accumulates into float* when accumulate_f32 == true
// and overwrites __nv_bfloat16* when accumulate_f32 == false. Zero the FP32 destination
// before each FP32-output GEMM so full Tensor Core FP32 precision is preserved cleanly.
void run_mxfp8_gemm(
    const Mxfp8GemmCallArgs& a,
    void* d_out,
    bool accumulate_f32,
    cudaStream_t stream
) {
    if (accumulate_f32) {
        const std::size_t out_bytes =
            static_cast<std::size_t>(a.m) * static_cast<std::size_t>(a.n) * sizeof(float);
        cuda_check(cudaMemsetAsync(d_out, 0, out_bytes, stream), "v71 mxfp8 zero f32 dst");
    }
    hydra3::kernels::v8::Fp8GemmConfig gemm_cfg{};
    gemm_cfg.m = a.m;
    gemm_cfg.n = a.n;
    gemm_cfg.k = a.k;
    gemm_cfg.a_type = hydra3::kernels::v8::V8Fp8ElemType::E4M3;
    gemm_cfg.b_type = hydra3::kernels::v8::V8Fp8ElemType::E4M3;
    gemm_cfg.scale_mode = hydra3::kernels::v8::V8Fp8ScaleGranularity::Native;
    gemm_cfg.is_dx = false;
    gemm_cfg.accumulate_f32 = accumulate_f32;
    gemm_cfg.deterministic_reduce = true;
    gemm_cfg.split_k = 1;

    hydra3::kernels::v8::Fp8GemmViews gemm_views{};
    gemm_views.a_fp8 = a.a_e4m3;
    gemm_views.sfa_ue8m0 = a.a_sf;
    gemm_views.b_fp8 = a.b_e4m3;
    gemm_views.sfb_ue8m0 = a.b_sf;
    gemm_views.bias_opt = nullptr;
    gemm_views.d_out = d_out;
    hydra3::kernels::v8::launch_v8_fp8_gemm_fwd_or_dx(gemm_cfg, gemm_views, stream);
}

struct V71FwdRunCtx {
    V71PolicyRunner* runner = nullptr;
    const V71PolicyParams* params = nullptr;
    V71ForwardWorkspace* ws = nullptr;
    cudaStream_t stream = nullptr;

    void lin(
        PrecisionMode mode,
        int m,
        int n,
        int k,
        const float* x,
        int w_id,
        int b_id,
        float* y
    ) const {
        const detail::V71LinearFwdArgs args{
            &runner->cublas(),
            mode,
            m,
            n,
            k,
            x,
            params->f32_ptr(w_id),
            (mode == PrecisionMode::Bf16Sr) ? params->bf16_ptr(w_id) : nullptr,
            (b_id >= 0) ? params->f32_ptr(b_id) : nullptr,
            y,
            (mode == PrecisionMode::Bf16Sr) ? ws->bf16_act_a : nullptr,
            false
        };
        detail::v71_linear_fwd(args, stream);
    }

    void f32_lin(int m, int n, int k, const float* x, int w_id, int b_id, float* y) const {
        lin(PrecisionMode::Fp32, m, n, k, x, w_id, b_id, y);
    }

    void rms(int rows, const float* x, int g_id, float* y, float* rstd) const {
        const V71ModelConfig& cfg = params->config();
        const float* g = (g_id >= 0) ? params->f32_ptr(g_id) : nullptr;
        kernels::launch_v71_rmsnorm_fwd(
            {rows, cfg.width, cfg.rms_eps, false},
            {x, g, y, rstd},
            stream
        );
    }

    void gelu(int rows, int cols, const float* x, int b_id, float* y) const {
        const float* b = (b_id >= 0) ? params->f32_ptr(b_id) : nullptr;
        kernels::launch_v71_gelu_erff_fwd(
            {rows, cols, b != nullptr},
            {x, b, y, nullptr, nullptr, nullptr},
            stream
        );
    }

    void attnres(int bt, int sublayer) const {
        const V71ModelConfig& cfg = params->config();
        const float* ar_q = params->f32_ptr(params->ids().attnres_q);
        const std::size_t q_off =
            static_cast<std::size_t>(sublayer) * static_cast<std::size_t>(cfg.width);
        kernels::launch_v71_sublayer_attnres_fwd(
            {bt, cfg.width, sublayer + 1, cfg.attnres_queries(), cfg.rms_eps},
            {ws->v_bank, ar_q + q_off, ws->sub_out, nullptr, nullptr},
            stream
        );
    }
};

void run_mxfp8_encoder_blocks(
    const V71FwdRunCtx& ctx,
    const V71Mxfp8WeightPack& pack,
    V71Mxfp8EncoderWorkspace& mx_ws,
    int batch
) {
    const V71ModelConfig& cfg = ctx.params->config();
    const V71ParamIds& ids = ctx.params->ids();
    V71ForwardWorkspace& ws = *ctx.ws;
    const int bt = batch * kTokenCount;
    const int w = cfg.width;
    const int h = cfg.heads;
    const int hd = cfg.head_dim();
    const int f = cfg.ff;
    const std::size_t bt_w = static_cast<std::size_t>(bt) * static_cast<std::size_t>(w);

    for (int l = 0; l < cfg.depth; ++l) {
        const auto& b_ids = ids.blocks[static_cast<std::size_t>(l)];
        const auto& b_mx = pack.block(l);
        const int s_attn = 2 * l;
        const int s_ff = 2 * l + 1;

        ctx.attnres(bt, s_attn);
        kernels::launch_v71_rmsnorm_quant_ue8m0_1x32(
            {bt, w, cfg.rms_eps, false},
            {ws.sub_out,
             ctx.params->f32_ptr(b_ids.norm_attn),
             mx_ws.act_e4m3,
             mx_ws.act_sf,
             nullptr},
            ctx.stream
        );
        run_mxfp8_gemm(
            {bt, 4 * w, w, mx_ws.act_e4m3, mx_ws.act_sf, b_mx.qgkv_e4m3, b_mx.qgkv_sf},
            ws.qgkv,
            true,
            ctx.stream
        );
        kernels::launch_v71_qk_rmsnorm_fwd(
            {bt, h, hd, 4 * w, cfg.rms_eps},
            {ws.qgkv,
             ctx.params->f32_ptr(b_ids.q_norm),
             ctx.params->f32_ptr(b_ids.k_norm),
             ws.q_norm,
             ws.k_norm,
             ws.q_rstd,
             ws.k_rstd},
            ctx.stream
        );
        kernels::launch_v71_attn_g1_fwd(
            {batch, kTokenCount, h, hd, false},
            {ws.q_norm, ws.k_norm, ws.qgkv, ws.attn_gated, nullptr, nullptr, nullptr},
            ctx.stream
        );
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {bt, w},
            {ws.attn_gated, mx_ws.act_e4m3, mx_ws.act_sf},
            ctx.stream
        );
        run_mxfp8_gemm(
            {bt, w, w, mx_ws.act_e4m3, mx_ws.act_sf, b_mx.attn_out_e4m3, b_mx.attn_out_sf},
            ws.sub_out,
            true,
            ctx.stream
        );
        ctx.rms(
            bt,
            ws.sub_out,
            b_ids.post_attn_norm,
            ws.v_bank + static_cast<std::size_t>(s_attn + 1) * bt_w,
            ws.rstd_tmp
        );

        ctx.attnres(bt, s_ff);
        kernels::launch_v71_rmsnorm_quant_ue8m0_1x32(
            {bt, w, cfg.rms_eps, false},
            {ws.sub_out, ctx.params->f32_ptr(b_ids.norm_ff), mx_ws.act_e4m3, mx_ws.act_sf, nullptr},
            ctx.stream
        );
        run_mxfp8_gemm(
            {bt, f, w, mx_ws.act_e4m3, mx_ws.act_sf, b_mx.ff0_e4m3, b_mx.ff0_sf},
            mx_ws.gemm_out_bf16,
            false,
            ctx.stream
        );
        kernels::launch_v71_gelu_erff_quant_ue8m0_1x32(
            {bt, f},
            {mx_ws.gemm_out_bf16, ctx.params->f32_ptr(b_ids.ff0_b), mx_ws.act_e4m3, mx_ws.act_sf},
            ctx.stream
        );
        run_mxfp8_gemm(
            {bt, w, f, mx_ws.act_e4m3, mx_ws.act_sf, b_mx.ff2_e4m3, b_mx.ff2_sf},
            ws.sub_out,
            true,
            ctx.stream
        );
        ctx.rms(
            bt,
            ws.sub_out,
            b_ids.post_ff_norm,
            ws.v_bank + static_cast<std::size_t>(s_ff + 1) * bt_w,
            ws.rstd_tmp
        );
    }
}

void run_v71_scorer_head(
    const V71FwdRunCtx& ctx,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out
) {
    const V71ModelConfig& cfg = ctx.params->config();
    const V71ParamIds& ids = ctx.params->ids();
    const PrecisionMode prec = ctx.params->precision();
    V71ForwardWorkspace& ws = *ctx.ws;
    const int eff_cap = std::max(in.cand_cap, in.total_cands);
    if (cfg.is_priv_critic || in.desc_i8 == nullptr || out.logits_out == nullptr || eff_cap <= 0) {
        return;
    }

    const int w = cfg.width;
    const auto w_sz = static_cast<std::size_t>(w);
    kernels::launch_v71_scorer_edit_gather_fwd(
        {in.batch, in.total_cands, eff_cap, w, cfg.token_width, cfg.logit_softcap, cfg.rms_eps},
        {in.tokens_f32,
         ws.enc_final,
         in.desc_i8,
         in.offsets,
         in.legal_count,
         ctx.params->f32_ptr(ids.kind_emb),
         ctx.params->f32_ptr(ids.null_tile),
         ws.edit_in,
         ws.desc_in},
        ctx.stream
    );
    ctx.lin(prec, eff_cap, w, 6 * w, ws.edit_in, ids.edit0_w, -1, ws.edit_out);
    ctx.gelu(eff_cap, w, ws.edit_out, ids.edit0_b, ws.edit_h);
    ctx.lin(prec, eff_cap, w, w, ws.edit_h, ids.edit2_w, -1, ws.edit_out);
    ctx.lin(prec, eff_cap, w, 4 * w, ws.desc_in, ids.desc_w, ids.desc_b, ws.desc_out);
    detail::v71_add_inplace_f32(
        ws.desc_out,
        ws.edit_out,
        static_cast<std::size_t>(eff_cap) * w_sz,
        ctx.stream
    );
    ctx.rms(eff_cap, ws.desc_out, -1, ws.score_n0, ws.score_rstd);
    ctx.lin(prec, eff_cap, w, w, ws.score_n0, ids.score1_w, -1, ws.edit_out);
    ctx.gelu(eff_cap, w, ws.edit_out, ids.score1_b, ws.score_h1);
    kernels::launch_v71_scorer_dot_softcap_fwd(
        {in.total_cands, eff_cap, w, cfg.logit_softcap, cfg.rms_eps},
        {ws.score_h1, ctx.params->f32_ptr(ids.score3_w), ws.score_rstd, ws.z_raw, out.logits_out},
        ctx.stream
    );
}

void run_v71_critic_head(
    const V71FwdRunCtx& ctx,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out
) {
    if (out.value_4c_out == nullptr && out.value_hl_out == nullptr) {
        return;
    }
    const V71ModelConfig& cfg = ctx.params->config();
    const V71ParamIds& ids = ctx.params->ids();
    V71ForwardWorkspace& ws = *ctx.ws;
    const int b = in.batch;
    const int bt = b * kTokenCount;
    const int w = cfg.width;
    const int h = cfg.heads;
    const int hd = cfg.head_dim();
    const auto w_sz = static_cast<std::size_t>(w);

    ctx.f32_lin(bt, w, w, ws.enc_final, ids.pma_k_w, -1, ws.pma_k);
    ctx.f32_lin(bt, w, w, ws.enc_final, ids.pma_v_w, -1, ws.pma_v);
    kernels::launch_v71_pma4_fwd(
        {b, kTokenCount, cfg.pma_seeds, h, hd},
        {ctx.params->f32_ptr(ids.pma_q), ws.pma_k, ws.pma_v, ws.pma_pool, nullptr},
        ctx.stream
    );
    ctx.f32_lin(b, w, cfg.pma_seeds * w, ws.pma_pool, ids.pma_out_w, ids.pma_out_b, ws.critic_h0);
    if (cfg.is_priv_critic && in.priv_feats_f32 != nullptr) {
        ctx.f32_lin(
            b,
            w,
            cfg.priv_feat_dim,
            in.priv_feats_f32,
            ids.priv_proj_w,
            -1,
            ws.priv_proj_out
        );
        detail::v71_add_inplace_f32(
            ws.critic_h0,
            ws.priv_proj_out,
            static_cast<std::size_t>(b) * w_sz,
            ctx.stream
        );
    }
    ctx.f32_lin(b, w, w, ws.critic_h0, ids.simba_w1, -1, ws.critic_res);
    ctx.gelu(b, w, ws.critic_res, -1, ws.critic_h1);
    ctx.f32_lin(b, w, w, ws.critic_h1, ids.simba_w2, -1, ws.critic_res);
    kernels::launch_v71_simbav2_fwd(
        {b, w, cfg.rms_eps},
        {ws.critic_h0, ws.critic_res, ctx.params->f32_ptr(ids.simba_alpha), ws.critic_out, nullptr},
        ctx.stream
    );
    if (out.value_4c_out != nullptr) {
        ctx.f32_lin(
            b,
            cfg.critic_classes,
            w,
            ws.critic_out,
            ids.critic_4c_w,
            ids.critic_4c_b,
            out.value_4c_out
        );
        if (cfg.is_priv_critic) {
            ctx.f32_lin(
                b,
                cfg.critic_classes,
                w,
                ws.critic_out,
                ids.priv_delta_w,
                -1,
                ws.priv_proj_out
            );
            const auto v4_n =
                static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.critic_classes);
            detail::v71_add_inplace_f32(out.value_4c_out, ws.priv_proj_out, v4_n, ctx.stream);
        }
    }
    if (out.value_hl_out != nullptr) {
        ctx.f32_lin(
            b,
            cfg.hl_gauss_bins,
            w,
            ws.critic_out,
            ids.critic_hl_w,
            ids.critic_hl_b,
            out.value_hl_out
        );
    }
}

__global__ __launch_bounds__(32, 1) void v71_mxfp8_sm120a_probe_kernel(int* out) {
    if (threadIdx.x == 0U && blockIdx.x == 0U) {
#if HYDRA3_V8_SM120A
        *out = 1;
#else
        *out = 0;
#endif
    }
}

struct ScopedCudaDevice {
    int prev_dev = -1;
    bool switched = false;

    ScopedCudaDevice() = default;
    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice(ScopedCudaDevice&&) = delete;
    ScopedCudaDevice& operator=(ScopedCudaDevice&&) = delete;

    bool enter(int target_dev, int current_dev, bool has_current) noexcept {
        if (has_current && current_dev == target_dev) {
            return true;
        }
        if (cudaSetDevice(target_dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        prev_dev = has_current ? current_dev : -1;
        switched = has_current && (current_dev != target_dev);
        return true;
    }

    ~ScopedCudaDevice() {
        if (switched && prev_dev >= 0) {
            if (cudaSetDevice(prev_dev) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
};

struct ScopedCudaInt {
    int* ptr = nullptr;

    ScopedCudaInt() = default;
    ScopedCudaInt(const ScopedCudaInt&) = delete;
    ScopedCudaInt& operator=(const ScopedCudaInt&) = delete;
    ScopedCudaInt(ScopedCudaInt&&) = delete;
    ScopedCudaInt& operator=(ScopedCudaInt&&) = delete;

    ~ScopedCudaInt() {
        if (ptr != nullptr) {
            if (cudaFree(ptr) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
};

struct ScopedCudaStream {
    cudaStream_t stream = nullptr;

    ScopedCudaStream() = default;
    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ScopedCudaStream(ScopedCudaStream&&) = delete;
    ScopedCudaStream& operator=(ScopedCudaStream&&) = delete;

    ~ScopedCudaStream() {
        if (stream != nullptr) {
            if (cudaStreamDestroy(stream) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
};

struct Sm120aProbeResult {
    bool supported = false;
    bool cacheable = true;
};

[[nodiscard]] bool is_transient_probe_error(cudaError_t err) noexcept {
    return err == cudaErrorStreamCaptureUnsupported || err == cudaErrorStreamCaptureInvalidated ||
        err == cudaErrorStreamCaptureImplicit || err == cudaErrorMemoryAllocation;
}

[[nodiscard]] Sm120aProbeResult probe_sm120a_cubin_on_device(
    int dev,
    int cur_dev,
    bool has_cur_dev
) noexcept {
    ScopedCudaDevice dev_guard;
    if (!dev_guard.enter(dev, cur_dev, has_cur_dev)) {
        return {false, false};
    }

    cudaFuncAttributes attr{};
    const cudaError_t attr_err = cudaFuncGetAttributes(&attr, v71_mxfp8_sm120a_probe_kernel);
    if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(attr_err)};
    }

    ScopedCudaInt d_flag;
    const cudaError_t alloc_err = cudaMalloc(&d_flag.ptr, sizeof(int));
    if (alloc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(alloc_err)};
    }

    ScopedCudaStream probe_stream;
    const cudaError_t stream_err =
        cudaStreamCreateWithFlags(&probe_stream.stream, cudaStreamNonBlocking);
    if (stream_err != cudaSuccess) {
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(stream_err)};
    }

    v71_mxfp8_sm120a_probe_kernel<<<1U, 1U, 0U, probe_stream.stream>>>(d_flag.ptr);
    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        return {false, !is_transient_probe_error(launch_err)};
    }

    int h_flag = 0;
    const cudaError_t copy_err = cudaMemcpyAsync(
        &h_flag,
        d_flag.ptr,
        sizeof(int),
        cudaMemcpyDeviceToHost,
        probe_stream.stream
    );
    if (copy_err != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaStreamSynchronize(probe_stream.stream);
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(copy_err)};
    }

    const cudaError_t sync_err = cudaStreamSynchronize(probe_stream.stream);
    if (sync_err != cudaSuccess) {
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(sync_err)};
    }
    return {h_flag == 1, true};
}

struct Sm120aSupportCache {
    std::mutex mu;
    std::unordered_map<int, bool> by_device;
};

Sm120aSupportCache& sm120a_support_cache() noexcept {
    static Sm120aSupportCache cache;
    return cache;
}

}  // namespace

bool v71_mxfp8_sm120a_supported(int device) noexcept {
    try {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
            (void)cudaGetLastError();
            return false;
        }
        int cur_dev = -1;
        const bool has_cur_dev = (cudaGetDevice(&cur_dev) == cudaSuccess);
        if (!has_cur_dev) {
            (void)cudaGetLastError();
        }
        const int dev = (device < 0) ? cur_dev : device;
        if (dev < 0 || dev >= dev_count) {
            return false;
        }

        auto& cache = sm120a_support_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        if (const auto it = cache.by_device.find(dev); it != cache.by_device.end()) {
            return it->second;
        }

        int major = 0;
        int minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (major != 12 || minor != 0) {
            cache.by_device.emplace(dev, false);
            return false;
        }
        if (hydra3::kernels::v8::make_v8_device_caps(major, minor, 0, 0, 0).arch !=
            hydra3::kernels::v8::V8Arch::Sm120a) {
            cache.by_device.emplace(dev, false);
            return false;
        }

        const Sm120aProbeResult probe = probe_sm120a_cubin_on_device(dev, cur_dev, has_cur_dev);
        if (probe.cacheable) {
            cache.by_device.emplace(dev, probe.supported);
        }
        return probe.supported;
    } catch (...) {
        return false;
    }
}

namespace kernels {

void launch_v71_rmsnorm_quant_ue8m0_1x32(
    const V71RmsNormQuantConfig& cfg,
    const V71RmsNormQuantViews& views,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if (cfg.width <= 0 || (cfg.width % kV71Mxfp8BlockSize) != 0 || views.x_f32 == nullptr ||
        views.out_e4m3 == nullptr || views.out_ue8m0 == nullptr ||
        (cfg.emit_bf16 && views.out_bf16_opt == nullptr)) {
        throw std::invalid_argument("launch_v71_rmsnorm_quant_ue8m0_1x32 invalid arguments");
    }
    const auto grid = static_cast<unsigned int>(cfg.rows);
    v71_rmsnorm_quant_ue8m0_1x32_kernel<<<grid, kQuantBlockThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_gelu_erff_quant_ue8m0_1x32(
    const V71GeluQuantConfig& cfg,
    const V71GeluQuantViews& views,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if (cfg.width <= 0 || (cfg.width % kV71Mxfp8BlockSize) != 0 || views.x_bf16 == nullptr ||
        views.out_e4m3 == nullptr || views.out_ue8m0 == nullptr) {
        throw std::invalid_argument("launch_v71_gelu_erff_quant_ue8m0_1x32 invalid arguments");
    }
    const std::size_t total_blks =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.width >> 5);
    const unsigned int grid = warp_grid_blocks(total_blks);
    v71_gelu_erff_quant_ue8m0_1x32_kernel<<<grid, kQuantBlockThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_quant_f32_to_ue8m0_1x32(
    const V71QuantF32ToMxfp8Config& cfg,
    const V71QuantF32ToMxfp8Views& views,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if (cfg.cols <= 0 || (cfg.cols % kV71Mxfp8BlockSize) != 0 || views.src_f32 == nullptr ||
        views.dst_e4m3 == nullptr || views.dst_ue8m0 == nullptr) {
        throw std::invalid_argument("launch_v71_quant_f32_to_ue8m0_1x32 invalid arguments");
    }
    const std::size_t total_blks =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.cols >> 5);
    const unsigned int grid = warp_grid_blocks(total_blks);
    v71_quant_f32_to_ue8m0_1x32_kernel<<<grid, kQuantBlockThreads, 0U, stream>>>(cfg, views);
}

}  // namespace kernels

V71Mxfp8WeightPack::V71Mxfp8WeightPack(V71ModelConfig cfg) : cfg_(cfg) {
    cfg_.validate();
    if ((cfg_.width % kV71Mxfp8BlockSize) != 0 || (cfg_.ff % kV71Mxfp8BlockSize) != 0) {
        throw std::invalid_argument("V71Mxfp8WeightPack requires width and ff divisible by 32");
    }

    const auto d = static_cast<std::size_t>(cfg_.depth);
    const auto w = static_cast<std::size_t>(cfg_.width);
    const auto f = static_cast<std::size_t>(cfg_.ff);
    const std::size_t w_sf = w / static_cast<std::size_t>(kV71Mxfp8BlockSize);
    const std::size_t f_sf = f / static_cast<std::size_t>(kV71Mxfp8BlockSize);

    struct BlockOffsets {
        std::size_t qgkv_e4m3 = 0U;
        std::size_t qgkv_sf = 0U;
        std::size_t attn_out_e4m3 = 0U;
        std::size_t attn_out_sf = 0U;
        std::size_t ff0_e4m3 = 0U;
        std::size_t ff0_sf = 0U;
        std::size_t ff2_e4m3 = 0U;
        std::size_t ff2_sf = 0U;
    };

    ArenaPlanner planner;
    std::vector<BlockOffsets> offsets(d);
    for (std::size_t l = 0U; l < d; ++l) {
        auto& o = offsets[l];
        o.qgkv_e4m3 = planner.reserve<std::uint8_t>(4U * w * w, 128U);
        o.qgkv_sf = planner.reserve<std::uint8_t>(4U * w * w_sf, 128U);
        o.attn_out_e4m3 = planner.reserve<std::uint8_t>(w * w, 128U);
        o.attn_out_sf = planner.reserve<std::uint8_t>(w * w_sf, 128U);
        o.ff0_e4m3 = planner.reserve<std::uint8_t>(f * w, 128U);
        o.ff0_sf = planner.reserve<std::uint8_t>(f * w_sf, 128U);
        o.ff2_e4m3 = planner.reserve<std::uint8_t>(w * f, 128U);
        o.ff2_sf = planner.reserve<std::uint8_t>(w * f_sf, 128U);
    }

    arena_.allocate(planner.total_bytes(256U));
    blocks_.resize(d);
    for (std::size_t l = 0U; l < d; ++l) {
        const auto& o = offsets[l];
        auto& b = blocks_[l];
        b.qgkv_e4m3 = arena_.at<std::uint8_t>(o.qgkv_e4m3);
        b.qgkv_sf = arena_.at<std::uint8_t>(o.qgkv_sf);
        b.attn_out_e4m3 = arena_.at<std::uint8_t>(o.attn_out_e4m3);
        b.attn_out_sf = arena_.at<std::uint8_t>(o.attn_out_sf);
        b.ff0_e4m3 = arena_.at<std::uint8_t>(o.ff0_e4m3);
        b.ff0_sf = arena_.at<std::uint8_t>(o.ff0_sf);
        b.ff2_e4m3 = arena_.at<std::uint8_t>(o.ff2_e4m3);
        b.ff2_sf = arena_.at<std::uint8_t>(o.ff2_sf);
    }
}

void V71Mxfp8WeightPack::sync_from_params(const V71PolicyParams& params, cudaStream_t stream) {
    const V71ModelConfig& pcfg = params.config();
    if (pcfg.width != cfg_.width || pcfg.depth != cfg_.depth || pcfg.ff != cfg_.ff) {
        throw std::invalid_argument("V71Mxfp8WeightPack::sync_from_params config mismatch");
    }
    const V71ParamIds& ids = params.ids();
    const int w = cfg_.width;
    const int f = cfg_.ff;
    for (int l = 0; l < cfg_.depth; ++l) {
        const auto idx = static_cast<std::size_t>(l);
        const auto& b_ids = ids.blocks[idx];
        const auto& dst = blocks_[idx];
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {4 * w, w},
            {params.f32_ptr(b_ids.qgkv_w), dst.qgkv_e4m3, dst.qgkv_sf},
            stream
        );
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {w, w},
            {params.f32_ptr(b_ids.attn_out_w), dst.attn_out_e4m3, dst.attn_out_sf},
            stream
        );
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {f, w},
            {params.f32_ptr(b_ids.ff0_w), dst.ff0_e4m3, dst.ff0_sf},
            stream
        );
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {w, f},
            {params.f32_ptr(b_ids.ff2_w), dst.ff2_e4m3, dst.ff2_sf},
            stream
        );
    }
}

V71Mxfp8EncoderWorkspace::V71Mxfp8EncoderWorkspace(V71ModelConfig cfg_in, int max_batch_in)
    : cfg(cfg_in), max_batch(max_batch_in) {
    cfg.validate();
    if (max_batch <= 0) {
        throw std::invalid_argument("V71Mxfp8EncoderWorkspace max_batch must be positive");
    }
    if ((cfg.width % kV71Mxfp8BlockSize) != 0 || (cfg.ff % kV71Mxfp8BlockSize) != 0) {
        throw std::invalid_argument(
            "V71Mxfp8EncoderWorkspace requires width and ff divisible by 32"
        );
    }

    const std::size_t max_rows =
        static_cast<std::size_t>(max_batch) * static_cast<std::size_t>(kTokenCount);
    const auto w = static_cast<std::size_t>(cfg.width);
    const auto f = static_cast<std::size_t>(cfg.ff);
    const auto d = static_cast<std::size_t>(cfg.depth);
    const std::size_t max_k = std::max(w, f);
    const std::size_t max_n = std::max(4U * w, f);
    const std::size_t max_k_sf = max_k / static_cast<std::size_t>(kV71Mxfp8BlockSize);

    ArenaPlanner planner;
    const std::size_t o_act_e4m3 = planner.reserve<std::uint8_t>(max_rows * max_k, 128U);
    const std::size_t o_act_sf = planner.reserve<std::uint8_t>(max_rows * max_k_sf, 128U);
    const std::size_t o_gemm_bf16 = planner.reserve<__nv_bfloat16>(max_rows * max_n, 128U);
    const std::size_t o_bias_ff0 = planner.reserve<__nv_bfloat16>(d * f, 128U);

    arena.allocate(planner.total_bytes(256U));
    act_e4m3 = arena.at<std::uint8_t>(o_act_e4m3);
    act_sf = arena.at<std::uint8_t>(o_act_sf);
    gemm_out_bf16 = arena.at<__nv_bfloat16>(o_gemm_bf16);
    bias_ff0_bf16 = arena.at<__nv_bfloat16>(o_bias_ff0);
}

void v71_forward_mxfp8_sm120a(
    V71PolicyRunner& runner,
    const V71PolicyParams& params,
    const V71Mxfp8WeightPack& pack,
    V71ForwardWorkspace& base_ws,
    V71Mxfp8EncoderWorkspace& mx_ws,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out,
    cudaStream_t stream
) {
    const V71ModelConfig& cfg = params.config();
    if (in.batch <= 0 || !v71_mxfp8_sm120a_supported() || (cfg.width % 128) != 0 ||
        (cfg.ff % 128) != 0 || in.batch > mx_ws.max_batch) {
        runner.forward(params, base_ws, in, out, stream);
        return;
    }
    if (params.precision() != base_ws.precision) {
        throw std::invalid_argument("v71_forward_mxfp8_sm120a precision mismatch");
    }
    if (in.batch > base_ws.max_batch || in.cand_cap > base_ws.max_cands ||
        in.total_cands > in.cand_cap) {
        throw std::invalid_argument("v71_forward_mxfp8_sm120a exceeds workspace capacity");
    }
    if (in.tokens_f32 == nullptr) {
        throw std::invalid_argument("v71_forward_mxfp8_sm120a tokens_f32 is null");
    }
    if (pack.config().width != cfg.width || pack.config().depth != cfg.depth ||
        pack.config().ff != cfg.ff || mx_ws.cfg.width != cfg.width || mx_ws.cfg.ff != cfg.ff) {
        throw std::invalid_argument("v71_forward_mxfp8_sm120a pack/workspace config mismatch");
    }

    const V71ParamIds& ids = params.ids();
    const int b = in.batch;
    const int bt = b * kTokenCount;
    const int w = cfg.width;
    const std::size_t bt_w = static_cast<std::size_t>(bt) * static_cast<std::size_t>(w);
    const V71FwdRunCtx ctx{&runner, &params, &base_ws, stream};

    // 1. Stem: linear + roles + stem RMSNorm -> v_bank[0] (strictly FP32/BF16).
    ctx.lin(
        params.precision(),
        bt,
        w,
        cfg.token_width,
        in.tokens_f32,
        ids.feat_w,
        ids.feat_b,
        base_ws.sub_out
    );
    detail::v71_add_roles_f32(
        base_ws.sub_out,
        params.f32_ptr(ids.roles),
        b,
        kTokenCount,
        w,
        stream
    );
    ctx.rms(bt, base_ws.sub_out, ids.stem_norm, base_ws.v_bank, base_ws.rstd_tmp);

    // 2. Encoder blocks: FP32 AttnRes/Norms/QK-Norm/SDPA+G1 + sm_120a block-32 MXFP8 2D GEMMs.
    run_mxfp8_encoder_blocks(ctx, pack, mx_ws, b);

    // 3. Final encoder AttnRes + final RMSNorm (strictly FP32).
    ctx.attnres(bt, cfg.sublayer_count());
    ctx.rms(bt, base_ws.sub_out, ids.final_norm, base_ws.enc_final, base_ws.rstd_tmp);
    if (out.enc_final_out != nullptr && out.enc_final_out != base_ws.enc_final) {
        cuda_check(
            cudaMemcpyAsync(
                out.enc_final_out,
                base_ws.enc_final,
                bt_w * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "v71_forward_mxfp8_sm120a copy enc_final"
        );
    }

    // 4. Cleaned v7.1 Edit Scorer + Gemma-2 Logit Soft-Cap (strictly FP32/BF16).
    run_v71_scorer_head(ctx, in, out);

    // 5. PMA-4 + SimBaV2 + 4c/21-bin HL-Gauss Critic (strictly IEEE FP32).
    run_v71_critic_head(ctx, in, out);
}

}  // namespace hydra3::v71
