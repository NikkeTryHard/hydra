#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "detail/bf16_mma_common.cuh"
#include "detail/mxfp8_common.cuh"
#include "detail/trainer_internal.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

// Persistent 3-stage BF16 Tensor Core Critic forward kernel (sm_80+ and sm_120a, W=128).
// Fuses gather_pair_ln(encoded[:, idx0], encoded[:, idx1]) + critic1(256->128)+GELU
// + dot(critic_h1, critic3_w) + critic3_b -> values_f32 into one launch.
template <bool kSaveTrain>
__global__ __launch_bounds__(256, 1) void critic_fwd_bf16_kernel(CriticFwdParams p, int batch) {
    using detail::kScorerFullMask;
    using detail::kScorerLnEps;
    using detail::sc_cp_async_cg_16;
    using detail::sc_gelu_pair;
    using detail::sc_gemm_slab_64x128_k64;
    using detail::sc_transpose_4x4;

    constexpr int kBM = 64;
    constexpr int kD = 128;
    constexpr int kSlabBytesA = kBM * 128;  // 8 KiB
    constexpr int kSlabBytesW = kD * 128;  // 16 KiB

    extern __shared__ std::uint8_t smem_raw[];
    std::uint8_t* sAct = smem_raw;  // 4 slabs x 8 KiB = 32 KiB
    std::uint8_t* sW = sAct + 4 * kSlabBytesA;  // 2 slots x 16 KiB = 32 KiB
    auto* sLN = reinterpret_cast<float*>(sW + 2 * kSlabBytesW);  // 2 KiB

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_worker = static_cast<int>(blockIdx.x);
    const int m_stride = static_cast<int>(gridDim.x);
    const int m_tiles = (batch + kBM - 1) / kBM;
    if (m_worker >= m_tiles) {
        return;
    }

    const auto sAct_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sAct));
    const auto sW_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sW));
    const int load_c = tid & 7;
    const int load_r0 = tid >> 3;

    auto issue_w = [&](int slot, int k_slab) {
        const std::uint32_t dst_base = sW_base + static_cast<std::uint32_t>(slot * kSlabBytesW);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = load_r0 + s * 32;
            const int c_swiz = load_c ^ (r & 7);
            sc_cp_async_cg_16(
                dst_base + static_cast<std::uint32_t>(r * 128 + (c_swiz << 4)),
                p.critic1_w + static_cast<std::size_t>(r) * (2U * kD) +
                    static_cast<std::size_t>(k_slab * 64 + load_c * 8)
            );
        }
    };

    const int warp_m = (warp >> 1) * 16;
    const int half_n = warp & 1;
    const int warp_n = half_n * 64;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int g_row = lane >> 2;
    const int q_id = lane & 3;
    const int g_col = q_id * 2;
    const float critic3_b_val =
        (p.critic3_b != nullptr) ? __bfloat162float(__ldg(p.critic3_b)) : 0.0f;

    for (int mt = m_worker; mt < m_tiles; mt += m_stride) {
        const int mb = mt * kBM;

        // 1. Gather (idx0, idx1) from encoded and run LayerNorm(256) -> sAct[0..3].
        uint4 raw_l[2][2];
        uint4 raw_r[2][2];
        const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gb = mb + r;
            const bool valid = (gb < batch);
            const std::size_t b_base =
                static_cast<std::size_t>(gb) * static_cast<std::size_t>(kTokenCount) * kD;
            const std::size_t off0 = b_base + static_cast<std::size_t>(p.idx0) * kD + warp_n;
            const std::size_t off1 = b_base + static_cast<std::size_t>(p.idx1) * kD + warp_n;
            raw_l[sub][0] =
                valid ? *reinterpret_cast<const uint4*>(p.encoded + off0 + q_id * 8) : z4;
            raw_l[sub][1] =
                valid ? *reinterpret_cast<const uint4*>(p.encoded + off0 + 32 + q_id * 8) : z4;
            raw_r[sub][0] =
                valid ? *reinterpret_cast<const uint4*>(p.encoded + off1 + q_id * 8) : z4;
            raw_r[sub][1] =
                valid ? *reinterpret_cast<const uint4*>(p.encoded + off1 + 32 + q_id * 8) : z4;
        }

        std::uint32_t lv_u32[2][8];
        std::uint32_t rv_u32[2][8];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const uint4 tl0 = sc_transpose_4x4(raw_l[sub][0], q_id);
            const uint4 tl1 = sc_transpose_4x4(raw_l[sub][1], q_id);
            const uint4 tr0 = sc_transpose_4x4(raw_r[sub][0], q_id);
            const uint4 tr1 = sc_transpose_4x4(raw_r[sub][1], q_id);
            lv_u32[sub][0] = tl0.x;
            lv_u32[sub][1] = tl0.y;
            lv_u32[sub][2] = tl0.z;
            lv_u32[sub][3] = tl0.w;
            lv_u32[sub][4] = tl1.x;
            lv_u32[sub][5] = tl1.y;
            lv_u32[sub][6] = tl1.z;
            lv_u32[sub][7] = tl1.w;
            rv_u32[sub][0] = tr0.x;
            rv_u32[sub][1] = tr0.y;
            rv_u32[sub][2] = tr0.z;
            rv_u32[sub][3] = tr0.w;
            rv_u32[sub][4] = tr1.x;
            rv_u32[sub][5] = tr1.y;
            rv_u32[sub][6] = tr1.z;
            rv_u32[sub][7] = tr1.w;
            float sum = 0.0f;
            float sum2 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                __nv_bfloat162 lv{};
                __nv_bfloat162 rv{};
                std::memcpy(&lv, &lv_u32[sub][ni], sizeof(lv));
                std::memcpy(&rv, &rv_u32[sub][ni], sizeof(rv));
                const float2 lf = __bfloat1622float2(lv);
                const float2 rf = __bfloat1622float2(rv);
                sum += lf.x + lf.y + rf.x + rf.y;
                sum2 += lf.x * lf.x + lf.y * lf.y + rf.x * rf.x + rf.y * rf.y;
            }
            sum += __shfl_xor_sync(kScorerFullMask, sum, 1);
            sum2 += __shfl_xor_sync(kScorerFullMask, sum2, 1);
            sum += __shfl_xor_sync(kScorerFullMask, sum, 2);
            sum2 += __shfl_xor_sync(kScorerFullMask, sum2, 2);
            if (q_id == 0) {
                sLN[r * 4 + half_n * 2 + 0] = sum;
                sLN[r * 4 + half_n * 2 + 1] = sum2;
            }
        }
        issue_w(0, 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gb = mb + r;
            const float mean = (sLN[r * 4 + 0] + sLN[r * 4 + 2]) * (1.0f / 256.0f);
            const float var =
                fmaxf((sLN[r * 4 + 1] + sLN[r * 4 + 3]) * (1.0f / 256.0f) - mean * mean, 0.0f);
            const float rstd = rsqrtf(var + kScorerLnEps);
            if constexpr (kSaveTrain) {
                if (gb < batch && half_n == 0 && q_id == 0) {
                    if (p.critic_mean != nullptr) {
                        p.critic_mean[gb] = mean;
                    }
                    if (p.critic_rstd != nullptr) {
                        p.critic_rstd[gb] = rstd;
                    }
                }
            }
            std::uint32_t cl_u32[8];
            std::uint32_t cr_u32[8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                __nv_bfloat162 lv{};
                __nv_bfloat162 rv{};
                std::memcpy(&lv, &lv_u32[sub][ni], sizeof(lv));
                std::memcpy(&rv, &rv_u32[sub][ni], sizeof(rv));
                const float2 lf = __bfloat1622float2(lv);
                const float2 rf = __bfloat1622float2(rv);
                const float2 gl = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.critic_ln_w + c))
                );
                const float2 bl = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.critic_ln_b + c))
                );
                const float2 grw = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.critic_ln_w + kD + c))
                );
                const float2 brw = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.critic_ln_b + kD + c))
                );
                const __nv_bfloat162 yl = __floats2bfloat162_rn(
                    (lf.x - mean) * rstd * gl.x + bl.x,
                    (lf.y - mean) * rstd * gl.y + bl.y
                );
                const __nv_bfloat162 yr = __floats2bfloat162_rn(
                    (rf.x - mean) * rstd * grw.x + brw.x,
                    (rf.y - mean) * rstd * grw.y + brw.y
                );
                std::memcpy(&cl_u32[ni], &yl, sizeof(yl));
                std::memcpy(&cr_u32[ni], &yr, sizeof(yr));
            }
            const uint4 l0 =
                sc_transpose_4x4(make_uint4(cl_u32[0], cl_u32[1], cl_u32[2], cl_u32[3]), q_id);
            const uint4 l1 =
                sc_transpose_4x4(make_uint4(cl_u32[4], cl_u32[5], cl_u32[6], cl_u32[7]), q_id);
            const uint4 r0 =
                sc_transpose_4x4(make_uint4(cr_u32[0], cr_u32[1], cr_u32[2], cr_u32[3]), q_id);
            const uint4 r1 =
                sc_transpose_4x4(make_uint4(cr_u32[4], cr_u32[5], cr_u32[6], cr_u32[7]), q_id);
            const int sw0 = q_id ^ (r & 7);
            const int sw1 = (4 + q_id) ^ (r & 7);
            *reinterpret_cast<uint4*>(sAct + half_n * kSlabBytesA + r * 128 + (sw0 << 4)) = l0;
            *reinterpret_cast<uint4*>(sAct + half_n * kSlabBytesA + r * 128 + (sw1 << 4)) = l1;
            *reinterpret_cast<uint4*>(sAct + (2 + half_n) * kSlabBytesA + r * 128 + (sw0 << 4)) =
                r0;
            *reinterpret_cast<uint4*>(sAct + (2 + half_n) * kSlabBytesA + r * 128 + (sw1 << 4)) =
                r1;
            if constexpr (kSaveTrain) {
                if (gb < batch && p.critic_ln != nullptr) {
                    const std::size_t base = static_cast<std::size_t>(gb) * (2U * kD) + warp_n;
                    *reinterpret_cast<uint4*>(p.critic_ln + base + q_id * 8) = l0;
                    *reinterpret_cast<uint4*>(p.critic_ln + base + 32 + q_id * 8) = l1;
                    *reinterpret_cast<uint4*>(p.critic_ln + base + kD + q_id * 8) = r0;
                    *reinterpret_cast<uint4*>(p.critic_ln + base + kD + 32 + q_id * 8) = r1;
                }
            }
        }

        // 2. critic1 (256 -> 128) + bias + GELU + dot(critic3_w) + critic3_b.
        float acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] = 0.0f;
            acc[ni][1] = 0.0f;
            acc[ni][2] = 0.0f;
            acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int slot = ks & 1;
            if (ks + 1 < 4) {
                issue_w(slot ^ 1, ks + 1);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();
            sc_gemm_slab_64x128_k64(
                acc,
                sAct_base + static_cast<std::uint32_t>(ks * kSlabBytesA),
                sW_base + static_cast<std::uint32_t>(slot * kSlabBytesW),
                warp_m,
                warp_n,
                a_lane_r,
                a_lane_c,
                b_lane_r,
                b_lane_c
            );
            __syncthreads();
        }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gb = mb + r;
            std::uint32_t pre_u32[8];
            std::uint32_t act_u32[8];
            float dot = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 bf = (p.critic1_b != nullptr)
                    ? __bfloat1622float2(
                          __ldg(reinterpret_cast<const __nv_bfloat162*>(p.critic1_b + c))
                      )
                    : make_float2(0.0f, 0.0f);
                const float p0 = acc[ni][sub * 2 + 0] + bf.x;
                const float p1 = acc[ni][sub * 2 + 1] + bf.y;
                if constexpr (kSaveTrain) {
                    const __nv_bfloat162 pv = __floats2bfloat162_rn(p0, p1);
                    std::memcpy(&pre_u32[ni], &pv, sizeof(pv));
                }
                const float2 gv = sc_gelu_pair(p0, p1);
                const __nv_bfloat162 av = __floats2bfloat162_rn(gv.x, gv.y);
                if constexpr (kSaveTrain) {
                    std::memcpy(&act_u32[ni], &av, sizeof(av));
                }
                const float2 af = __bfloat1622float2(av);
                const float2 w3 = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.critic3_w + c))
                );
                dot += af.x * w3.x + af.y * w3.y;
            }
            if constexpr (kSaveTrain) {
                const std::size_t off = static_cast<std::size_t>(gb) * kD + warp_n;
                if (p.critic_h1_pre != nullptr) {
                    const uint4 p0 = sc_transpose_4x4(
                        make_uint4(pre_u32[0], pre_u32[1], pre_u32[2], pre_u32[3]),
                        q_id
                    );
                    const uint4 p1 = sc_transpose_4x4(
                        make_uint4(pre_u32[4], pre_u32[5], pre_u32[6], pre_u32[7]),
                        q_id
                    );
                    if (gb < batch) {
                        *reinterpret_cast<uint4*>(p.critic_h1_pre + off + q_id * 8) = p0;
                        *reinterpret_cast<uint4*>(p.critic_h1_pre + off + 32 + q_id * 8) = p1;
                    }
                }
                if (p.critic_h1 != nullptr) {
                    const uint4 a0 = sc_transpose_4x4(
                        make_uint4(act_u32[0], act_u32[1], act_u32[2], act_u32[3]),
                        q_id
                    );
                    const uint4 a1 = sc_transpose_4x4(
                        make_uint4(act_u32[4], act_u32[5], act_u32[6], act_u32[7]),
                        q_id
                    );
                    if (gb < batch) {
                        *reinterpret_cast<uint4*>(p.critic_h1 + off + q_id * 8) = a0;
                        *reinterpret_cast<uint4*>(p.critic_h1 + off + 32 + q_id * 8) = a1;
                    }
                }
            }
            dot += __shfl_xor_sync(kScorerFullMask, dot, 1);
            dot += __shfl_xor_sync(kScorerFullMask, dot, 2);
            if (q_id == 0) {
                sLN[r * 2 + half_n] = dot;
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gb = mb + r;
            if (gb < batch && half_n == 0 && q_id == 0) {
                p.values_f32[gb] = sLN[r * 2 + 0] + sLN[r * 2 + 1] + critic3_b_val;
            }
        }
        __syncthreads();
    }
}

}  // namespace

namespace detail {

void ensure_critic_fwd_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(critic_fwd_bf16_kernel<true>),
            kScorerMlpDynSmemBytes
        );
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(critic_fwd_bf16_kernel<false>),
            kScorerMlpDynSmemBytes
        );
    });
}

}  // namespace detail

void prepare_scorer_mlp_kernels() noexcept {
    (void)detail::query_sm_count();
    detail::ensure_scorer_mlp_fwd_carveout(nullptr);
    detail::ensure_critic_fwd_carveout(nullptr);
    detail::ensure_bf16_dw_splitk_carveout(nullptr);
    detail::ensure_scorer_mlp_bwd_carveout(nullptr);
}

void launch_critic_fwd_bf16(
    const CriticFwdParams& params,
    int batch,
    bool save_train,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    detail::ensure_critic_fwd_carveout(stream);
    const int m_tiles = (batch + 63) / 64;
    const int max_ctas = detail::query_sm_count();
    const unsigned int grid = static_cast<unsigned int>((m_tiles < max_ctas) ? m_tiles : max_ctas);
    if (save_train) {
        critic_fwd_bf16_kernel<true>
            <<<grid, 256U, static_cast<std::size_t>(detail::kScorerMlpDynSmemBytes), stream>>>(
                params,
                batch
            );
    } else {
        critic_fwd_bf16_kernel<false>
            <<<grid, 256U, static_cast<std::size_t>(detail::kScorerMlpDynSmemBytes), stream>>>(
                params,
                batch
            );
    }
}

}  // namespace hydra3::kernels

namespace hydra3::detail {

void forward_bf16_critic(
    CublasLtContext& cublas,
    const PolicyParams& params,
    const __nv_bfloat16* encoded,
    __nv_bfloat16* critic_ln,
    float* critic_mean,
    float* critic_rstd,
    __nv_bfloat16* critic_h1_pre,
    __nv_bfloat16* critic_h1,
    float* values_f32,
    int batch,
    bool save_train,
    cudaStream_t stream
) {
    if (batch <= 0 || values_f32 == nullptr) {
        return;
    }
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int W = cfg.width;
    if (W == 128 && cfg.critic_classes == 1) {
        kernels::CriticFwdParams cp{};
        cp.encoded = encoded;
        cp.critic_ln_w = params.bf16(ids.critic_ln_w);
        cp.critic_ln_b = params.bf16(ids.critic_ln_b);
        cp.critic1_w = params.bf16(ids.critic1_w);
        cp.critic1_b = params.bf16(ids.critic1_b);
        cp.critic3_w = params.bf16(ids.critic3_w);
        cp.critic3_b = params.bf16(ids.critic3_b);
        cp.critic_ln = critic_ln;
        cp.critic_mean = critic_mean;
        cp.critic_rstd = critic_rstd;
        cp.critic_h1_pre = critic_h1_pre;
        cp.critic_h1 = critic_h1;
        cp.values_f32 = values_f32;
        cp.idx0 = kMatchToken;
        cp.idx1 = kSelfSeatToken;
        kernels::launch_critic_fwd_bf16(cp, batch, save_train, stream);
        return;
    }
    kernels::launch_gather_pair_ln_fwd_bf16(
        encoded,
        params.bf16(ids.critic_ln_w),
        params.bf16(ids.critic_ln_b),
        critic_ln,
        critic_mean,
        critic_rstd,
        batch,
        kTokenCount,
        kMatchToken,
        kSelfSeatToken,
        W,
        stream
    );
    cublas.linear_bf16(
        batch,
        W,
        2 * W,
        critic_ln,
        params.bf16(ids.critic1_w),
        params.bf16(ids.critic1_b),
        critic_h1,
        (save_train && critic_h1_pre != nullptr) ? GemmEpilogue::GeluAuxBias
                                                 : GemmEpilogue::GeluBias,
        save_train ? critic_h1_pre : nullptr,
        stream
    );
    if (cfg.critic_classes == 1) {
        kernels::launch_dot1_bias_bf16(
            critic_h1,
            params.bf16(ids.critic3_w),
            params.bf16(ids.critic3_b),
            values_f32,
            batch,
            W,
            stream
        );
    } else {
        kernels::launch_critic_head_c_fwd_bf16(
            critic_h1,
            params.bf16(ids.critic3_w),
            params.bf16(ids.critic3_b),
            values_f32,
            batch,
            W,
            cfg.critic_classes,
            stream
        );
    }
}

}  // namespace hydra3::detail
