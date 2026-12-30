#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/attn_g1_tc_common.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace h100_attn_tc;
using h100_vec::shfl_sum;
using h100_vec::u2f2;

struct alignas(128) AttnFwdSmem {
    Bf16 sk[kSmemRows * kD];
    Bf16 sv[kSmemRows * kD];
    float s_health[kWarps][4];
};

// Hopper 8-CTA/SM BF16 Tensor Core G1 FlashAttention forward for (T=39, HD=64):
// replaces 52 IEEE expf + 34 FP32 divides with fast_exp2f + fsig + __frcp_rn, coalesces BF16
// gate loads + attn_raw/out_gated stores via 4x4 quad transpose (zero SMEM staging round-trip).
__global__ __launch_bounds__(
    kThreads,
    8
) void v71_attn_g1_fwd_bf16_tc_h100_kernel(AttnG1Config cfg, AttnG1TcG4FwdViews v, float scale) {
    __shared__ AttnFwdSmem smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_col = lane & 3;
    const int r0 = warp * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const HeadLayout hl = make_head_layout(cfg.heads);
    const Sz qs = 4U * hl.w;

    const bool ak = load_mat_smem_async(smem.sk, v.k_norm, v.k_norm_bf16, hl.no, hl.w);
    const bool av = load_mat_smem_async(smem.sv, v.qgkv, v.qgkv_bf16, hl.vo, qs);
    if (ak || av) {
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    FragA qa;
    load_a_global(qa, v.q_norm, v.q_norm_bf16, hl.no, hl.w, make_int3(r0, r1, g_col));
    if (ak || av) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const float sc_l2 = scale * kLog2E;
    float s[kNTiles][4];
    float mx0 = -INFINITY;
    float mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        gemm_nt(s[t], qa, smem.sk, t);
        const int c0 = t * 8 + g_col * 2;
        s[t][0] = (c0 < kS) ? (s[t][0] * sc_l2) : -INFINITY;
        s[t][1] = (c0 + 1 < kS) ? (s[t][1] * sc_l2) : -INFINITY;
        s[t][2] = (c0 < kS) ? (s[t][2] * sc_l2) : -INFINITY;
        s[t][3] = (c0 + 1 < kS) ? (s[t][3] * sc_l2) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
        mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));

    float sum0 = 0.0F;
    float sum1 = 0.0F;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        s[t][0] = fast_exp2f(s[t][0] - mx0);
        s[t][1] = fast_exp2f(s[t][1] - mx0);
        s[t][2] = fast_exp2f(s[t][2] - mx1);
        s[t][3] = fast_exp2f(s[t][3] - mx1);
        sum0 += s[t][0] + s[t][1];
        sum1 += s[t][2] + s[t][3];
    }
    sum0 = shfl_sum<2>(sum0);
    sum1 = shfl_sum<2>(sum1);
    if (v.lse_out != nullptr && g_col == 0) {
        st_if(r0 < kS, v.lse_out, hl.lo + sz(r0), fmaf(mx0, kLn2, logf(sum0)));
        st_if(r1 < kS, v.lse_out, hl.lo + sz(r1), fmaf(mx1, kLn2, logf(sum1)));
    }

    const float inv0 = __frcp_rn(sum0);
    const float inv1 = __frcp_rn(sum1);
    FragP pa;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = t0 + 1;
        pa[kk].x = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
        pa[kk].y = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
        pa[kk].z = (t1 < kNTiles) ? pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0) : 0U;
        pa[kk].w = (t1 < kNTiles) ? pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1) : 0U;
    }

    const bool write_bf16 = (v.out_gated_bf16 != nullptr);
    const bool write_raw_bf16 = (v.attn_raw_bf16_out != nullptr);
    const bool bf16_gate = (v.qgkv_bf16 != nullptr);
    const bool do_health = cfg.compute_health && (v.g1_head_stats != nullptr);
    float hs[4]{};
    auto apply_row = [&](int r, float o0, float o1, Sz col, U32 g_packed, U32& raw_u) -> U32 {
        if (r >= kS) {
            raw_u = 0U;
            return 0U;
        }
        const Sz rs = sz(r);
        const Sz n_off = hl.no + rs * hl.w + col;
        st_if(v.attn_raw_out != nullptr, v.attn_raw_out, n_off, make_float2(o0, o1));
        raw_u = write_raw_bf16 ? pack_bf16x2(o0, o1) : 0U;
        const float2 gz = bf16_gate
            ? u2f2(g_packed)
            : *reinterpret_cast<const float2*>(v.qgkv + hl.go + rs * qs + col);
        const float g0 = fsig<false>(gz.x);
        const float g1 = fsig<false>(gz.y);
        const float2 y = make_float2(o0 * g0, o1 * g1);
        st_if(v.out_gated != nullptr, v.out_gated, n_off, y);
        if (do_health) {
            hs[0] += g0 + g1;
            hs[1] = fmaf(g0, g0, fmaf(g1, g1, hs[1]));
            hs[2] += ((g0 < 0.05F) ? 1.0F : 0.0F) + ((g1 < 0.05F) ? 1.0F : 0.0F);
            hs[3] += ((g0 > 0.95F) ? 1.0F : 0.0F) + ((g1 > 0.95F) ? 1.0F : 0.0F);
        }
        return write_bf16 ? pack_bf16x2(y.x, y.y) : 0U;
    };
#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 g0_u[4]{}, g1_u[4]{};
        if (bf16_gate) {
            const Sz gc_off = sz((half * 4 + g_col) * 8);
            const uint4 gv0 = (r0 < kS)
                ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + hl.go + sz(r0) * qs + gc_off)
                : uint4{};
            const uint4 gv1 = (r1 < kS)
                ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + hl.go + sz(r1) * qs + gc_off)
                : uint4{};
            g0_u[0] = gv0.x;
            g0_u[1] = gv0.y;
            g0_u[2] = gv0.z;
            g0_u[3] = gv0.w;
            g1_u[0] = gv1.x;
            g1_u[1] = gv1.y;
            g1_u[2] = gv1.z;
            g1_u[3] = gv1.w;
            transpose_4x4_u32_quad(g_col, g0_u[0], g0_u[1], g0_u[2], g0_u[3]);
            transpose_4x4_u32_quad(g_col, g1_u[0], g1_u[1], g1_u[2], g1_u[3]);
        }
        U32 bf0[4], bf1[4], raw0[4], raw1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            float o[4];
            gemm_pv(o, pa, smem.sv, tj);
            const Sz col = sz(tj * 8 + g_col * 2);
            bf0[j] = apply_row(r0, o[0], o[1], col, g0_u[j], raw0[j]);
            bf1[j] = apply_row(r1, o[2], o[3], col, g1_u[j], raw1[j]);
        }
        const Sz out_col = sz((half * 4 + g_col) * 8);
        if (write_raw_bf16) {
            transpose_4x4_u32_quad(g_col, raw0[0], raw0[1], raw0[2], raw0[3]);
            transpose_4x4_u32_quad(g_col, raw1[0], raw1[1], raw1[2], raw1[3]);
            st_if(
                r0 < kS,
                v.attn_raw_bf16_out,
                hl.no + sz(r0) * hl.w + out_col,
                uint4{raw0[0], raw0[1], raw0[2], raw0[3]}
            );
            st_if(
                r1 < kS,
                v.attn_raw_bf16_out,
                hl.no + sz(r1) * hl.w + out_col,
                uint4{raw1[0], raw1[1], raw1[2], raw1[3]}
            );
        }
        if (write_bf16) {
            transpose_4x4_u32_quad(g_col, bf0[0], bf0[1], bf0[2], bf0[3]);
            transpose_4x4_u32_quad(g_col, bf1[0], bf1[1], bf1[2], bf1[3]);
            st_if(
                r0 < kS,
                v.out_gated_bf16,
                hl.no + sz(r0) * hl.w + out_col,
                uint4{bf0[0], bf0[1], bf0[2], bf0[3]}
            );
            st_if(
                r1 < kS,
                v.out_gated_bf16,
                hl.no + sz(r1) * hl.w + out_col,
                uint4{bf1[0], bf1[1], bf1[2], bf1[3]}
            );
        }
    }
    if (do_health) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            hs[m] = shfl_sum<16>(hs[m]);
            st_if(lane == 0, smem.s_health[warp], sz(m), hs[m]);
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = smem.s_health[0][tid] + smem.s_health[1][tid] + smem.s_health[2][tid];
            if (tot != 0.0F) {
                atomicAdd(v.g1_head_stats + hl.h * 4 + tid, tot);
            }
        }
    }
}

void ensure_h100_fwd_smem_carveout(cudaStream_t s) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if ((done_mask.load(std::memory_order_relaxed) & bit) == 0ULL &&
        cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
        constexpr auto kAttr = cudaFuncAttributePreferredSharedMemoryCarveout;
        (void)cudaFuncSetAttribute(v71_attn_g1_fwd_bf16_tc_h100_kernel, kAttr, 100);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

bool try_launch_v71_attn_g1_fwd_tc_h100(
    const AttnG1Config& cfg,
    const AttnG1TcG4FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 ||
        !has_view(v.q_norm, v.q_norm_bf16) || !has_view(v.k_norm, v.k_norm_bf16) ||
        !has_view(v.qgkv, v.qgkv_bf16) || !has_view(v.out_gated, v.out_gated_bf16)) {
        return false;
    }
    ensure_h100_fwd_smem_carveout(stream);
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v71_attn_g1_fwd_bf16_tc_h100_kernel<<<blocks, kThreads, 0U, stream>>>(cfg, v, kScale);
    return true;
}

}  // namespace hydra3::v71::kernels
