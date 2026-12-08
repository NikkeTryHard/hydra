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

constexpr int kBwdMinBlocks = 6;

struct alignas(128) AttnBwdSmem {
    Bf16 sdo[kSmemRows * kD];
    Bf16Alias u_k_ds;
    Bf16Alias u_v_p_q;
};

__device__ __forceinline__ void mma_store(
    const Bf16* sb,
    const FragP& a,
    float* fdst,
    Bf16* bdst,
    Sz base,
    Sz st
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2);
    const int r1 = r0 + 8;
#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 bf0[4], bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            float o[4];
            gemm_pv(o, a, sb, tj);
            if (fdst != nullptr) {
                const Sz col = sz(tj * 8 + gc * 2);
                st_if(r0 < kS, fdst, base + sz(r0) * st + col, make_float2(o[0], o[1]));
                st_if(r1 < kS, fdst, base + sz(r1) * st + col, make_float2(o[2], o[3]));
            }
            bf0[j] = pack_bf16x2(o[0], o[1]);
            bf1[j] = pack_bf16x2(o[2], o[3]);
        }
        if (bdst != nullptr) {
            transpose_4x4_u32_quad(gc, bf0[0], bf0[1], bf0[2], bf0[3]);
            transpose_4x4_u32_quad(gc, bf1[0], bf1[1], bf1[2], bf1[3]);
            const Sz col = sz((half * 4 + gc) * 8);
            st_if(r0 < kS, bdst, base + sz(r0) * st + col, uint4{bf0[0], bf0[1], bf0[2], bf0[3]});
            st_if(r1 < kS, bdst, base + sz(r1) * st + col, uint4{bf1[0], bf1[1], bf1[2], bf1[3]});
        }
    }
}

__device__ __forceinline__ void dg_mixed(
    const AttnG1TcG4BwdViews& v,
    Sz no,
    Sz go,
    uint4& dr,
    uint4& dg,
    float& acc
) {
    auto h4 = [&](Sz o_n, Sz o_g, U32& r_lo, U32& r_hi, U32& g_lo, U32& g_hi) {
        const float4 d = load_f32x4(v.d_out_gated, v.d_out_gated_bf16, o_n);
        const float4 r = load_f32x4(v.attn_raw, v.attn_raw_bf16, o_n);
        const float4 g = load_f32x4(v.qgkv, v.qgkv_bf16, o_g);
        const float2 a = dg_f2<false>({d.x, d.y}, {r.x, r.y}, {g.x, g.y}, r_lo, acc);
        const float2 b = dg_f2<false>({d.z, d.w}, {r.z, r.w}, {g.z, g.w}, r_hi, acc);
        st_if(v.dqgkv != nullptr, v.dqgkv, o_g, make_float4(a.x, a.y, b.x, b.y));
        g_lo = pack_bf16x2(a.x, a.y);
        g_hi = pack_bf16x2(b.x, b.y);
    };
    h4(no, go, dr.x, dr.y, dg.x, dg.y);
    h4(no + 4U, go + 4U, dr.z, dr.w, dg.z, dg.w);
}

// Hopper 7-CTA/SM BF16 Tensor Core G1 FlashAttention backward for (T=39, HD=64).
__global__ __launch_bounds__(
    kThreads,
    kBwdMinBlocks
) void v71_attn_g1_bwd_bf16_tc_h100_kernel(AttnG1Config cfg, AttnG1TcG4BwdViews v, float scale) {
    __shared__ AttnBwdSmem smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_col = lane & 3;
    const int r0 = warp * 16 + (lane >> 2);
    const int r1 = r0 + 8;

    // Hopper 8-CTA/SM (<=80-reg) BF16 TC G1 FlashAttention backward:
    // overlaps K and V cp.async DMA into SMEM with dG + sdo + D_i + Q global loads, and
    // recomputes head offsets per phase to keep register count <= 80 on sm_90a.
    float d_i0 = 0.0F;
    float d_i1 = 0.0F;
    {
        const HeadLayout hl = make_head_layout(cfg.heads);
        const Sz qs = 4U * hl.w;
        const bool ak = load_mat_smem_async(smem.u_k_ds.mat, v.k_norm, v.k_norm_bf16, hl.no, hl.w);
        const bool av = load_mat_smem_async(smem.u_v_p_q.mat, v.qgkv, v.qgkv_bf16, hl.vo, qs);
        if (ak || av) {
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

        const int rg = lane >> 3;
        const int rc = lane & 7;
        const Sz rc_col = sz(rc * 8);
        auto* sdo_v = reinterpret_cast<uint4*>(smem.sdo);
        const bool pure_bf16 = (v.d_out_gated_bf16 != nullptr) && (v.attn_raw_bf16 != nullptr) &&
            (v.qgkv_bf16 != nullptr) && (v.dqgkv == nullptr) && (v.dqgkv_gv_bf16_out != nullptr);
#pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int r = warp * 16 + it * 4 + rg;
            float acc = 0.0F;
            if (r < kS) {
                const Sz rs = sz(r);
                const Sz n_off = hl.no + rs * hl.w + rc_col;
                const Sz g_off = hl.go + rs * qs + rc_col;
                uint4 dr_u{}, dg_u{};
                if (pure_bf16) {
                    const uint4 du = *reinterpret_cast<const uint4*>(v.d_out_gated_bf16 + n_off);
                    const uint4 ru = *reinterpret_cast<const uint4*>(v.attn_raw_bf16 + n_off);
                    const uint4 gu = *reinterpret_cast<const uint4*>(v.qgkv_bf16 + g_off);
                    dg_bf2<false>(du.x, ru.x, gu.x, dr_u.x, dg_u.x, acc);
                    dg_bf2<false>(du.y, ru.y, gu.y, dr_u.y, dg_u.y, acc);
                    dg_bf2<false>(du.z, ru.z, gu.z, dr_u.z, dg_u.z, acc);
                    dg_bf2<false>(du.w, ru.w, gu.w, dr_u.w, dg_u.w, acc);
                    *reinterpret_cast<uint4*>(v.dqgkv_gv_bf16_out + g_off) = dg_u;
                } else {
                    dg_mixed(v, n_off, g_off, dr_u, dg_u, acc);
                    st_if(v.dqgkv_gv_bf16_out != nullptr, v.dqgkv_gv_bf16_out, g_off, dg_u);
                }
                sdo_v[r * kOTiles + swiz_d(r, rc)] = dr_u;
            } else if (r < kSmemRows) {
                sdo_v[r * kOTiles + swiz_d(r, rc)] = uint4{};
            }
            acc = shfl_sum<4>(acc);
            const float d_shuf = __shfl_sync(kFullMask, acc, (lane & 12) << 1);
            if (it == (lane >> 4)) {
                d_i0 = d_shuf;
            } else if (it == 2 + (lane >> 4)) {
                d_i1 = d_shuf;
            }
        }
    }

    FragA fa;
    float lse0 = 0.0F;
    float lse1 = 0.0F;
    {
        const HeadLayout hl = make_head_layout(cfg.heads);
        load_a_global(fa, v.q_norm, v.q_norm_bf16, hl.no, hl.w, make_int3(r0, r1, g_col));
        lse0 = (r0 < kS) ? (v.lse[hl.lo + sz(r0)] * kLog2E) : 0.0F;
        lse1 = (r1 < kS) ? (v.lse[hl.lo + sz(r1)] * kLog2E) : 0.0F;
    }
    if (v.k_norm_bf16 != nullptr || v.qgkv_bf16 != nullptr) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const float sc_l2 = scale * kLog2E;
    FragP pa;
    auto p_tile = [&](int t, U32& p0, U32& p1) {
        float s[4];
        gemm_nt(s, fa, smem.u_k_ds.mat, t);
        const int c0 = t * 8 + g_col * 2;
        const float q0 = (r0 < kS && c0 < kS) ? fast_exp2f(s[0] * sc_l2 - lse0) : 0.0F;
        const float q1 = (r0 < kS && c0 + 1 < kS) ? fast_exp2f(s[1] * sc_l2 - lse0) : 0.0F;
        const float q2 = (r1 < kS && c0 < kS) ? fast_exp2f(s[2] * sc_l2 - lse1) : 0.0F;
        const float q3 = (r1 < kS && c0 + 1 < kS) ? fast_exp2f(s[3] * sc_l2 - lse1) : 0.0F;
        p0 = pack_bf16x2(q0, q1);
        p1 = pack_bf16x2(q2, q3);
    };
    p_tile(0, pa[0].x, pa[0].y);
    p_tile(1, pa[0].z, pa[0].w);
    p_tile(2, pa[1].x, pa[1].y);
    p_tile(3, pa[1].z, pa[1].w);
    p_tile(4, pa[2].x, pa[2].y);
    pa[2].z = pa[2].w = 0U;

    load_a_frags(fa, smem.sdo);
    FragP dsa;
    auto ds_tile = [&](int t, U32 p0, U32 p1, U32& ds0, U32& ds1) {
        float dp[4];
        gemm_nt(dp, fa, smem.u_v_p_q.mat, t);
        const float2 f0 = u2f2(p0);
        const float2 f1 = u2f2(p1);
        ds0 = pack_bf16x2(f0.x * (dp[0] - d_i0) * scale, f0.y * (dp[1] - d_i0) * scale);
        ds1 = pack_bf16x2(f1.x * (dp[2] - d_i1) * scale, f1.y * (dp[3] - d_i1) * scale);
    };
    ds_tile(0, pa[0].x, pa[0].y, dsa[0].x, dsa[0].y);
    ds_tile(1, pa[0].z, pa[0].w, dsa[0].z, dsa[0].w);
    ds_tile(2, pa[1].x, pa[1].y, dsa[1].x, dsa[1].y);
    ds_tile(3, pa[1].z, pa[1].w, dsa[1].z, dsa[1].w);
    ds_tile(4, pa[2].x, pa[2].y, dsa[2].x, dsa[2].y);
    dsa[2].z = dsa[2].w = 0U;

    const HeadLayout hl = make_head_layout(cfg.heads);
    if (has_view(v.dq_norm, v.dq_norm_bf16)) {
        mma_store(smem.u_k_ds.mat, dsa, v.dq_norm, v.dq_norm_bf16, hl.no, hl.w);
    }
    __syncthreads();
    const bool want_dv = has_view(v.dqgkv, v.dqgkv_gv_bf16_out);
    const bool want_dk = has_view(v.dk_norm, v.dk_norm_bf16);
    if (want_dv) {
        store_p(smem.u_v_p_q.pmat, pa);
    }
    if (want_dk) {
        store_p(smem.u_k_ds.pmat, dsa);
    }
    __syncthreads();

    FragP a_tr;
    if (want_dv) {
        load_tr_p(a_tr, smem.u_v_p_q.pmat);
        mma_store(smem.sdo, a_tr, v.dqgkv, v.dqgkv_gv_bf16_out, hl.vo, 4U * hl.w);
    }
    if (want_dk) {
        __syncthreads();
        const bool aq = load_mat_smem_async(smem.u_v_p_q.mat, v.q_norm, v.q_norm_bf16, hl.no, hl.w);
        if (aq) {
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        load_tr_p(a_tr, smem.u_k_ds.pmat);
        if (aq) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        mma_store(smem.u_v_p_q.mat, a_tr, v.dk_norm, v.dk_norm_bf16, hl.no, hl.w);
    }
}

void ensure_h100_bwd_smem_carveout(cudaStream_t s) noexcept {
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
        (void)cudaFuncSetAttribute(v71_attn_g1_bwd_bf16_tc_h100_kernel, kAttr, 100);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

bool try_launch_v71_attn_g1_bwd_tc_h100(
    const AttnG1Config& cfg,
    const AttnG1TcG4BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 ||
        !has_view(v.q_norm, v.q_norm_bf16) || !has_view(v.k_norm, v.k_norm_bf16) ||
        !has_view(v.qgkv, v.qgkv_bf16) || !has_view(v.attn_raw, v.attn_raw_bf16) ||
        v.lse == nullptr || !has_view(v.d_out_gated, v.d_out_gated_bf16) ||
        !has_view(v.dqgkv, v.dqgkv_gv_bf16_out)) {
        return false;
    }
    ensure_h100_bwd_smem_carveout(stream);
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v71_attn_g1_bwd_bf16_tc_h100_kernel<<<blocks, kThreads, 0U, stream>>>(cfg, v, kScale);
    return true;
}

}  // namespace hydra3::v71::kernels
