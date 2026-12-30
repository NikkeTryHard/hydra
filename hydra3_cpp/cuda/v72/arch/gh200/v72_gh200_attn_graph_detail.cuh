#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "shared/pdl.cuh"
#include "v72/arch/gh200/detail/gh200_attn_helpers.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72/arch/gh200/detail/v72_gh200_attn_pass6.cuh"

namespace hydra3::v72::gh200::attn_graph_detail {

namespace ptx = hydra3::v72::gh200::detail;
using namespace attn_detail;
using namespace pass6;

namespace {

__device__ __constant__ ptx::Gh200EdgeLut39 kGh200EdgeLut = ptx::make_gh200_edge_lut_39();
__device__ __constant__ ptx::Gh200EdgeLut39 kGh200EdgeLut24 =
    ptx::make_gh200_edge_lut_39_directed24();

}  // namespace

constexpr int kEdgesDirected = 24;

template <int kNumEdges>
__device__ __forceinline__ std::uint8_t gh200_edge_lut_at(int idx) noexcept {
    if constexpr (kNumEdges == kEdgesDirected) {
        return kGh200EdgeLut24.e[idx];
    }
    return kGh200EdgeLut.e[idx];
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kFwdMinBlocksGh200 = 6;  // 31 KiB SMEM -> 6 CTAs/SM = 792 CTAs (6 * 132), 80 regs
constexpr int kBwdMinBlocksGh200 = 4;  // 52 KiB SMEM -> 4 CTAs/SM = 528 CTAs (4 * 132), 128 regs
#else
constexpr int kFwdMinBlocksGh200 = 2;  // 31 KiB SMEM -> 2 CTAs/SM on 99 KiB non-Hopper
constexpr int kBwdMinBlocksGh200 = 1;  // 52 KiB SMEM -> 1 CTA/SM on 99 KiB non-Hopper
#endif

// Exact SM-aligned persistent grid (occ * sm_count CTAs when batch permits -> 0 SM wave tail!).
[[nodiscard]] inline dim3 make_sm_aligned_persistent_grid(
    int batch,
    int heads,
    int occ,
    int sm_count
) noexcept {
    const int eff_sm = (sm_count > 0) ? sm_count : 132;
    const int eff_h = (heads > 0) ? heads : 1;
    const int target_bph = (eff_sm * occ) / eff_h;
    const int clamped_bph = (target_bph > 0) ? target_bph : 1;
    const int bph = (batch < clamped_bph) ? batch : clamped_bph;
    return dim3(static_cast<unsigned int>(bph), static_cast<unsigned int>(eff_h));
}

// 2-stage inter-batch K (40x64 = 5 KiB, aliased to G_cur after WGMMA 1) & V (48x64 = 6 KiB)
// async staging + single-stage async Q (40x64 = 5 KiB, overwritten by Q_next during WGMMA 1)
// + gamma/LUT (s_bgraph_l2 aliases sq in prologue) = 31,744 B (31 KiB -> 7 CTAs/SM = 924 CTAs
// on Hopper 228 KiB carveout, 0 synchronous HBM stalls, 0 top-of-loop barrier, STACK: 0).
struct alignas(1024) AttnFwdFusedQkGraphSmem {
    Bf16 sk[2][kSmemRows * kD];
    Bf16 sv[2][kWgmmaRows * kD];
    Bf16 sq[kSmemRows * kD];
    float s_qg[kD];
    float s_kg[kD];
    U32 s_bg_h2[kS][kBgPairs];  // 3,120 B, stride 20 -> gcd(5,8)=1 (0 bank conflicts!)
};

static_assert(offsetof(AttnFwdFusedQkGraphSmem, sk) % 1024U == 0U);
static_assert((kSmemRows * kD * sizeof(Bf16)) % 1024U == 0U);
static_assert(offsetof(AttnFwdFusedQkGraphSmem, sv) % 1024U == 0U);
static_assert((kWgmmaRows * kD * sizeof(Bf16)) % 1024U == 0U);
static_assert(offsetof(AttnFwdFusedQkGraphSmem, sq) % 1024U == 0U);
static_assert(sizeof(AttnFwdFusedQkGraphSmem) <= 31744U);

// Full-async ping-pong dynamic SMEM layout (53,248 B = 52 KiB -> 4 CTAs/SM = 528 CTAs on
// Hopper 228 KiB carveout, 128-reg budget unlocking back-to-back WGMMA 4 (dV) + WGMMA 5 (dQ)
// overlap via wgmma.wait_group 1, ZERO synchronous HBM reads of Q/K/V/G/dO, STACK: 0):
//   s_v_p      (6 KiB): V -> P -> next_V (aliases s_bgraph_l2 in prologue & CTA epilogue)
//   s_kn_ds    (6 KiB): K_norm -> dS
//   s_do_qn    (8 KiB): O/attn_raw -> dO_raw -> Q_norm (64x64, rows 48..63 permanently 0)
//   s_q_raw[2] (10 KiB): [stg]=Q_cur, [stg^1]=G_cur (Phase 1b..1c) -> Q_next (Phase 2..5)
//   s_k_raw[2] (10 KiB): [stg]=K_cur, [stg^1]=dO_cur (Phase 1b..1c) -> K_next (Phase 2..5)
//   s_q_rstd[2], s_k_rstd[2] (640 B): ping-pong rstd avoiding trailing sync before Phase 0!
struct alignas(1024) AttnBwdFusedQkGraphSmem {
    Bf16Alias s_v_p;
    Bf16Alias s_kn_ds;
    Bf16 s_do_qn[64 * kD];  // 8,192 B (64x64 B128-swizzled, rows 48..63 permanently 0)
    Bf16 s_q_raw[2][kSmemRows * kD];  // 10,240 B
    Bf16 s_k_raw[2][kSmemRows * kD];  // 10,240 B
    float s_qg[kD];
    float s_kg[kD];
    float s_q_rstd[2][kSmemRows];
    float s_k_rstd[2][kSmemRows];
    U32 s_bg_h2[kS][kBgPairs];  // 3,120 B, stride 20 -> 0 bank conflicts
    float2 s_ds_sum2[kS][kBgPairs];  // 6,240 B, stride 20 -> 0 bank conflicts
    alignas(16) float2 s_dgamma[2][3][32];  // 1,536 B, 0 bank conflicts
};

static_assert(offsetof(AttnBwdFusedQkGraphSmem, s_v_p) % 1024U == 0U);
static_assert(offsetof(AttnBwdFusedQkGraphSmem, s_kn_ds) % 1024U == 0U);
static_assert(sizeof(Bf16Alias) % 1024U == 0U);
static_assert(offsetof(AttnBwdFusedQkGraphSmem, s_do_qn) % 1024U == 0U);
static_assert(offsetof(AttnBwdFusedQkGraphSmem, s_q_raw) % 1024U == 0U);
static_assert(offsetof(AttnBwdFusedQkGraphSmem, s_k_raw) % 1024U == 0U);
static_assert(sizeof(AttnBwdFusedQkGraphSmem) <= 53248U);

// Fused Q+K+V cp.async using 32-bit SMEM addresses (cuts CVTA & temp pointer regs).
template <int kQkRows, int kVRows>
__device__ __forceinline__ void cp_async_qkv_triple(
    Bf16* dst_q,
    Bf16* dst_k,
    Bf16* dst_v,
    const Bf16* qgkv,
    Sz qo,
    Sz w,
    Sz st
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = tid >> 3;
    const int c = tid & 7;
    const U32 boff = static_cast<U32>((r0 * kOTiles + swiz_d(r0, c)) * 16);
    const U32 dq = static_cast<U32>(__cvta_generic_to_shared(dst_q)) + boff;
    const U32 dk = static_cast<U32>(__cvta_generic_to_shared(dst_k)) + boff;
    const U32 dv = static_cast<U32>(__cvta_generic_to_shared(dst_v)) + boff;
    const Bf16* sq0 = qgkv + qo + sz(r0) * st + sz(c * 8);
    const Bf16* sk0 = sq0 + 2U * w;
    const Bf16* sv0 = sq0 + 3U * w;
    const Sz step = sz(16) * st;
    const bool ok2 = (r0 < 7);
    cp_async_cg_16_addr_full(dq, sq0);
    cp_async_cg_16_addr_full(dq + 2048U, sq0 + step);
    if constexpr (kQkRows == 48) {
        cp_async_cg_16_addr(dq + 4096U, ok2 ? (sq0 + 2U * step) : sq0, ok2);
    } else if (r0 < 8) {
        cp_async_cg_16_addr(dq + 4096U, ok2 ? (sq0 + 2U * step) : sq0, ok2);
    }
    cp_async_cg_16_addr_full(dk, sk0);
    cp_async_cg_16_addr_full(dk + 2048U, sk0 + step);
    if constexpr (kQkRows == 48) {
        cp_async_cg_16_addr(dk + 4096U, ok2 ? (sk0 + 2U * step) : sk0, ok2);
    } else if (r0 < 8) {
        cp_async_cg_16_addr(dk + 4096U, ok2 ? (sk0 + 2U * step) : sk0, ok2);
    }
    cp_async_cg_16_addr_full(dv, sv0);
    cp_async_cg_16_addr_full(dv + 2048U, sv0 + step);
    if constexpr (kVRows == 48) {
        cp_async_cg_16_addr(dv + 4096U, ok2 ? (sv0 + 2U * step) : sv0, ok2);
    } else if (r0 < 8) {
        cp_async_cg_16_addr(dv + 4096U, ok2 ? (sv0 + 2U * step) : sv0, ok2);
    }
}

// Fused Q+K cp.async for BWD next-batch prefetch (overlapped behind WGMMA 3..6).
template <int kRows>
__device__ __forceinline__ void cp_async_qk_pair(
    Bf16* dst_q,
    Bf16* dst_k,
    const Bf16* qgkv,
    Sz qo,
    Sz w,
    Sz st
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = tid >> 3;
    const int c = tid & 7;
    const U32 boff = static_cast<U32>((r0 * kOTiles + swiz_d(r0, c)) * 16);
    const U32 dq = static_cast<U32>(__cvta_generic_to_shared(dst_q)) + boff;
    const U32 dk = static_cast<U32>(__cvta_generic_to_shared(dst_k)) + boff;
    const Bf16* sq0 = qgkv + qo + sz(r0) * st + sz(c * 8);
    const Bf16* sk0 = sq0 + 2U * w;
    const Sz step = sz(16) * st;
    const bool ok2 = (r0 < 7);
    cp_async_cg_16_addr_full(dq, sq0);
    cp_async_cg_16_addr_full(dq + 2048U, sq0 + step);
    if constexpr (kRows == 48) {
        cp_async_cg_16_addr(dq + 4096U, ok2 ? (sq0 + 2U * step) : sq0, ok2);
    } else if (r0 < 8) {
        cp_async_cg_16_addr(dq + 4096U, ok2 ? (sq0 + 2U * step) : sq0, ok2);
    }
    cp_async_cg_16_addr_full(dk, sk0);
    cp_async_cg_16_addr_full(dk + 2048U, sk0 + step);
    if constexpr (kRows == 48) {
        cp_async_cg_16_addr(dk + 4096U, ok2 ? (sk0 + 2U * step) : sk0, ok2);
    } else if (r0 < 8) {
        cp_async_cg_16_addr(dk + 4096U, ok2 ? (sk0 + 2U * step) : sk0, ok2);
    }
}

// Fused G + dO_gated cp.async for BWD Phase 1b (overlapped behind WGMMA 1 + Softmax + WGMMA 2).
template <int kRows>
__device__ __forceinline__ void cp_async_g_do_pair(
    Bf16* dst_g,
    Bf16* dst_do,
    const Bf16* qgkv,
    Sz go,
    Sz qs,
    const Bf16* d_out_gated,
    Sz no,
    Sz w
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = tid >> 3;
    const int c = tid & 7;
    const U32 boff = static_cast<U32>((r0 * kOTiles + swiz_d(r0, c)) * 16);
    const U32 dg = static_cast<U32>(__cvta_generic_to_shared(dst_g)) + boff;
    const U32 dd = static_cast<U32>(__cvta_generic_to_shared(dst_do)) + boff;
    const Bf16* sg0 = qgkv + go + sz(r0) * qs + sz(c * 8);
    const Bf16* sd0 = d_out_gated + no + sz(r0) * w + sz(c * 8);
    const Sz step_g = sz(16) * qs;
    const Sz step_d = sz(16) * w;
    const bool ok2 = (r0 < 7);
    cp_async_cg_16_addr_full(dg, sg0);
    cp_async_cg_16_addr_full(dg + 2048U, sg0 + step_g);
    if constexpr (kRows == 48) {
        cp_async_cg_16_addr(dg + 4096U, ok2 ? (sg0 + 2U * step_g) : sg0, ok2);
    } else if (r0 < 8) {
        cp_async_cg_16_addr(dg + 4096U, ok2 ? (sg0 + 2U * step_g) : sg0, ok2);
    }
    cp_async_cg_16_addr_full(dd, sd0);
    cp_async_cg_16_addr_full(dd + 2048U, sd0 + step_d);
    if constexpr (kRows == 48) {
        cp_async_cg_16_addr(dd + 4096U, ok2 ? (sd0 + 2U * step_d) : sd0, ok2);
    } else if (r0 < 8) {
        cp_async_cg_16_addr(dd + 4096U, ok2 ? (sd0 + 2U * step_d) : sd0, ok2);
    }
}

template <int kNumEdges>
__device__ __forceinline__ void precompute_bgraph_h2_smem(
    U32 (&s_bg_h2)[kS][kBgPairs],
    const float* s_bgraph_l2
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < kS * kBgPairs; idx += kThreads) {
        const int r = idx / kBgPairs;
        const int p = idx - r * kBgPairs;
        const int c0 = p * 2;
        const float b0 = s_bgraph_l2[gh200_edge_lut_at<kNumEdges>(r * kS + c0)];
        const float b1 =
            (c0 + 1 < kS) ? s_bgraph_l2[gh200_edge_lut_at<kNumEdges>(r * kS + c0 + 1)] : 0.0F;
        s_bg_h2[r][p] = f2_to_h2(b0, b1);
    }
}

__device__ __forceinline__ void quad_to_frag_a_opt(
    FragA& a,
    int k0,
    int gc,
    uint4 q0,
    uint4 q1
) noexcept {
    transpose_4x4_u32_quad(gc, q0.x, q0.y, q0.z, q0.w);
    if (warp_lt2()) {
        transpose_4x4_u32_quad(gc, q1.x, q1.y, q1.z, q1.w);
        a[k0] = {q0.x, q1.x, q0.y, q1.y};
        a[k0 + 1] = {q0.z, q1.z, q0.w, q1.w};
    } else {
        a[k0] = {q0.x, 0U, q0.y, 0U};
        a[k0 + 1] = {q0.z, 0U, q0.w, 0U};
    }
}

// Normalizes cp.async-staged B128-swizzled Q_raw (SMEM) directly into WGMMA FragA qa (0 HBM stall!).
__device__ __forceinline__ void load_q_norm_smem_fwd(
    FragA& qa,
    const Bf16* s_q_raw,
    float* rstd_q_out,
    const float* s_qg,
    const BatchLayout& hl,
    int h,
    const AttnG1FusedQkGraphConfig& cfg
) noexcept {
    if (!warp_lt3()) {
        qa[0] = uint4{};
        qa[1] = uint4{};
        qa[2] = uint4{};
        qa[3] = uint4{};
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = warp * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    const bool has_r0 = (r0 < kS);
    const auto* qrv = reinterpret_cast<const uint4*>(s_q_raw);
    const uint4 q00 = has_r0 ? qrv[r0 * kOTiles + swiz_d(r0, gc)] : uint4{};
    const uint4 q01 = has_r0 ? qrv[r0 * kOTiles + swiz_d(r0, 4 + gc)] : uint4{};
    uint4 q10{};
    uint4 q11{};
    if (warp_lt2()) {
        q10 = qrv[r1 * kOTiles + swiz_d(r1, gc)];
        q11 = qrv[r1 * kOTiles + swiz_d(r1, 4 + gc)];
    }

    const float sq0 = shfl_sum<2>(bf8_sq_fast(q00) + bf8_sq_fast(q01));
    const float rs0 = has_r0 ? fast_rsqrtf(sq0 * kInvD + cfg.rms_eps) : 0.0F;
    float rs1 = 0.0F;
    if (warp_lt2()) {
        const float sq1 = shfl_sum<2>(bf8_sq_fast(q10) + bf8_sq_fast(q11));
        rs1 = fast_rsqrtf(sq1 * kInvD + cfg.rms_eps);
    }
    if (rstd_q_out != nullptr && gc == 0) {
        st_if(has_r0, rstd_q_out, (hl.bt + sz(r0)) * sz(cfg.heads) + sz(h), rs0);
        if (warp < 2) {
            rstd_q_out[(hl.bt + sz(r1)) * sz(cfg.heads) + sz(h)] = rs1;
        }
    }
    const auto* g4 = reinterpret_cast<const float4*>(s_qg);
    {
        const float4 g0 = g4[gc * 2];
        const float4 g1 = g4[gc * 2 + 1];
        const uint4 s0 = has_r0 ? scale_bf8_fast(q00, rs0, g0, g1) : uint4{};
        const uint4 s1 = (warp < 2) ? scale_bf8_fast(q10, rs1, g0, g1) : uint4{};
        quad_to_frag_a_opt(qa, 0, gc, s0, s1);
    }
    {
        const float4 g0 = g4[(4 + gc) * 2];
        const float4 g1 = g4[(4 + gc) * 2 + 1];
        const uint4 s0 = has_r0 ? scale_bf8_fast(q01, rs0, g0, g1) : uint4{};
        const uint4 s1 = (warp < 2) ? scale_bf8_fast(q11, rs1, g0, g1) : uint4{};
        quad_to_frag_a_opt(qa, 2, gc, s0, s1);
    }
}

// Normalizes cp.async-staged B128-swizzled Q_raw (SMEM) directly into WGMMA FragA qa for BWD.
__device__ __forceinline__ void load_q_norm_smem_bwd(
    FragA& qa,
    const Bf16* s_q_raw,
    float* s_q_rstd,
    bool has_rstd_q,
    const float* s_qg,
    float rms_eps
) noexcept {
    if (!warp_lt3()) {
        qa[0] = uint4{};
        qa[1] = uint4{};
        qa[2] = uint4{};
        qa[3] = uint4{};
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = warp * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    const bool has_r0 = (r0 < kS);
    const auto* qrv = reinterpret_cast<const uint4*>(s_q_raw);
    const uint4 q00 = has_r0 ? qrv[r0 * kOTiles + swiz_d(r0, gc)] : uint4{};
    const uint4 q01 = has_r0 ? qrv[r0 * kOTiles + swiz_d(r0, 4 + gc)] : uint4{};
    uint4 q10{};
    uint4 q11{};
    if (warp_lt2()) {
        q10 = qrv[r1 * kOTiles + swiz_d(r1, gc)];
        q11 = qrv[r1 * kOTiles + swiz_d(r1, 4 + gc)];
    }

    float rs0 = 0.0F;
    float rs1 = 0.0F;
    if (warp_uniform(has_rstd_q)) {
        rs0 = has_r0 ? s_q_rstd[r0] : 0.0F;
        if (warp < 2) {
            rs1 = s_q_rstd[r1];
        }
    } else {
        const float sq0 = shfl_sum<2>(bf8_sq_fast(q00) + bf8_sq_fast(q01));
        rs0 = has_r0 ? fast_rsqrtf(sq0 * kInvD + rms_eps) : 0.0F;
        if (warp_lt2()) {
            const float sq1 = shfl_sum<2>(bf8_sq_fast(q10) + bf8_sq_fast(q11));
            rs1 = fast_rsqrtf(sq1 * kInvD + rms_eps);
        }
        if (gc == 0) {
            if (has_r0) {
                s_q_rstd[r0] = rs0;
            }
            if (warp < 2) {
                s_q_rstd[r1] = rs1;
            }
        }
    }

    const auto* g4 = reinterpret_cast<const float4*>(s_qg);
    {
        const float4 g0 = g4[gc * 2];
        const float4 g1 = g4[gc * 2 + 1];
        const uint4 s0 = has_r0 ? scale_bf8_fast(q00, rs0, g0, g1) : uint4{};
        const uint4 s1 = (warp < 2) ? scale_bf8_fast(q10, rs1, g0, g1) : uint4{};
        quad_to_frag_a_opt(qa, 0, gc, s0, s1);
    }
    {
        const float4 g0 = g4[(4 + gc) * 2];
        const float4 g1 = g4[(4 + gc) * 2 + 1];
        const uint4 s0 = has_r0 ? scale_bf8_fast(q01, rs0, g0, g1) : uint4{};
        const uint4 s1 = (warp < 2) ? scale_bf8_fast(q11, rs1, g0, g1) : uint4{};
        quad_to_frag_a_opt(qa, 2, gc, s0, s1);
    }
}

// 100% SMEM-backed gate backward (0 HBM reads, 0 bank conflicts across s_do_in/s_do/s_g!).
template <int kRows>
__device__ __forceinline__ void bwd_gate_rows_smem(
    Bf16* s_do,
    const Bf16* s_do_in,
    const Bf16* s_g,
    Bf16* dg_base,
    Sz qs,
    float& di0,
    float& di1
) noexcept {
    if (!warp_lt3()) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int rg = ln >> 3;
    const int rc = ln & 7;
    const U32 rc_col = static_cast<U32>(rc * 8);
    const U32 qs32 = static_cast<U32>(qs);
    auto* sdo_v = reinterpret_cast<uint4*>(s_do);
    const auto* sdi_v = reinterpret_cast<const uint4*>(s_do_in);
    const auto* sg_v = reinterpret_cast<const uint4*>(s_g);
    const int src_ln = (ln & 12) << 1;

    auto do_iter = [&](int it, bool known_valid) -> float {
        const int r = warp * 16 + it * 4 + rg;
        const int sidx = r * kOTiles + swiz_d(r, rc);
        float acc = 0.0F;
        if (known_valid || r < kS) {
            const U32 go = static_cast<U32>(r) * qs32 + rc_col;
            const uint4 du = sdi_v[sidx];
            const uint4 ru = sdo_v[sidx];
            const uint4 gu = sg_v[sidx];
            uint4 dr_u{};
            uint4 dg_u{};
            dg_bf2_fast(du.x, ru.x, gu.x, dr_u.x, dg_u.x, acc);
            dg_bf2_fast(du.y, ru.y, gu.y, dr_u.y, dg_u.y, acc);
            dg_bf2_fast(du.z, ru.z, gu.z, dr_u.z, dg_u.z, acc);
            dg_bf2_fast(du.w, ru.w, gu.w, dr_u.w, dg_u.w, acc);
            ptx::st_global_v4_u32(dg_base + go, dg_u);
            sdo_v[sidx] = dr_u;
        } else if (r < kRows) {
            sdo_v[sidx] = uint4{};
        }
        acc = shfl_sum<4>(acc);
        return __shfl_sync(kFullMask, acc, src_ln);
    };

    const float d0a = do_iter(0, true);
    const float d0b = do_iter(1, false);
    di0 = ((ln & 16) == 0) ? d0a : d0b;
    if (warp_lt2()) {
        const float d1a = do_iter(2, true);
        const float d1b = do_iter(3, true);
        di1 = ((ln & 16) == 0) ? d1a : d1b;
    } else {
        const int r2 = 40 + rg;
        const int r3 = 44 + rg;
        sdo_v[r2 * kOTiles + swiz_d(r2, rc)] = uint4{};
        sdo_v[r3 * kOTiles + swiz_d(r3, rc)] = uint4{};
    }
}

}  // namespace hydra3::v72::gh200::attn_graph_detail

namespace hydra3::v72::gh200 {

using namespace attn_detail;
using namespace pass6;
using namespace attn_graph_detail;
namespace ptx = hydra3::v72::gh200::detail;

}  // namespace hydra3::v72::gh200
