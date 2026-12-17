#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "detail/pdl.cuh"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_attn_helpers.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72/arch/gh200/detail/v72_gh200_attn_pass6.cuh"

namespace hydra3::v72::gh200 {
namespace {

using namespace attn_detail;
using namespace pass6;
namespace ptx = hydra3::v72::gh200::detail;

// Static compile-time 39x39 Mahjong edge-type LUT in Hopper constant cache (1,521 B).
__device__ __constant__ ptx::Gh200EdgeLut39 kGh200EdgeLut = ptx::make_gh200_edge_lut_39();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kFwdMinBlocksGh200 = 6;  // 36 KiB SMEM -> 6 CTAs/SM = 792 CTAs (6 * 132 exact)
constexpr int kBwdMinBlocksGh200 =
    4;  // 52 KiB SMEM -> 4 CTAs/SM = 528 CTAs (4 * 132 exact), 128 regs
#else
constexpr int kFwdMinBlocksGh200 = 2;  // 36 KiB SMEM -> 2 CTAs/SM on 99 KiB non-Hopper
constexpr int kBwdMinBlocksGh200 = 1;  // 52 KiB SMEM -> 1 CTA/SM on 99 KiB non-Hopper
#endif

// Exact SM-aligned persistent grid (occ * sm_count CTAs when batch permits -> 0 SM wave tail!).
[[nodiscard]] dim3 make_sm_aligned_persistent_grid(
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

// 2-stage inter-batch K (40x64 = 5 KiB) & V (48x64 = 6 KiB) async staging + single-stage
// async Q (40x64 = 5 KiB, overwritten by Q_next during WGMMA 1) & G (40x64 = 5 KiB, loaded
// during WGMMA 1 and read conflict-free via lds_u32 after WGMMA 2) + gamma/LUT = 36,864 B
// (36 KiB -> 6 CTAs/SM = 792 CTAs on Hopper 228 KiB carveout, 0 synchronous HBM stalls, STACK: 0).
struct alignas(1024) AttnFwdFusedQkGraphSmem {
    Bf16 sk[2][kSmemRows * kD];
    Bf16 sv[2][kWgmmaRows * kD];
    Bf16 sq[kSmemRows * kD];
    Bf16 sg[kSmemRows * kD];
    float s_qg[kD];
    float s_kg[kD];
    float s_bgraph_l2[kEdges];
    U32 s_bg_h2[kS][kBgPairs];  // 3,120 B, stride 20 -> gcd(5,8)=1 (0 bank conflicts!)
};

static_assert(offsetof(AttnFwdFusedQkGraphSmem, sk) % 1024U == 0U);
static_assert((kSmemRows * kD * sizeof(Bf16)) % 1024U == 0U);
static_assert(offsetof(AttnFwdFusedQkGraphSmem, sv) % 1024U == 0U);
static_assert((kWgmmaRows * kD * sizeof(Bf16)) % 1024U == 0U);
static_assert(offsetof(AttnFwdFusedQkGraphSmem, sq) % 1024U == 0U);
static_assert(offsetof(AttnFwdFusedQkGraphSmem, sg) % 1024U == 0U);
static_assert(sizeof(AttnFwdFusedQkGraphSmem) <= 36864U);

// Full-async ping-pong dynamic SMEM layout (53,248 B = 52 KiB -> 4 CTAs/SM = 528 CTAs on
// Hopper 228 KiB carveout, 128-reg budget unlocking back-to-back WGMMA 4 (dV) + WGMMA 5 (dQ)
// overlap via wgmma.wait_group 1, ZERO synchronous HBM reads of Q/K/V/G/dO, STACK: 0):
//   s_v_p      (6 KiB): V -> P -> next_V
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
    float s_bgraph_l2[kEdges];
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

// Fused Q+K+V cp.async sharing row/swizzle/stride math across all 3 tensors.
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
    const int sw = swiz_d(r0, c);
    const int soff = r0 * kOTiles + sw;
    auto* dq = reinterpret_cast<uint4*>(dst_q) + soff;
    auto* dk = reinterpret_cast<uint4*>(dst_k) + soff;
    auto* dv = reinterpret_cast<uint4*>(dst_v) + soff;
    const Bf16* sq0 = qgkv + qo + sz(r0) * st + sz(c * 8);
    const Bf16* sk0 = sq0 + 2U * w;
    const Bf16* sv0 = sq0 + 3U * w;
    const Sz step = sz(16) * st;
    const bool ok2 = (r0 < 7);
    ptx::cp_async_cg_16_l2_256b(dq + 0, sq0, true);
    ptx::cp_async_cg_16_l2_256b(dq + 128, sq0 + step, true);
    if constexpr (kQkRows == 48) {
        ptx::cp_async_cg_16_l2_256b(dq + 256, ok2 ? (sq0 + 2U * step) : sq0, ok2);
    } else if (r0 < 8) {
        ptx::cp_async_cg_16_l2_256b(dq + 256, ok2 ? (sq0 + 2U * step) : sq0, ok2);
    }
    ptx::cp_async_cg_16_l2_256b(dk + 0, sk0, true);
    ptx::cp_async_cg_16_l2_256b(dk + 128, sk0 + step, true);
    if constexpr (kQkRows == 48) {
        ptx::cp_async_cg_16_l2_256b(dk + 256, ok2 ? (sk0 + 2U * step) : sk0, ok2);
    } else if (r0 < 8) {
        ptx::cp_async_cg_16_l2_256b(dk + 256, ok2 ? (sk0 + 2U * step) : sk0, ok2);
    }
    ptx::cp_async_cg_16_l2_256b(dv + 0, sv0, true);
    ptx::cp_async_cg_16_l2_256b(dv + 128, sv0 + step, true);
    if constexpr (kVRows == 48) {
        ptx::cp_async_cg_16_l2_256b(dv + 256, ok2 ? (sv0 + 2U * step) : sv0, ok2);
    } else if (r0 < 8) {
        ptx::cp_async_cg_16_l2_256b(dv + 256, ok2 ? (sv0 + 2U * step) : sv0, ok2);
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
    const int sw = swiz_d(r0, c);
    const int soff = r0 * kOTiles + sw;
    auto* dq = reinterpret_cast<uint4*>(dst_q) + soff;
    auto* dk = reinterpret_cast<uint4*>(dst_k) + soff;
    const Bf16* sq0 = qgkv + qo + sz(r0) * st + sz(c * 8);
    const Bf16* sk0 = sq0 + 2U * w;
    const Sz step = sz(16) * st;
    const bool ok2 = (r0 < 7);
    ptx::cp_async_cg_16_l2_256b(dq + 0, sq0, true);
    ptx::cp_async_cg_16_l2_256b(dq + 128, sq0 + step, true);
    if constexpr (kRows == 48) {
        ptx::cp_async_cg_16_l2_256b(dq + 256, ok2 ? (sq0 + 2U * step) : sq0, ok2);
    } else if (r0 < 8) {
        ptx::cp_async_cg_16_l2_256b(dq + 256, ok2 ? (sq0 + 2U * step) : sq0, ok2);
    }
    ptx::cp_async_cg_16_l2_256b(dk + 0, sk0, true);
    ptx::cp_async_cg_16_l2_256b(dk + 128, sk0 + step, true);
    if constexpr (kRows == 48) {
        ptx::cp_async_cg_16_l2_256b(dk + 256, ok2 ? (sk0 + 2U * step) : sk0, ok2);
    } else if (r0 < 8) {
        ptx::cp_async_cg_16_l2_256b(dk + 256, ok2 ? (sk0 + 2U * step) : sk0, ok2);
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
    const int sw = swiz_d(r0, c);
    const int soff = r0 * kOTiles + sw;
    auto* dg = reinterpret_cast<uint4*>(dst_g) + soff;
    auto* dd = reinterpret_cast<uint4*>(dst_do) + soff;
    const Bf16* sg0 = qgkv + go + sz(r0) * qs + sz(c * 8);
    const Bf16* sd0 = d_out_gated + no + sz(r0) * w + sz(c * 8);
    const Sz step_g = sz(16) * qs;
    const Sz step_d = sz(16) * w;
    const bool ok2 = (r0 < 7);
    ptx::cp_async_cg_16_l2_256b(dg + 0, sg0, true);
    ptx::cp_async_cg_16_l2_256b(dg + 128, sg0 + step_g, true);
    if constexpr (kRows == 48) {
        ptx::cp_async_cg_16_l2_256b(dg + 256, ok2 ? (sg0 + 2U * step_g) : sg0, ok2);
    } else if (r0 < 8) {
        ptx::cp_async_cg_16_l2_256b(dg + 256, ok2 ? (sg0 + 2U * step_g) : sg0, ok2);
    }
    ptx::cp_async_cg_16_l2_256b(dd + 0, sd0, true);
    ptx::cp_async_cg_16_l2_256b(dd + 128, sd0 + step_d, true);
    if constexpr (kRows == 48) {
        ptx::cp_async_cg_16_l2_256b(dd + 256, ok2 ? (sd0 + 2U * step_d) : sd0, ok2);
    } else if (r0 < 8) {
        ptx::cp_async_cg_16_l2_256b(dd + 256, ok2 ? (sd0 + 2U * step_d) : sd0, ok2);
    }
}

__device__ __forceinline__ void precompute_bgraph_h2_smem(
    U32 (&s_bg_h2)[kS][kBgPairs],
    const float* s_bgraph_l2
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < kS * kBgPairs; idx += kThreads) {
        const int r = idx / kBgPairs;
        const int p = idx - r * kBgPairs;
        const int c0 = p * 2;
        const float b0 = s_bgraph_l2[kGh200EdgeLut.e[r * kS + c0]];
        const float b1 = (c0 + 1 < kS) ? s_bgraph_l2[kGh200EdgeLut.e[r * kS + c0 + 1]] : 0.0F;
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
    const float rs0 = has_r0 ? rsqrtf(sq0 * kInvD + cfg.rms_eps) : 0.0F;
    float rs1 = 0.0F;
    if (warp_lt2()) {
        const float sq1 = shfl_sum<2>(bf8_sq_fast(q10) + bf8_sq_fast(q11));
        rs1 = rsqrtf(sq1 * kInvD + cfg.rms_eps);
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
        rs0 = has_r0 ? rsqrtf(sq0 * kInvD + rms_eps) : 0.0F;
        if (warp_lt2()) {
            const float sq1 = shfl_sum<2>(bf8_sq_fast(q10) + bf8_sq_fast(q11));
            rs1 = rsqrtf(sq1 * kInvD + rms_eps);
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

template <bool kWriteRaw>
__global__ void
__launch_bounds__(kThreads, kFwdMinBlocksGh200) v72_attn_g1_fused_qk_graph_fwd_gh200_kernel(
    AttnG1FusedQkGraphConfig cfg,
    AttnG1FusedQkGraphFwdGh200Views v
) {
    __shared__ AttnFwdFusedQkGraphSmem smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b0 = static_cast<int>(blockIdx.x);
    const int b_stride = static_cast<int>(gridDim.x);

    load_gamma_bf16_smem(smem.s_qg, smem.s_kg, v.gamma_q_bf16, v.gamma_k_bf16, sz(h) * sz(kD));
    if (tid < kEdges) {
        smem.s_bgraph_l2[tid] = (v.b_graph_bf16 != nullptr)
            ? (__bfloat162float(__ldg(v.b_graph_bf16 + sz(h * kEdges + tid))) * kLog2E)
            : 0.0F;
    }
    __syncthreads();
    precompute_bgraph_h2_smem(smem.s_bg_h2, smem.s_bgraph_l2);
    __syncthreads();

    // Overlap weight/LUT prologue with preceding W_qgkv GEMM tail via Hopper PDL.
    pdl_wait();

    if (b0 < cfg.batch) {
        const BatchLayout hl0 = make_layout(b0, h, cfg.heads);
        cp_async_qkv_triple<kSmemRows, kWgmmaRows>(
            smem.sq,
            smem.sk[0],
            smem.sv[0],
            v.qgkv_bf16,
            hl0.qo,
            hl0.w,
            hl0.qs
        );
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const float sc_l2 = kScale * kLog2E;
    int stg = 0;
    for (int b = b0; b < cfg.batch; b += b_stride, stg ^= 1) {
        const int b_nxt = b + b_stride;
        const BatchLayout hl = make_layout(b, h, cfg.heads);

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        FragA qa;
        {
            load_q_norm_smem_fwd(qa, smem.sq, v.rstd_q_out, smem.s_qg, hl, h, cfg);
            Bf16* sk_cur = smem.sk[stg];
            const RstdOut kro{nullptr, v.rstd_k_out, hl.bt, h, cfg.heads};
            norm_smem_4warp_impl<kSmemRows, false>(sk_cur, sk_cur, kro, smem.s_kg, cfg.rms_eps);
            __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
            fence_proxy_async_cta();
#endif
        }

        FragP pa{};
        {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g_col = lane & 3;
            const int r0 = warp * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            const bool has_r0 = (r0 < kS);
            const int r0_safe = has_r0 ? r0 : 0;
            const Bf16* sk_cur = smem.sk[stg];
            float s[20];
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_nt_64x40_issue(s, qa, sk_cur);
            // Group A: current G -> smem.sg (ready via wait_group 1 after WGMMA 2).
            cp_async_mat_rows<kSmemRows>(smem.sg, v.qgkv_bf16, hl.go, hl.qs);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            // Group B: next Q/K/V -> smem.sq / sk[stg^1] / sv[stg^1] (flies across WGMMA 1+2).
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_qkv_triple<kSmemRows, kWgmmaRows>(
                    smem.sq,
                    smem.sk[stg ^ 1],
                    smem.sv[stg ^ 1],
                    v.qgkv_bf16,
                    hn.qo,
                    hn.w,
                    hn.qs
                );
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            wgmma_nt_64x40_wait(s, qa);
#else
            cp_async_mat_rows<kSmemRows>(smem.sg, v.qgkv_bf16, hl.go, hl.qs);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_qkv_triple<kSmemRows, kWgmmaRows>(
                    smem.sq,
                    smem.sk[stg ^ 1],
                    smem.sv[stg ^ 1],
                    v.qgkv_bf16,
                    hn.qo,
                    hn.w,
                    hn.qs
                );
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            if (warp_lt3()) {
#pragma unroll
                for (int t = 0; t < kNTiles; ++t) {
                    gemm_nt(&s[t * 4], qa, sk_cur, t);
                }
            }
#endif
            if (warp_lt3()) {
                float mx0 = -INFINITY;
#pragma unroll
                for (int t = 0; t < kNTiles; ++t) {
                    const float2 b01 = h2_to_f2(smem.s_bg_h2[r0_safe][t * 4 + g_col]);
                    const int tb = t * 4;
                    s[tb + 0] = fmaf(s[tb + 0], sc_l2, b01.x);
                    s[tb + 1] =
                        (t < kNTiles - 1 || g_col < 3) ? fmaf(s[tb + 1], sc_l2, b01.y) : -INFINITY;
                    mx0 = fmaxf(mx0, fmaxf(s[tb + 0], s[tb + 1]));
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
                float sum0 = 0.0F;
#pragma unroll
                for (int t = 0; t < kNTiles; ++t) {
                    const int tb = t * 4;
                    s[tb + 0] = fast_exp2f(s[tb + 0] - mx0);
                    s[tb + 1] = fast_exp2f(s[tb + 1] - mx0);
                    sum0 += s[tb + 0] + s[tb + 1];
                }
                sum0 = shfl_sum<2>(sum0);
                const float inv0 = has_r0 ? fast_rcpf(sum0) : 0.0F;
                if (v.lse_out != nullptr && g_col == 0) {
                    const Sz lo = sz(b * cfg.heads + h) * sz(kS);
                    st_if(has_r0, v.lse_out, lo + sz(r0), (mx0 + fast_log2f(sum0)) * kLn2);
                }

                float inv1 = 0.0F;
                if (warp_lt2()) {
                    float mx1 = -INFINITY;
#pragma unroll
                    for (int t = 0; t < kNTiles; ++t) {
                        const float2 b23 = h2_to_f2(smem.s_bg_h2[r1][t * 4 + g_col]);
                        const int tb = t * 4;
                        s[tb + 2] = fmaf(s[tb + 2], sc_l2, b23.x);
                        s[tb + 3] = (t < kNTiles - 1 || g_col < 3) ? fmaf(s[tb + 3], sc_l2, b23.y)
                                                                   : -INFINITY;
                        mx1 = fmaxf(mx1, fmaxf(s[tb + 2], s[tb + 3]));
                    }
                    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));
                    float sum1 = 0.0F;
#pragma unroll
                    for (int t = 0; t < kNTiles; ++t) {
                        const int tb = t * 4;
                        s[tb + 2] = fast_exp2f(s[tb + 2] - mx1);
                        s[tb + 3] = fast_exp2f(s[tb + 3] - mx1);
                        sum1 += s[tb + 2] + s[tb + 3];
                    }
                    sum1 = shfl_sum<2>(sum1);
                    inv1 = fast_rcpf(sum1);
                    if (v.lse_out != nullptr && g_col == 0) {
                        const Sz lo = sz(b * cfg.heads + h) * sz(kS);
                        v.lse_out[lo + sz(r1)] = (mx1 + fast_log2f(sum1)) * kLn2;
                    }
                }

#pragma unroll
                for (int kk = 0; kk < kPSteps; ++kk) {
                    const int t0 = kk * 2;
                    const int t1 = t0 + 1;
                    pa[kk].x = pack_bf16x2(s[t0 * 4 + 0] * inv0, s[t0 * 4 + 1] * inv0);
                    pa[kk].z = (t1 < kNTiles)
                        ? pack_bf16x2(s[t1 * 4 + 0] * inv0, s[t1 * 4 + 1] * inv0)
                        : 0U;
                    if (warp < 2) {
                        pa[kk].y = pack_bf16x2(s[t0 * 4 + 2] * inv1, s[t0 * 4 + 3] * inv1);
                        pa[kk].w = (t1 < kNTiles)
                            ? pack_bf16x2(s[t1 * 4 + 2] * inv1, s[t1 * 4 + 3] * inv1)
                            : 0U;
                    }
                }
            }
        }

        {
            float o[32];
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row_grp = lane >> 2;
            const int g_col = lane & 3;
            const int r0 = warp * 16 + row_grp;
            const int r1 = r0 + 8;
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_pv_64x64_issue(o, pa, smem.sv[stg]);
            wgmma_pv_64x64_wait(o, pa);
#else
            if (warp_lt3()) {
#pragma unroll
                for (int tj = 0; tj < kOTiles; ++tj) {
                    gemm_pv(&o[tj * 4], pa, smem.sv[stg], tj);
                }
            }
#endif
            // Wait only for Group A (G_cur in smem.sg); Group B (Q/K/V_next) keeps streaming!
            if (b_nxt < cfg.batch) {
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            if (warp_lt3()) {
                const bool has_r0 = (r0 < kS);
                Bf16* og_base = v.out_gated_bf16 + hl.no;
                Bf16* raw_base = kWriteRaw ? (v.attn_raw_bf16_out + hl.no) : nullptr;
                const U32 w32 = static_cast<U32>(hl.w);
                const U32 g_row_base = static_cast<U32>(__cvta_generic_to_shared(smem.sg)) +
                    static_cast<U32>((has_r0 ? r0 : 0) * 128 + g_col * 4);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const U32 co = static_cast<U32>((half * 4 + g_col) * 8);
                    U32 g0_u[4];
                    U32 raw0[4]{};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tj = half * 4 + j;
                        const int ob = tj * 4;
                        if constexpr (kWriteRaw) {
                            raw0[j] = pack_bf16x2(o[ob + 0], o[ob + 1]);
                        }
                        const U32 g_addr = g_row_base + static_cast<U32>((row_grp ^ tj) << 4);
                        const float2 gz =
                            has_r0 ? bf2_to_f2(lds_u32(g_addr)) : make_float2(0.0F, 0.0F);
                        g0_u[j] = pack_bf16x2(
                            o[ob + 0] * fast_sigmoid_f32(gz.x),
                            o[ob + 1] * fast_sigmoid_f32(gz.y)
                        );
                    }
                    const Sz nr0 = static_cast<Sz>(static_cast<U32>(r0) * w32 + co);
                    if constexpr (kWriteRaw) {
                        st_row_quad(raw_base, nr0, has_r0, g_col, raw0);
                    }
                    st_row_quad(og_base, nr0, has_r0, g_col, g0_u);

                    if (warp_lt2()) {
                        U32 g1_u[4];
                        U32 raw1[4]{};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int tj = half * 4 + j;
                            const int ob = tj * 4;
                            if constexpr (kWriteRaw) {
                                raw1[j] = pack_bf16x2(o[ob + 2], o[ob + 3]);
                            }
                            const U32 g_addr = g_row_base + static_cast<U32>((row_grp ^ tj) << 4);
                            const float2 gz = bf2_to_f2(lds_u32(g_addr + 1024U));
                            g1_u[j] = pack_bf16x2(
                                o[ob + 2] * fast_sigmoid_f32(gz.x),
                                o[ob + 3] * fast_sigmoid_f32(gz.y)
                            );
                        }
                        const Sz nr1 = static_cast<Sz>(static_cast<U32>(r1) * w32 + co);
                        if constexpr (kWriteRaw) {
                            st_row_quad(raw_base, nr1, true, g_col, raw1);
                        }
                        st_row_quad(og_base, nr1, true, g_col, g1_u);
                    }
                }
            }
        }
    }
    pdl_trigger();
}

template <bool kRecomputeAttnRaw>
__global__ void
__launch_bounds__(kThreads, kBwdMinBlocksGh200) v72_attn_g1_fused_qk_graph_bwd_gh200_kernel(
    AttnG1FusedQkGraphConfig cfg,
    AttnG1FusedQkGraphBwdGh200Views v
) {
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    auto& smem = *reinterpret_cast<AttnBwdFusedQkGraphSmem*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const bool want_dbg = (v.d_b_graph_f32_io != nullptr);

    load_gamma_bf16_smem(smem.s_qg, smem.s_kg, v.gamma_q_bf16, v.gamma_k_bf16, sz(h) * sz(kD));
    // Zero rows 48..63 of s_do_qn once (128 uint4 = 1 per thread) for SS WGMMA 3 safety.
    reinterpret_cast<uint4*>(smem.s_do_qn)[kWgmmaRows * kOTiles + tid] = uint4{};
    if (tid < kEdges) {
        smem.s_bgraph_l2[tid] = (v.b_graph_bf16 != nullptr)
            ? (__bfloat162float(__ldg(v.b_graph_bf16 + sz(h * kEdges + tid))) * kLog2E)
            : 0.0F;
    }
    if (v.dgamma_q_f32_io != nullptr || v.dgamma_k_f32_io != nullptr) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp < 3) {
            smem.s_dgamma[0][warp][lane] = make_float2(0.0F, 0.0F);
            smem.s_dgamma[1][warp][lane] = make_float2(0.0F, 0.0F);
        }
    }
    if (want_dbg) {
        for (int idx = tid; idx < kS * kBgPairs; idx += kThreads) {
            const int r = idx / kBgPairs;
            const int p = idx - r * kBgPairs;
            smem.s_ds_sum2[r][p] = make_float2(0.0F, 0.0F);
        }
    }
    __syncthreads();
    precompute_bgraph_h2_smem(smem.s_bg_h2, smem.s_bgraph_l2);
    __syncthreads();

    // Overlap gamma/LUT/s_ds_sum2 prologue with preceding W_o dX GEMM tail via Hopper PDL.
    pdl_wait();

    int b = static_cast<int>(blockIdx.x);
    const int b_stride = static_cast<int>(gridDim.x);
    if (b < cfg.batch) {
        const BatchLayout hl0 = make_layout(b, h, cfg.heads);
        cp_async_qkv_triple<kSmemRows, kWgmmaRows>(
            smem.s_q_raw[0],
            smem.s_k_raw[0],
            smem.s_v_p.mat,
            v.qgkv_bf16,
            hl0.qo,
            hl0.w,
            hl0.qs
        );
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    int stg = 0;
    while (b < cfg.batch) {
        const int b_nxt = b + b_stride;
        const BatchLayout hl = make_layout(b, h, cfg.heads);
        float lse0 = 0.0F;
        float lse1 = 0.0F;
        {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int r0 = warp * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            if (warp_lt3()) {
                const float* lse_base = v.lse + hl.lo;
                lse0 = (r0 < kS) ? (lse_base[static_cast<U32>(r0)] * kLog2E) : 0.0F;
                if (warp < 2) {
                    lse1 = lse_base[static_cast<U32>(r1)] * kLog2E;
                }
            }
            if (v.rstd_k != nullptr) {
                if (tid < kS) {
                    smem.s_k_rstd[stg][tid] = v.rstd_k[(hl.bt + sz(tid)) * sz(cfg.heads) + sz(h)];
                } else if (tid < kSmemRows) {
                    smem.s_k_rstd[stg][tid] = 0.0F;
                }
            }
            if (v.rstd_q != nullptr) {
                if (tid < kS) {
                    smem.s_q_rstd[stg][tid] = v.rstd_q[(hl.bt + sz(tid)) * sz(cfg.heads) + sz(h)];
                } else if (tid < kSmemRows) {
                    smem.s_q_rstd[stg][tid] = 0.0F;
                }
            }
        }

        // Wait for Q_cur (s_q_raw[stg]), K_cur (s_k_raw[stg]), V_cur (s_v_p) + sync rstd tables.
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Phase 1a: K_raw -> K_norm (s_kn_ds) + SMEM Q_raw -> FragA fa (0 HBM reads!).
        FragA fa;
        {
            const RstdOut kro{smem.s_k_rstd[stg], nullptr, 0U, 0, 1};
            norm_smem_4warp<kWgmmaRows>(
                smem.s_k_raw[stg],
                smem.s_kn_ds.mat,
                kro,
                smem.s_kg,
                v.rstd_k != nullptr,
                cfg.rms_eps
            );
            load_q_norm_smem_bwd(
                fa,
                smem.s_q_raw[stg],
                smem.s_q_rstd[stg],
                v.rstd_q != nullptr,
                smem.s_qg,
                cfg.rms_eps
            );
        }
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();
#endif

        // Phase 1b: WGMMA 1 S = Q_norm @ K_norm^T OVERLAPPED with cp.async(G_cur, dO_cur [, attn_raw]).
        FragP pa{};
        {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g_col = lane & 3;
            const int r0 = warp * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            const bool has_r0 = (r0 < kS);
            const int r0_safe = has_r0 ? r0 : 0;
            const float sc_l2 = kScale * kLog2E;
            float s[20];
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_nt_64x40_issue(s, fa, smem.s_kn_ds.mat);
            cp_async_g_do_pair<kSmemRows>(
                smem.s_q_raw[stg ^ 1],
                smem.s_k_raw[stg ^ 1],
                v.qgkv_bf16,
                hl.go,
                hl.qs,
                v.d_out_gated_bf16,
                hl.no,
                hl.w
            );
            if constexpr (!kRecomputeAttnRaw) {
                cp_async_mat_rows<kWgmmaRows>(smem.s_do_qn, v.attn_raw_bf16, hl.no, hl.w);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            wgmma_nt_64x40_wait(s, fa);
#else
            cp_async_g_do_pair<kSmemRows>(
                smem.s_q_raw[stg ^ 1],
                smem.s_k_raw[stg ^ 1],
                v.qgkv_bf16,
                hl.go,
                hl.qs,
                v.d_out_gated_bf16,
                hl.no,
                hl.w
            );
            if constexpr (!kRecomputeAttnRaw) {
                cp_async_mat_rows<kWgmmaRows>(smem.s_do_qn, v.attn_raw_bf16, hl.no, hl.w);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            if (warp_lt3()) {
#pragma unroll
                for (int t = 0; t < kNTiles; ++t) {
                    gemm_nt(&s[t * 4], fa, smem.s_kn_ds.mat, t);
                }
            }
#endif
            if (warp_lt3()) {
                auto pack_p0 = [&](int t, U32& p0) {
                    const int tb = t * 4;
                    const int c0 = t * 8 + g_col * 2;
                    const float2 b01 = h2_to_f2(smem.s_bg_h2[r0_safe][t * 4 + g_col]);
                    const float q0 =
                        has_r0 ? fast_exp2f(fmaf(s[tb + 0], sc_l2, b01.x) - lse0) : 0.0F;
                    const float q1 = (has_r0 && c0 + 1 < kS)
                        ? fast_exp2f(fmaf(s[tb + 1], sc_l2, b01.y) - lse0)
                        : 0.0F;
                    p0 = pack_bf16x2(q0, q1);
                };
                pack_p0(0, pa[0].x);
                pack_p0(1, pa[0].z);
                pack_p0(2, pa[1].x);
                pack_p0(3, pa[1].z);
                pack_p0(4, pa[2].x);
                if (warp < 2) {
                    auto pack_p1 = [&](int t, U32& p1) {
                        const int tb = t * 4;
                        const int c0 = t * 8 + g_col * 2;
                        const float2 b23 = h2_to_f2(smem.s_bg_h2[r1][t * 4 + g_col]);
                        const float q2 = fast_exp2f(fmaf(s[tb + 2], sc_l2, b23.x) - lse1);
                        const float q3 =
                            (c0 + 1 < kS) ? fast_exp2f(fmaf(s[tb + 3], sc_l2, b23.y) - lse1) : 0.0F;
                        p1 = pack_bf16x2(q2, q3);
                    };
                    pack_p1(0, pa[0].y);
                    pack_p1(1, pa[0].w);
                    pack_p1(2, pa[1].y);
                    pack_p1(3, pa[1].w);
                    pack_p1(4, pa[2].y);
                }
            }
        }

        // Phase 1c: optional WGMMA 2 O = P @ V -> 100% SMEM gate bwd (0 HBM reads!) -> dG, dO_raw, D_i.
        float d_i0 = 0.0F;
        float d_i1 = 0.0F;
        {
            if constexpr (kRecomputeAttnRaw) {
                float o[32];
#if HYDRA3_V72_GH200_HAS_WGMMA
                wgmma_pv_64x64_issue(o, pa, smem.s_v_p.mat);
                wgmma_pv_64x64_wait(o, pa);
#else
                if (warp_lt3()) {
#pragma unroll
                    for (int tj = 0; tj < kOTiles; ++tj) {
                        gemm_pv(&o[tj * 4], pa, smem.s_v_p.mat, tj);
                    }
                }
#endif
                if (warp_lt3()) {
#pragma unroll
                    for (int kk = 0; kk < kKSteps; ++kk) {
                        const int b0 = (kk * 2) * 4;
                        const int b1 = (kk * 2 + 1) * 4;
                        const uint4 f{
                            pack_bf16x2(o[b0 + 0], o[b0 + 1]),
                            pack_bf16x2(o[b0 + 2], o[b0 + 3]),
                            pack_bf16x2(o[b1 + 0], o[b1 + 1]),
                            pack_bf16x2(o[b1 + 2], o[b1 + 3]),
                        };
#if HYDRA3_V72_GH200_HAS_WGMMA
                        store_frag_a_tile_48_u(smem.s_do_qn, kk, f);
#else
                        store_frag_a_tile_rows<kWgmmaRows>(smem.s_do_qn, kk, f);
#endif
                    }
                }
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
            bwd_gate_rows_smem<kWgmmaRows>(
                smem.s_do_qn,
                smem.s_k_raw[stg ^ 1],
                smem.s_q_raw[stg ^ 1],
                v.dqgkv_bf16_out + hl.go,
                hl.qs,
                d_i0,
                d_i1
            );
#if !HYDRA3_V72_GH200_HAS_WGMMA
            __syncwarp();
            load_a_frags_rows<kWgmmaRows>(fa, smem.s_do_qn);
#endif
        }
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();
#endif

        // Phase 2: WGMMA 3 dP = dO_raw @ V^T OVERLAPPED with next-batch Q/K cp.async into
        // s_q_raw[stg^1] & s_k_raw[stg^1] -> store P into s_v_p + compute dS (pa) & s_ds_sum2.
        {
            float dp[20];
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_nt_64x40_ss_issue(dp, smem.s_do_qn, smem.s_v_p.mat);
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_qk_pair<kSmemRows>(
                    smem.s_q_raw[stg ^ 1],
                    smem.s_k_raw[stg ^ 1],
                    v.qgkv_bf16,
                    hn.qo,
                    hn.w,
                    hn.qs
                );
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            wgmma_nt_64x40_ss_wait(dp);
            __syncthreads();
            store_p_48x64_u(smem.s_v_p.mat, pa);
#else
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_qk_pair<kSmemRows>(
                    smem.s_q_raw[stg ^ 1],
                    smem.s_k_raw[stg ^ 1],
                    v.qgkv_bf16,
                    hn.qo,
                    hn.w,
                    hn.qs
                );
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            if (warp_lt3()) {
#pragma unroll
                for (int t = 0; t < kNTiles; ++t) {
                    gemm_nt(&dp[t * 4], fa, smem.s_v_p.mat, t);
                }
            }
            __syncthreads();
            store_p(smem.s_v_p.pmat, pa);
#endif
            if (warp_lt3()) {
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int g_col = lane & 3;
                const int r0 = warp * 16 + (lane >> 2);
                const int r1 = r0 + 8;
                const bool has_r0 = (r0 < kS);
                auto pack_ds0 = [&](int t, U32& p0) {
                    const int tb = t * 4;
                    const float2 f0 = bf2_to_f2(p0);
                    const float db0 = f0.x * (dp[tb + 0] - d_i0);
                    const float db1 = f0.y * (dp[tb + 1] - d_i0);
                    if (want_dbg && has_r0) {
                        const int p_col = t * 4 + g_col;
                        float2 cur = smem.s_ds_sum2[r0][p_col];
                        cur.x += db0;
                        cur.y += db1;
                        smem.s_ds_sum2[r0][p_col] = cur;
                    }
                    p0 = pack_bf16x2(db0 * kScale, db1 * kScale);
                };
                pack_ds0(0, pa[0].x);
                pack_ds0(1, pa[0].z);
                pack_ds0(2, pa[1].x);
                pack_ds0(3, pa[1].z);
                pack_ds0(4, pa[2].x);
                if (warp < 2) {
                    auto pack_ds1 = [&](int t, U32& p1) {
                        const int tb = t * 4;
                        const float2 f1 = bf2_to_f2(p1);
                        const float db2 = f1.x * (dp[tb + 2] - d_i1);
                        const float db3 = f1.y * (dp[tb + 3] - d_i1);
                        if (want_dbg) {
                            const int p_col = t * 4 + g_col;
                            float2 cur = smem.s_ds_sum2[r1][p_col];
                            cur.x += db2;
                            cur.y += db3;
                            smem.s_ds_sum2[r1][p_col] = cur;
                        }
                        p1 = pack_bf16x2(db2 * kScale, db3 * kScale);
                    };
                    pack_ds1(0, pa[0].y);
                    pack_ds1(1, pa[0].w);
                    pack_ds1(2, pa[1].y);
                    pack_ds1(3, pa[1].w);
                    pack_ds1(4, pa[2].y);
                }
            }
        }
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();

        // Phase 3+4 OVERLAPPED: issue WGMMA 4 (dV = P^T @ dO) AND WGMMA 5 (dQ = dS @ K_norm)
        // back-to-back on disjoint SMEM/regs; wait_group 1 drains dV so dV STG.128, next_V
        // cp.async, and Q_raw -> Q_norm ALL execute while WGMMA 5 runs on TensorCores!
        {
            float dv[32];
            float dqn[32];
            wgmma_tn_64x64_issue(dv, smem.s_v_p.mat, smem.s_do_qn);
            wgmma_pv_64x64_issue(dqn, pa, smem.s_kn_ds.mat);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            wgmma_fence_f32(dv);
            store_o32_bf16_opt(dv, v.dqgkv_bf16_out, hl.vo, hl.qs);
            __syncthreads();
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_mat_rows<kWgmmaRows>(smem.s_v_p.mat, v.qgkv_bf16, hn.vo, hn.qs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            {
                const RstdOut qro{smem.s_q_rstd[stg], nullptr, 0U, 0, 1};
                norm_smem_4warp_impl<kWgmmaRows, true>(
                    smem.s_q_raw[stg],
                    smem.s_do_qn,
                    qro,
                    smem.s_qg,
                    cfg.rms_eps
                );
            }
            wgmma_pv_64x64_wait(dqn, pa);
            __syncthreads();
            store_p_48x64_u(smem.s_kn_ds.mat, pa);
            bwd_qk_norm_from_o32_smem(
                dqn,
                smem.s_q_raw[stg],
                smem.s_q_rstd[stg],
                smem.s_qg,
                v.dqgkv_bf16_out + hl.qo,
                static_cast<U32>(hl.qs),
                v.dgamma_q_f32_io != nullptr,
                &smem.s_dgamma[0][0][0]
            );
        }
#else
        {
            FragP a_tr;
            load_tr_p(a_tr, smem.s_v_p.pmat);
            mma_store_bf16(smem.s_do_qn, a_tr, v.dqgkv_bf16_out, hl.vo, hl.qs);
        }
        __syncthreads();
        {
            float dqn[32];
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_mat_rows<kWgmmaRows>(smem.s_v_p.mat, v.qgkv_bf16, hn.vo, hn.qs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            if (warp_lt3()) {
#pragma unroll
                for (int tj = 0; tj < kOTiles; ++tj) {
                    gemm_pv(&dqn[tj * 4], pa, smem.s_kn_ds.mat, tj);
                }
            }
            {
                const RstdOut qro{smem.s_q_rstd[stg], nullptr, 0U, 0, 1};
                norm_smem_4warp_impl<kWgmmaRows, true>(
                    smem.s_q_raw[stg],
                    smem.s_do_qn,
                    qro,
                    smem.s_qg,
                    cfg.rms_eps
                );
            }
            __syncthreads();
            store_p(smem.s_kn_ds.pmat, pa);
            bwd_qk_norm_from_o32_smem(
                dqn,
                smem.s_q_raw[stg],
                smem.s_q_rstd[stg],
                smem.s_qg,
                v.dqgkv_bf16_out + hl.qo,
                static_cast<U32>(hl.qs),
                v.dgamma_q_f32_io != nullptr,
                &smem.s_dgamma[0][0][0]
            );
        }
#endif
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();
#endif

        // Phase 5: WGMMA 6 dK_norm = dS^T @ Q_norm -> fused SMEM dK QK-RMSNorm bwd.
        // Next Q/K/V are already in flight from Phases 2 & 3/4 -> zero trailing sync/prefetch!
        {
            float dkn[32];
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_tn_64x64_issue(dkn, smem.s_kn_ds.mat, smem.s_do_qn);
            wgmma_tn_64x64_wait(dkn);
#else
            FragP a_tr;
            load_tr_p(a_tr, smem.s_kn_ds.pmat);
            if (warp_lt3()) {
#pragma unroll
                for (int tj = 0; tj < kOTiles; ++tj) {
                    gemm_pv(&dkn[tj * 4], a_tr, smem.s_do_qn, tj);
                }
            }
#endif
            bwd_qk_norm_from_o32_smem(
                dkn,
                smem.s_k_raw[stg],
                smem.s_k_rstd[stg],
                smem.s_kg,
                v.dqgkv_bf16_out + hl.ko,
                static_cast<U32>(hl.qs),
                v.dgamma_k_f32_io != nullptr,
                &smem.s_dgamma[1][0][0]
            );
        }

        b = b_nxt;
        stg ^= 1;
    }

    // Sync final Phase 5 dK / s_dgamma writes before releasing downstream PDL & CTA epilogues.
    __syncthreads();
    pdl_trigger();

    // CTA Epilogue 1: reduce Warps 0..2 dgamma -> red.global.v4.f32.add!
    if (v.dgamma_q_f32_io != nullptr || v.dgamma_k_f32_io != nullptr) {
        int i = tid - (kThreads - kD / 4);
        if (i >= 0) {
            asm volatile("" : "+r"(i));
            const Sz off = sz(h) * sz(kD) + sz(i * 4);
            if (v.dgamma_q_f32_io != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_dgamma[0][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_dgamma[0][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_dgamma[0][2])[i];
                ptx::red_global_add_v4_f32(
                    v.dgamma_q_f32_io + off,
                    w0.x + w1.x + w2.x,
                    w0.y + w1.y + w2.y,
                    w0.z + w1.z + w2.z,
                    w0.w + w1.w + w2.w
                );
            }
            if (v.dgamma_k_f32_io != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_dgamma[1][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_dgamma[1][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_dgamma[1][2])[i];
                ptx::red_global_add_v4_f32(
                    v.dgamma_k_f32_io + off,
                    w0.x + w1.x + w2.x,
                    w0.y + w1.y + w2.y,
                    w0.z + w1.z + w2.z,
                    w0.w + w1.w + w2.w
                );
            }
        }
    }

    // CTA Epilogue 2: single-pass 39x39 -> 16-edge reduction into s_bgraph_l2 + red.global.v4.f32.
    if (want_dbg) {
        if (tid < kEdges) {
            smem.s_bgraph_l2[tid] = 0.0F;
        }
        __syncthreads();
        for (int idx = tid; idx < kS * kS; idx += kThreads) {
            const int rr = idx / kS;
            const int cc = idx - rr * kS;
            const float2 v2 = smem.s_ds_sum2[rr][cc >> 1];
            const float val = ((cc & 1) == 0) ? v2.x : v2.y;
            atomicAdd(&smem.s_bgraph_l2[kGh200EdgeLut.e[idx]], val);
        }
        __syncthreads();
        if (tid < 4) {
            const int e0 = tid * 4;
            ptx::red_global_add_v4_f32(
                v.d_b_graph_f32_io + sz(h * kEdges + e0),
                smem.s_bgraph_l2[e0 + 0],
                smem.s_bgraph_l2[e0 + 1],
                smem.s_bgraph_l2[e0 + 2],
                smem.s_bgraph_l2[e0 + 3]
            );
        }
    }
}

void ensure_smem_carveout_gh200(cudaStream_t stream) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    constexpr auto kCarve = cudaFuncAttributePreferredSharedMemoryCarveout;
    constexpr auto kMaxDyn = cudaFuncAttributeMaxDynamicSharedMemorySize;
    constexpr int kBwdDynBytes = static_cast<int>(sizeof(AttnBwdFusedQkGraphSmem));
    auto set_ok = [](const void* fn, cudaFuncAttribute attr, int val) noexcept -> bool {
        if (cudaFuncSetAttribute(fn, attr, val) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    };
    // 100% carveout on Hopper (228 KiB SMEM) fits 6 CTAs/SM Fwd (36 KiB) & 4 CTAs/SM Bwd (52 KiB).
    bool ok = true;
    ok = set_ok(
             reinterpret_cast<const void*>(v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<false>),
             kCarve,
             100
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<true>),
             kCarve,
             100
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<false>),
             kMaxDyn,
             kBwdDynBytes
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<true>),
             kMaxDyn,
             kBwdDynBytes
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<false>),
             kCarve,
             100
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<true>),
             kCarve,
             100
         ) &&
        ok;
    if (ok) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

bool try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphFwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 || v.qgkv_bf16 == nullptr ||
        v.out_gated_bf16 == nullptr || !ptx::al16(v.qgkv_bf16) || !ptx::al16(v.out_gated_bf16) ||
        !ptx::al16(v.attn_raw_bf16_out)) {
        return false;
    }
    ensure_smem_carveout_gh200(stream);
    const int occ = ptx::query_cur_is_hopper() ? 6 : 2;
    const dim3 grid =
        make_sm_aligned_persistent_grid(cfg.batch, cfg.heads, occ, ptx::query_cur_sm_count());
    const cudaError_t err = (v.attn_raw_bf16_out != nullptr)
        ? launch_kernel_pdl(
              grid,
              dim3(static_cast<unsigned int>(kThreads)),
              0U,
              stream,
              v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<true>,
              cfg,
              v
          )
        : launch_kernel_pdl(
              grid,
              dim3(static_cast<unsigned int>(kThreads)),
              0U,
              stream,
              v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<false>,
              cfg,
              v
          );
    return err == cudaSuccess;
}

bool try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphBwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 || v.qgkv_bf16 == nullptr ||
        v.d_out_gated_bf16 == nullptr || v.lse == nullptr || v.dqgkv_bf16_out == nullptr ||
        !ptx::al16(v.qgkv_bf16) || !ptx::al16(v.attn_raw_bf16) || !ptx::al16(v.d_out_gated_bf16) ||
        !ptx::al16(v.dqgkv_bf16_out) || !ptx::al16(v.dgamma_q_f32_io) ||
        !ptx::al16(v.dgamma_k_f32_io) || !ptx::al16(v.d_b_graph_f32_io)) {
        return false;
    }
    ensure_smem_carveout_gh200(stream);
    const int occ = ptx::query_cur_is_hopper() ? 4 : 1;
    const dim3 grid =
        make_sm_aligned_persistent_grid(cfg.batch, cfg.heads, occ, ptx::query_cur_sm_count());
    constexpr Sz kBwdDynBytes = sizeof(AttnBwdFusedQkGraphSmem);
    const cudaError_t err = (v.attn_raw_bf16 == nullptr)
        ? launch_kernel_pdl(
              grid,
              dim3(static_cast<unsigned int>(kThreads)),
              kBwdDynBytes,
              stream,
              v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<true>,
              cfg,
              v
          )
        : launch_kernel_pdl(
              grid,
              dim3(static_cast<unsigned int>(kThreads)),
              kBwdDynBytes,
              stream,
              v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<false>,
              cfg,
              v
          );
    return err == cudaSuccess;
}

}  // namespace hydra3::v72::gh200
