#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_event_gru_common.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72/common/event_gru_detail.cuh"

namespace hydra3::v72::gh200::event_gru_bwd_detail {

namespace ptx = hydra3::v72::gh200::detail;
using namespace hydra3::v72::detail;
using namespace hydra3::v72::gh200::event_gru_detail;

static_assert(kMaxLen <= 127, "cnt and last store counts/indices in int8_t");

struct alignas(16) BwdDynSmem {
    alignas(16) U32 dph_bf2[kRecGames][k3 / 2 + 4];  // 12,544 B (196%32==4 -> 0 bank conf)
    alignas(16) float dh_add[kRecGames][kDim + 4];  // 8,448 B (132%32==4 -> 0 bank conf)
    alignas(16) float dm_seat[kRecGames][5][kDim];  // 40,960 B (seats 34..37 + tok38; reused epil)
    alignas(16) float inv_cnt[kRecGames][40];  // 2,560 B
    alignas(16) std::uint16_t ev_dec[kRecGames][kMaxLen];  // 3,072 B
    alignas(16) std::int8_t cnt[kRecGames][40];  // 640 B
    alignas(16) std::int8_t last[kRecGames][40];  // 640 B
    alignas(16) float bhn[kDim];  // 512 B
    int len[kRecGames];  // 64 B
    int max_t;  // 4 B
};

constexpr std::size_t kBwdDynSmemBytes = sizeof(BwdDynSmem);
static_assert(
    kBwdDynSmemBytes <= 73728U,
    "BwdDynSmem fits in <72 KiB (leaves 156 KiB L1 on GH200)"
);

__device__ __forceinline__ void bwd_zero_tail_gates_gh200(
    bool ok,
    int b_me,
    int my_len,
    int max_len,
    Sz b_sz,
    int d4,
    Bf16* xg_bf16,
    Bf16* dph_bf16
) noexcept {
    if (!ok) {
        return;
    }
    const uint2 zu2 = make_uint2(0U, 0U);
    for (int t = my_len; t < max_len; ++t) {
        const Sz tb3 = (static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me)) * k3;
        *reinterpret_cast<uint2*>(xg_bf16 + tb3 + d4) = zu2;
        *reinterpret_cast<uint2*>(xg_bf16 + tb3 + kDim + d4) = zu2;
        *reinterpret_cast<uint2*>(xg_bf16 + tb3 + 2 * kDim + d4) = zu2;
        *reinterpret_cast<uint2*>(dph_bf16 + tb3 + d4) = zu2;
        *reinterpret_cast<uint2*>(dph_bf16 + tb3 + kDim + d4) = zu2;
        *reinterpret_cast<uint2*>(dph_bf16 + tb3 + 2 * kDim + d4) = zu2;
    }
}

__device__ __forceinline__ void bwd_prefetch_step_gh200(
    const BwdDynSmem& sm,
    const EventGruGradViews& g,
    const Bf16* nh_bf16,
    Sz b_sz,
    int d4,
    int g_idx,
    bool ok,
    int b_me,
    int my_len,
    const float* dout_b,
    int t
) noexcept {
    if (!ok || t >= my_len) {
        return;
    }
    const Sz tb_p = static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me);
    const Sz tb3_p = tb_p * k3;
    ptx::prefetch_global_l1(g.cache_gates + tb3_p + d4);
    ptx::prefetch_global_l1(g.cache_gates + tb3_p + kDim + d4);
    ptx::prefetch_global_l1(g.cache_gates + tb3_p + 2 * kDim + d4);
    if (t > 0) {
        const Sz tb_prev = static_cast<Sz>(t - 1) * b_sz + static_cast<Sz>(b_me);
        ptx::prefetch_global_l1(g.cache_h + tb_prev * kDim + d4);
        ptx::prefetch_global_l1(nh_bf16 + tb_p * kDim + d4);
    }
    const std::uint16_t ev_p = sm.ev_dec[g_idx][t];
    if (ev_p != 0U) {
        const int face_p = static_cast<int>(ev_p >> 4U);
        if (face_p < 34) {
            ptx::prefetch_global_l1(dout_b + face_p * 2 * kDim);
        }
    }
}

__device__ __forceinline__ void bwd_preload_dm_gh200(
    BwdDynSmem& sm,
    int d4,
    int g_idx,
    bool ok,
    const float* dout_b
) noexcept {
    if (!ok) {
        return;
    }
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int rs = 0; rs < 5; ++rs) {
        const int tok = 34 + rs;
        if (sm.cnt[g_idx][tok] > 0) {
            const float inv_c = sm.inv_cnt[g_idx][tok];
            const float4 dm = __ldg(reinterpret_cast<const float4*>(dout_b + tok * 2 * kDim));
            *reinterpret_cast<float4*>(&sm.dm_seat[g_idx][rs][d4]) =
                make_float4(dm.x * inv_c, dm.y * inv_c, dm.z * inv_c, dm.w * inv_c);
        } else {
            *reinterpret_cast<float4*>(&sm.dm_seat[g_idx][rs][d4]) = z4;
        }
    }
}

__device__ __forceinline__ void bwd_elem_gh200(
    float& dh_e,
    float rv,
    float zv,
    float nv,
    float hp,
    float nh,
    float bhn,
    float& b0_acc,
    float& b1_acc,
    float& b2_acc,
    float& b3_acc,
    float& dpr,
    float& dpz,
    float& dpn,
    float& dpnh
) noexcept {
    const float dn = dh_e * (1.0F - zv);
    const float dz = dh_e * (hp - nv);
    dpn = dn * (1.0F - nv * nv);
    dpr = dpn * (bhn + nh) * rv * (1.0F - rv);
    dpz = dz * zv * (1.0F - zv);
    dpnh = dpn * rv;
    dh_e *= zv;
    b0_acc += dpr;
    b1_acc += dpz;
    b2_acc += dpn;
    b3_acc += dpnh;
}

struct BwdStepCtx {
    int t;
    int d4;
    int u2_idx;
    Sz b_sz;
    float4 bhn4;
    const float* cache_gates;
    const float* cache_h;
    const Bf16* nh_bf16;
    Bf16* xg_bf16;
    Bf16* dph_bf16;
};

__device__ __forceinline__ void bwd_step_game_gh200(
    BwdDynSmem& sm,
    const BwdStepCtx& ctx,
    int g_idx,
    bool active,
    int b_me,
    const float* dout_b,
    int last38,
    float4& dh,
    float4& ba0,
    float4& ba1,
    float4& ba2,
    float4& ba3
) noexcept {
    const uint2 zu2 = make_uint2(0U, 0U);
    if (!active) {
        *reinterpret_cast<uint2*>(&sm.dph_bf2[g_idx][ctx.u2_idx]) = zu2;
        *reinterpret_cast<uint2*>(&sm.dph_bf2[g_idx][64 + ctx.u2_idx]) = zu2;
        *reinterpret_cast<uint2*>(&sm.dph_bf2[g_idx][128 + ctx.u2_idx]) = zu2;
        return;
    }
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const Sz tb = static_cast<Sz>(ctx.t) * ctx.b_sz + static_cast<Sz>(b_me);
    const Sz tb3 = tb * k3;
    const float4 rv4 = __ldg(reinterpret_cast<const float4*>(ctx.cache_gates + tb3 + ctx.d4));
    const float4 zv4 =
        __ldg(reinterpret_cast<const float4*>(ctx.cache_gates + tb3 + kDim + ctx.d4));
    const float4 nv4 =
        __ldg(reinterpret_cast<const float4*>(ctx.cache_gates + tb3 + 2 * kDim + ctx.d4));
    float4 hp4 = z4;
    float2 nh_lo = make_float2(0.0F, 0.0F);
    float2 nh_hi = make_float2(0.0F, 0.0F);
    if (ctx.t > 0) {
        const Sz tb_prev = static_cast<Sz>(ctx.t - 1) * ctx.b_sz + static_cast<Sz>(b_me);
        hp4 = __ldg(reinterpret_cast<const float4*>(ctx.cache_h + tb_prev * kDim + ctx.d4));
        const uint2 nhu = __ldg(reinterpret_cast<const uint2*>(ctx.nh_bf16 + tb * kDim + ctx.d4));
        nh_lo = unpack_bf16x2_gh200(nhu.x);
        nh_hi = unpack_bf16x2_gh200(nhu.y);
    }

    const std::uint16_t ev_dec = sm.ev_dec[g_idx][ctx.t];
    if (ev_dec != 0U) {
        const int face = static_cast<int>(ev_dec >> 4U);
        if (face < 34) {
            const float inv_c = sm.inv_cnt[g_idx][face];
            const float4 dm = __ldg(reinterpret_cast<const float4*>(dout_b + face * 2 * kDim));
            dh.x = fmaf(dm.x, inv_c, dh.x);
            dh.y = fmaf(dm.y, inv_c, dh.y);
            dh.z = fmaf(dm.z, inv_c, dh.z);
            dh.w = fmaf(dm.w, inv_c, dh.w);
            if (static_cast<int>(sm.last[g_idx][face]) == ctx.t) {
                const float4 dl =
                    __ldg(reinterpret_cast<const float4*>(dout_b + face * 2 * kDim + kDim));
                dh.x += dl.x;
                dh.y += dl.y;
                dh.z += dl.z;
                dh.w += dl.w;
            }
        }
        if ((ev_dec & 2U) != 0U) {
            const int rs = static_cast<int>((ev_dec >> 2U) & 3U);
            const float4 dms = *reinterpret_cast<const float4*>(&sm.dm_seat[g_idx][rs][ctx.d4]);
            dh.x += dms.x;
            dh.y += dms.y;
            dh.z += dms.z;
            dh.w += dms.w;
            if (static_cast<int>(sm.last[g_idx][34 + rs]) == ctx.t) {
                const float4 dl =
                    __ldg(reinterpret_cast<const float4*>(dout_b + (34 + rs) * 2 * kDim + kDim));
                dh.x += dl.x;
                dh.y += dl.y;
                dh.z += dl.z;
                dh.w += dl.w;
            }
        }
        const float4 dm38 = *reinterpret_cast<const float4*>(&sm.dm_seat[g_idx][4][ctx.d4]);
        dh.x += dm38.x;
        dh.y += dm38.y;
        dh.z += dm38.z;
        dh.w += dm38.w;
        if (last38 == ctx.t) {
            const float4 dl38 =
                __ldg(reinterpret_cast<const float4*>(dout_b + 38 * 2 * kDim + kDim));
            dh.x += dl38.x;
            dh.y += dl38.y;
            dh.z += dl38.z;
            dh.w += dl38.w;
        }
    }

    float dpr0 = 0.0F;
    float dpz0 = 0.0F;
    float dpn0 = 0.0F;
    float dpnh0 = 0.0F;
    float dpr1 = 0.0F;
    float dpz1 = 0.0F;
    float dpn1 = 0.0F;
    float dpnh1 = 0.0F;
    bwd_elem_gh200(
        dh.x,
        rv4.x,
        zv4.x,
        nv4.x,
        hp4.x,
        nh_lo.x,
        ctx.bhn4.x,
        ba0.x,
        ba1.x,
        ba2.x,
        ba3.x,
        dpr0,
        dpz0,
        dpn0,
        dpnh0
    );
    bwd_elem_gh200(
        dh.y,
        rv4.y,
        zv4.y,
        nv4.y,
        hp4.y,
        nh_lo.y,
        ctx.bhn4.y,
        ba0.y,
        ba1.y,
        ba2.y,
        ba3.y,
        dpr1,
        dpz1,
        dpn1,
        dpnh1
    );
    const U32 dpr_lo = pack_bf16x2_gh200(dpr0, dpr1);
    const U32 dpz_lo = pack_bf16x2_gh200(dpz0, dpz1);
    const U32 dpn_lo = pack_bf16x2_gh200(dpn0, dpn1);
    const U32 dpnh_lo = pack_bf16x2_gh200(dpnh0, dpnh1);

    bwd_elem_gh200(
        dh.z,
        rv4.z,
        zv4.z,
        nv4.z,
        hp4.z,
        nh_hi.x,
        ctx.bhn4.z,
        ba0.z,
        ba1.z,
        ba2.z,
        ba3.z,
        dpr0,
        dpz0,
        dpn0,
        dpnh0
    );
    bwd_elem_gh200(
        dh.w,
        rv4.w,
        zv4.w,
        nv4.w,
        hp4.w,
        nh_hi.y,
        ctx.bhn4.w,
        ba0.w,
        ba1.w,
        ba2.w,
        ba3.w,
        dpr1,
        dpz1,
        dpn1,
        dpnh1
    );
    const uint2 dpr_u = make_uint2(dpr_lo, pack_bf16x2_gh200(dpr0, dpr1));
    const uint2 dpz_u = make_uint2(dpz_lo, pack_bf16x2_gh200(dpz0, dpz1));
    const uint2 dpn_u = make_uint2(dpn_lo, pack_bf16x2_gh200(dpn0, dpn1));
    const uint2 dpnh_u = make_uint2(dpnh_lo, pack_bf16x2_gh200(dpnh0, dpnh1));

    *reinterpret_cast<uint2*>(ctx.xg_bf16 + tb3 + ctx.d4) = dpr_u;
    *reinterpret_cast<uint2*>(ctx.xg_bf16 + tb3 + kDim + ctx.d4) = dpz_u;
    *reinterpret_cast<uint2*>(ctx.xg_bf16 + tb3 + 2 * kDim + ctx.d4) = dpn_u;
    *reinterpret_cast<uint2*>(ctx.dph_bf16 + tb3 + ctx.d4) = dpr_u;
    *reinterpret_cast<uint2*>(ctx.dph_bf16 + tb3 + kDim + ctx.d4) = dpz_u;
    *reinterpret_cast<uint2*>(ctx.dph_bf16 + tb3 + 2 * kDim + ctx.d4) = dpnh_u;

    *reinterpret_cast<uint2*>(&sm.dph_bf2[g_idx][ctx.u2_idx]) = dpr_u;
    *reinterpret_cast<uint2*>(&sm.dph_bf2[g_idx][64 + ctx.u2_idx]) = dpz_u;
    *reinterpret_cast<uint2*>(&sm.dph_bf2[g_idx][128 + ctx.u2_idx]) = dpnh_u;
}

struct EventBwdPrepBf16Args {
    const float* gru_wx = nullptr;
    const float* gru_wh = nullptr;
    const float* cache_h = nullptr;
    Bf16* wx_bf16 = nullptr;
    Bf16* wh_bf16 = nullptr;
    Bf16* cache_h_bf16 = nullptr;
    Sz cache_h_elems = 0U;
};

constexpr int kConvBwdGroups = 4;  // 4 games/CTA x 64 threads/game (2 ch/thread = float2/U32)
constexpr int kConvBwdThreads = kConvBwdGroups * 64;  // 256 (8 warps)

}  // namespace hydra3::v72::gh200::event_gru_bwd_detail

namespace hydra3::v72::gh200 {

using namespace hydra3::v72::detail;
using namespace hydra3::v72::gh200::event_gru_detail;
using namespace hydra3::v72::gh200::event_gru_bwd_detail;
namespace ptx = hydra3::v72::gh200::detail;

}  // namespace hydra3::v72::gh200
