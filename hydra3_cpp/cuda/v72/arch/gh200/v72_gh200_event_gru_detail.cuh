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

namespace hydra3::v72::gh200::event_gru_fwd_detail {

namespace ptx = hydra3::v72::gh200::detail;
using namespace hydra3::v72::detail;
using namespace hydra3::v72::gh200::event_gru_detail;

constexpr int kConvFwdWarps = 8;
constexpr int kConvFwdThreads = kConvFwdWarps * 32;  // 256 (1 warp = 1 game, 4 ch/lane)

struct alignas(16) FwdDynSmem {
    union {
        alignas(16) float stage[16][k3 + 4];  // 24,832 B (16-row coalesced W_h staging)

        struct {
            alignas(16) float uh[kRecGames][k3 + 4];  // 24,832 B (388%32==4 -> 0 bank conf)
            alignas(16) float seat_sum[kRecGames][4][kDim];  // 32,768 B
        } run;
    } u;  // 57,600 B

    alignas(16) U32 h_bf2[kRecGames][68];  // 4,352 B (68%32==4 -> 0 bank conf)
    alignas(16) float inv_cnt[kRecGames][40];  // 2,560 B
    alignas(16) std::uint16_t ev_dec[kRecGames][kMaxLen];  // 3,072 B
    alignas(16) std::int8_t cnt[kRecGames][40];  // 640 B
    alignas(16) std::int8_t last[kRecGames][40];  // 640 B
    alignas(16) float br[kDim];  // 512 B
    alignas(16) float bz[kDim];  // 512 B
    alignas(16) float bn[kDim];  // 512 B
    alignas(16) float bhn[kDim];  // 512 B
    int len[kRecGames];  // 64 B
    int max_t;  // 4 B
};

constexpr std::size_t kFwdDynSmemBytes = sizeof(FwdDynSmem);
static_assert(
    kFwdDynSmemBytes <= 73728U,
    "FwdDynSmem fits in <72 KiB (leaves 156 KiB L1 on GH200)"
);

__device__ __forceinline__ void fwd_zero_unwritten_out_gh200(bool ok, float* out_b) noexcept {
    if (!ok) {
        return;
    }
    const uint4 zu4 = make_uint4(0U, 0U, 0U, 0U);
    for (int tok = 0; tok < 34; ++tok) {
        ptx::st_global_v4_u32(out_b + tok * 2 * kDim + kDim, zu4);
    }
    for (int tok = 34; tok < kToks; ++tok) {
        ptx::st_global_v4_u32(out_b + tok * 2 * kDim, zu4);
        ptx::st_global_v4_u32(out_b + tok * 2 * kDim + kDim, zu4);
    }
}

struct FwdStepCtx {
    int t;
    int lane;
    int d4;
    Sz b_sz;
    bool save_cache;
    float4 br4;
    float4 bz4;
    float4 bn4;
    float4 bhn4;
    float* cache_h;
    float* cache_gates;
};

__device__ __forceinline__ void fwd_step_game_gh200(
    FwdDynSmem& sm,
    const FwdStepCtx& ctx,
    int g_idx,
    bool active,
    int b_me,
    float* out_b,
    uint2 xr_u,
    uint2 xz_u,
    uint2 xn_u,
    std::uint16_t ev_dec,
    int last38,
    float4& hv,
    float4& tok38_sum
) noexcept {
    if (!active) {
        *reinterpret_cast<uint2*>(&sm.h_bf2[g_idx][ctx.lane * 2]) = make_uint2(0U, 0U);
        return;
    }
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const float2 xr0 = unpack_bf16x2_gh200(xr_u.x);
    const float2 xr1 = unpack_bf16x2_gh200(xr_u.y);
    const float2 xz0 = unpack_bf16x2_gh200(xz_u.x);
    const float2 xz1 = unpack_bf16x2_gh200(xz_u.y);
    const float2 xn0 = unpack_bf16x2_gh200(xn_u.x);
    const float2 xn1 = unpack_bf16x2_gh200(xn_u.y);
    const float4 ur =
        (ctx.t > 0) ? *reinterpret_cast<const float4*>(&sm.u.run.uh[g_idx][ctx.d4]) : z4;
    const float4 uz =
        (ctx.t > 0) ? *reinterpret_cast<const float4*>(&sm.u.run.uh[g_idx][kDim + ctx.d4]) : z4;
    const float4 un =
        (ctx.t > 0) ? *reinterpret_cast<const float4*>(&sm.u.run.uh[g_idx][2 * kDim + ctx.d4]) : z4;

    const float4 rv = make_float4(
        fast_sigmoid_gh200(ctx.br4.x + xr0.x + ur.x),
        fast_sigmoid_gh200(ctx.br4.y + xr0.y + ur.y),
        fast_sigmoid_gh200(ctx.br4.z + xr1.x + ur.z),
        fast_sigmoid_gh200(ctx.br4.w + xr1.y + ur.w)
    );
    const float4 zv = make_float4(
        fast_sigmoid_gh200(ctx.bz4.x + xz0.x + uz.x),
        fast_sigmoid_gh200(ctx.bz4.y + xz0.y + uz.y),
        fast_sigmoid_gh200(ctx.bz4.z + xz1.x + uz.z),
        fast_sigmoid_gh200(ctx.bz4.w + xz1.y + uz.w)
    );
    const float4 nv = make_float4(
        fast_tanh_gh200(fmaf(rv.x, ctx.bhn4.x + un.x, ctx.bn4.x + xn0.x)),
        fast_tanh_gh200(fmaf(rv.y, ctx.bhn4.y + un.y, ctx.bn4.y + xn0.y)),
        fast_tanh_gh200(fmaf(rv.z, ctx.bhn4.z + un.z, ctx.bn4.z + xn1.x)),
        fast_tanh_gh200(fmaf(rv.w, ctx.bhn4.w + un.w, ctx.bn4.w + xn1.y))
    );
    hv = make_float4(
        fmaf(1.0F - zv.x, nv.x, zv.x * hv.x),
        fmaf(1.0F - zv.y, nv.y, zv.y * hv.y),
        fmaf(1.0F - zv.z, nv.z, zv.z * hv.z),
        fmaf(1.0F - zv.w, nv.w, zv.w * hv.w)
    );

    *reinterpret_cast<uint2*>(&sm.h_bf2[g_idx][ctx.lane * 2]) =
        make_uint2(pack_bf16x2_gh200(hv.x, hv.y), pack_bf16x2_gh200(hv.z, hv.w));

    if (ctx.save_cache) {
        const Sz tb = static_cast<Sz>(ctx.t) * ctx.b_sz + static_cast<Sz>(b_me);
        st_global_f4_gh200(ctx.cache_h + tb * kDim + ctx.d4, hv);
        float* cg_dst = ctx.cache_gates + tb * k3;
        st_global_f4_gh200(cg_dst + ctx.d4, rv);
        st_global_f4_gh200(cg_dst + kDim + ctx.d4, zv);
        st_global_f4_gh200(cg_dst + 2 * kDim + ctx.d4, nv);
    }
    if (ev_dec != 0U) {
        const int face = static_cast<int>(ev_dec >> 4U);
        if (face < 34) {
            const float inv_c = sm.inv_cnt[g_idx][face];
            ptx::red_global_add_v4_f32(
                out_b + face * 2 * kDim,
                hv.x * inv_c,
                hv.y * inv_c,
                hv.z * inv_c,
                hv.w * inv_c
            );
            if (ctx.t == static_cast<int>(sm.last[g_idx][face])) {
                st_global_f4_gh200(out_b + face * 2 * kDim + kDim, hv);
            }
        }
        if ((ev_dec & 2U) != 0U) {
            const int rs = static_cast<int>((ev_dec >> 2U) & 3U);
            const float4 cur =
                *reinterpret_cast<const float4*>(&sm.u.run.seat_sum[g_idx][rs][ctx.d4]);
            *reinterpret_cast<float4*>(&sm.u.run.seat_sum[g_idx][rs][ctx.d4]) =
                make_float4(cur.x + hv.x, cur.y + hv.y, cur.z + hv.z, cur.w + hv.w);
            if (ctx.t == static_cast<int>(sm.last[g_idx][34 + rs])) {
                st_global_f4_gh200(out_b + (34 + rs) * 2 * kDim + kDim, hv);
            }
        }
        tok38_sum = make_float4(
            tok38_sum.x + hv.x,
            tok38_sum.y + hv.y,
            tok38_sum.z + hv.z,
            tok38_sum.w + hv.w
        );
        if (ctx.t == last38) {
            st_global_f4_gh200(out_b + 38 * 2 * kDim + kDim, hv);
        }
    }
}

__device__ __forceinline__ void fwd_finalize_game_gh200(
    const FwdDynSmem& sm,
    int d4,
    int g_idx,
    bool ok,
    float* out_b,
    float4 tok38_sum
) noexcept {
    if (!ok) {
        return;
    }
    const uint4 zu4 = make_uint4(0U, 0U, 0U, 0U);
    for (int face = 0; face < 34; ++face) {
        if (sm.cnt[g_idx][face] == 0) {
            ptx::st_global_v4_u32(out_b + face * 2 * kDim + kDim, zu4);
        }
    }
#pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        if (sm.cnt[g_idx][34 + rs] > 0) {
            const float inv_c = sm.inv_cnt[g_idx][34 + rs];
            const float4 s4 = *reinterpret_cast<const float4*>(&sm.u.run.seat_sum[g_idx][rs][d4]);
            st_global_f4_gh200(
                out_b + (34 + rs) * 2 * kDim,
                make_float4(s4.x * inv_c, s4.y * inv_c, s4.z * inv_c, s4.w * inv_c)
            );
        } else {
            ptx::st_global_v4_u32(out_b + (34 + rs) * 2 * kDim, zu4);
            ptx::st_global_v4_u32(out_b + (34 + rs) * 2 * kDim + kDim, zu4);
        }
    }
    if (sm.cnt[g_idx][38] > 0) {
        const float inv_c38 = sm.inv_cnt[g_idx][38];
        st_global_f4_gh200(
            out_b + 38 * 2 * kDim,
            make_float4(
                tok38_sum.x * inv_c38,
                tok38_sum.y * inv_c38,
                tok38_sum.z * inv_c38,
                tok38_sum.w * inv_c38
            )
        );
    } else {
        ptx::st_global_v4_u32(out_b + 38 * 2 * kDim, zu4);
        ptx::st_global_v4_u32(out_b + 38 * 2 * kDim + kDim, zu4);
    }
}

}  // namespace hydra3::v72::gh200::event_gru_fwd_detail

namespace hydra3::v72::gh200 {

using namespace hydra3::v72::detail;
using namespace hydra3::v72::gh200::event_gru_detail;
using namespace hydra3::v72::gh200::event_gru_fwd_detail;
namespace ptx = hydra3::v72::gh200::detail;

}  // namespace hydra3::v72::gh200
