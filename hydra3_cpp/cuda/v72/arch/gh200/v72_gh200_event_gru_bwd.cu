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

namespace hydra3::v72::gh200 {
namespace {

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

// Persistent single-launch 16-game/CTA (8 warps = 2 adjacent length-sorted games/warp) BF16-MMA
// Event-GRU Backward + Prescan + CTA-reduced bias_acc: 128 CTAs at B=2048 = 0.97 single wave on
// 132 GH200 SMs! Keeps 100% of W_h[128, 384] pinned in 96 registers (0 dyn_wh SMEM reads!), reuses
// W_h across two N=8 m16n8k16 passes (games 0..7 and 8..15), shares warp bias accumulators across
// both games (-16 regs), writes 16x fewer bias_acc rows, and preserves STACK: 0!
__global__ void __launch_bounds__(kRecThreads, 1) v72_event_gru_rec_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    EventGruWorkspace ws,
    const Bf16* __restrict__ wh_bf16,
    const std::int32_t* __restrict__ len_perm
) {
    extern __shared__ uint4 dyn_smem_raw[];
    auto& sm = *reinterpret_cast<BwdDynSmem*>(dyn_smem_raw);

    const int b0 = static_cast<int>(blockIdx.x) * kRecGames;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31 (4 channels/lane)
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;  // 0..3
    const int g_a = warp * 2;  // 0, 2, ..., 14
    const int g_b = g_a + 1;  // 1, 3, ..., 15
    const int d4 = lane * 4;  // 0, 4, ..., 124

    const int slot_a = b0 + g_a;
    const int slot_b = b0 + g_b;
    const bool valid_a = (slot_a < cfg.batch);
    const bool valid_b = (slot_b < cfg.batch);
    const int b_me_a = valid_a ? ((len_perm != nullptr) ? __ldg(len_perm + slot_a) : slot_a) : 0;
    const int b_me_b = valid_b ? ((len_perm != nullptr) ? __ldg(len_perm + slot_b) : slot_b) : 0;
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const uint4 zu4 = make_uint4(0U, 0U, 0U, 0U);

    if (tid < kDim) {
        sm.bhn[tid] = w.gru_bh[2 * kDim + tid];
    }

    int my_len_a = 0;
    if (valid_a) {
        const int lr = (g.event_lens != nullptr) ? __ldg(g.event_lens + b_me_a) : cfg.max_len;
        my_len_a = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
    }
    int my_len_b = 0;
    if (valid_b) {
        const int lr = (g.event_lens != nullptr) ? __ldg(g.event_lens + b_me_b) : cfg.max_len;
        my_len_b = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
    }
    if (lane == 0) {
        sm.len[g_a] = my_len_a;
        sm.len[g_b] = my_len_b;
    }
    for (int tok = lane; tok < kToks; tok += 32) {
        sm.cnt[g_a][tok] = 0;
        sm.last[g_a][tok] = -1;
        sm.cnt[g_b][tok] = 0;
        sm.last[g_b][tok] = -1;
    }

    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    if (valid_a) {
        const Sz ev_base_a = static_cast<Sz>(b_me_a) * ev_stride;
        for (int t = lane; t < my_len_a; t += 32) {
            sm.ev_dec[g_a][t] =
                encode_rec_ev_gh200(__ldg(g.events_u32 + ev_base_a + static_cast<Sz>(t)));
        }
    }
    if (valid_b) {
        const Sz ev_base_b = static_cast<Sz>(b_me_b) * ev_stride;
        for (int t = lane; t < my_len_b; t += 32) {
            sm.ev_dec[g_b][t] =
                encode_rec_ev_gh200(__ldg(g.events_u32 + ev_base_b + static_cast<Sz>(t)));
        }
    }
    __syncwarp();

    if (lane < 2) {
        const int g_scan = (lane == 0) ? g_a : g_b;
        const bool ok_scan = (lane == 0) ? valid_a : valid_b;
        const int len_scan = (lane == 0) ? my_len_a : my_len_b;
        if (ok_scan) {
            for (int t = 0; t < len_scan; ++t) {
                const std::uint16_t dec = sm.ev_dec[g_scan][t];
                if (dec == 0U) {
                    continue;
                }
                const int face = static_cast<int>(dec >> 4U);
                if (face < 34) {
                    sm.cnt[g_scan][face] = static_cast<std::int8_t>(sm.cnt[g_scan][face] + 1);
                    sm.last[g_scan][face] = static_cast<std::int8_t>(t);
                }
                if ((dec & 2U) != 0U) {
                    const int rs = static_cast<int>((dec >> 2U) & 3U);
                    sm.cnt[g_scan][34 + rs] = static_cast<std::int8_t>(sm.cnt[g_scan][34 + rs] + 1);
                    sm.last[g_scan][34 + rs] = static_cast<std::int8_t>(t);
                }
                sm.cnt[g_scan][38] = static_cast<std::int8_t>(sm.cnt[g_scan][38] + 1);
                sm.last[g_scan][38] = static_cast<std::int8_t>(t);
            }
        }
    }
    __syncwarp();

    for (int tok = lane; tok < kToks; tok += 32) {
        const int ca = static_cast<int>(sm.cnt[g_a][tok]);
        const int cb = static_cast<int>(sm.cnt[g_b][tok]);
        sm.inv_cnt[g_a][tok] = (ca > 0) ? (1.0F / static_cast<float>(ca)) : 0.0F;
        sm.inv_cnt[g_b][tok] = (cb > 0) ? (1.0F / static_cast<float>(cb)) : 0.0F;
    }

    const Sz b_sz = static_cast<Sz>(cfg.batch);
    Bf16* xg_bf16 = reinterpret_cast<Bf16*>(ws.x_gates);
    Bf16* dph_bf16 = reinterpret_cast<Bf16*>(ws.d_pre_h);
    const Bf16* nh_bf16 = reinterpret_cast<const Bf16*>(ws.nh_or_dc2);

    bwd_zero_tail_gates_gh200(valid_a, b_me_a, my_len_a, cfg.max_len, b_sz, d4, xg_bf16, dph_bf16);
    bwd_zero_tail_gates_gh200(valid_b, b_me_b, my_len_b, cfg.max_len, b_sz, d4, xg_bf16, dph_bf16);
    __syncthreads();

    if (tid == 0) {
        int mt = 0;
#pragma unroll
        for (int i = 0; i < kRecGames; ++i) {
            if (sm.len[i] > mt) {
                mt = sm.len[i];
            }
        }
        sm.max_t = mt;
    }
    __syncthreads();

    const int max_t = sm.max_t;
    if (max_t <= 0) {
        if (warp < 4) {
            ptx::st_global_v4_u32(
                ws.bias_acc + (static_cast<Sz>(blockIdx.x) * 4U + static_cast<Sz>(warp)) * kDim +
                    d4,
                zu4
            );
        }
        return;
    }

    const float* dout_b_a =
        valid_a ? (g.d_out_tokens_2d + static_cast<Sz>(b_me_a) * kToks * 2U * kDim + d4) : nullptr;
    const float* dout_b_b =
        valid_b ? (g.d_out_tokens_2d + static_cast<Sz>(b_me_b) * kToks * 2U * kDim + d4) : nullptr;

    bwd_prefetch_step_gh200(
        sm,
        g,
        nh_bf16,
        b_sz,
        d4,
        g_a,
        valid_a,
        b_me_a,
        my_len_a,
        dout_b_a,
        max_t - 1
    );
    bwd_prefetch_step_gh200(
        sm,
        g,
        nh_bf16,
        b_sz,
        d4,
        g_b,
        valid_b,
        b_me_b,
        my_len_b,
        dout_b_b,
        max_t - 1
    );

    // Load 100% of W_h[128, 384] BF16 directly into 96 registers (0 dyn_wh SMEM reads!).
    U32 wt_reg[24][4];
    const int n_base = warp * 16;
    const U32* wh_u32_r0 =
        reinterpret_cast<const U32*>(wh_bf16 + static_cast<Sz>(n_base + gid) * k3);
    const U32* wh_u32_r1 =
        reinterpret_cast<const U32*>(wh_bf16 + static_cast<Sz>(n_base + gid + 8) * k3);
#pragma unroll
    for (int ks = 0; ks < 24; ++ks) {
        const int k2 = ks * 8 + tig;
        wt_reg[ks][0] = __ldg(wh_u32_r0 + k2);
        wt_reg[ks][1] = __ldg(wh_u32_r1 + k2);
        wt_reg[ks][2] = __ldg(wh_u32_r0 + k2 + 4);
        wt_reg[ks][3] = __ldg(wh_u32_r1 + k2 + 4);
    }

    bwd_preload_dm_gh200(sm, d4, g_a, valid_a, dout_b_a);
    bwd_preload_dm_gh200(sm, d4, g_b, valid_b, dout_b_b);

    const int last38_a = valid_a ? static_cast<int>(sm.last[g_a][38]) : -1;
    const int last38_b = valid_b ? static_cast<int>(sm.last[g_b][38]) : -1;

    float4 dh_a = z4;
    float4 dh_b = z4;
    float4 ba0 = z4;
    float4 ba1 = z4;
    float4 ba2 = z4;
    float4 ba3 = z4;
    const int u2_idx = lane * 2;

    for (int t = max_t - 1; t >= 0; --t) {
        const bool active_a = valid_a && (t < my_len_a);
        const bool active_b = valid_b && (t < my_len_b);
        const BwdStepCtx bctx{
            t,
            d4,
            u2_idx,
            b_sz,
            *reinterpret_cast<const float4*>(&sm.bhn[d4]),
            g.cache_gates,
            g.cache_h,
            nh_bf16,
            xg_bf16,
            dph_bf16
        };
        bwd_step_game_gh200(
            sm,
            bctx,
            g_a,
            active_a,
            b_me_a,
            dout_b_a,
            last38_a,
            dh_a,
            ba0,
            ba1,
            ba2,
            ba3
        );
        bwd_step_game_gh200(
            sm,
            bctx,
            g_b,
            active_b,
            b_me_b,
            dout_b_b,
            last38_b,
            dh_b,
            ba0,
            ba1,
            ba2,
            ba3
        );

        if (t > 0) {
            bwd_prefetch_step_gh200(
                sm,
                g,
                nh_bf16,
                b_sz,
                d4,
                g_a,
                valid_a,
                b_me_a,
                my_len_a,
                dout_b_a,
                t - 1
            );
            bwd_prefetch_step_gh200(
                sm,
                g,
                nh_bf16,
                b_sz,
                d4,
                g_b,
                valid_b,
                b_me_b,
                my_len_b,
                dout_b_b,
                t - 1
            );
            __syncthreads();

            float ca[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float cb[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ks = 0; ks < 24; ++ks) {
                const int k2 = ks * 8 + tig;
                const U32 ba_lo = sm.dph_bf2[gid][k2];
                const U32 ba_hi = sm.dph_bf2[gid][k2 + 4];
                const U32 bb_lo = sm.dph_bf2[8 + gid][k2];
                const U32 bb_hi = sm.dph_bf2[8 + gid][k2 + 4];
                mma_m16n8k16_bf16_gh200(
                    ca[0],
                    ca[1],
                    ca[2],
                    ca[3],
                    wt_reg[ks][0],
                    wt_reg[ks][1],
                    wt_reg[ks][2],
                    wt_reg[ks][3],
                    ba_lo,
                    ba_hi
                );
                mma_m16n8k16_bf16_gh200(
                    cb[0],
                    cb[1],
                    cb[2],
                    cb[3],
                    wt_reg[ks][0],
                    wt_reg[ks][1],
                    wt_reg[ks][2],
                    wt_reg[ks][3],
                    bb_lo,
                    bb_hi
                );
            }
            const int b_row_a = tig * 2;  // 0, 2, 4, 6 (games 0..7)
            const int b_row_b = 8 + b_row_a;  // 8, 10, 12, 14 (games 8..15)
            const int n0 = n_base + gid;
            sm.dh_add[b_row_a][n0] = ca[0];
            sm.dh_add[b_row_a + 1][n0] = ca[1];
            sm.dh_add[b_row_a][n0 + 8] = ca[2];
            sm.dh_add[b_row_a + 1][n0 + 8] = ca[3];
            sm.dh_add[b_row_b][n0] = cb[0];
            sm.dh_add[b_row_b + 1][n0] = cb[1];
            sm.dh_add[b_row_b][n0 + 8] = cb[2];
            sm.dh_add[b_row_b + 1][n0 + 8] = cb[3];
            __syncthreads();

            if (active_a) {
                const float4 da = *reinterpret_cast<const float4*>(&sm.dh_add[g_a][d4]);
                dh_a.x += da.x;
                dh_a.y += da.y;
                dh_a.z += da.z;
                dh_a.w += da.w;
            }
            if (active_b) {
                const float4 db = *reinterpret_cast<const float4*>(&sm.dh_add[g_b][d4]);
                dh_b.x += db.x;
                dh_b.y += db.y;
                dh_b.z += db.z;
                dh_b.w += db.w;
            }
        }
    }

    // Reduce ba0..ba3 across the 8 warps in SMEM (reusing dead sm.dm_seat[0..7][0..3]) so
    // bias_acc holds 1 row per CTA (16x less HBM traffic than per-game bias_acc).
    __syncthreads();
    *reinterpret_cast<float4*>(&sm.dm_seat[warp][0][d4]) = ba0;
    *reinterpret_cast<float4*>(&sm.dm_seat[warp][1][d4]) = ba1;
    *reinterpret_cast<float4*>(&sm.dm_seat[warp][2][d4]) = ba2;
    *reinterpret_cast<float4*>(&sm.dm_seat[warp][3][d4]) = ba3;
    __syncthreads();
    if (warp < 4) {
        float4 s = z4;
#pragma unroll
        for (int w_idx = 0; w_idx < kRecWarps; ++w_idx) {
            const float4 v4 = *reinterpret_cast<const float4*>(&sm.dm_seat[w_idx][warp][d4]);
            s.x += v4.x;
            s.y += v4.y;
            s.z += v4.z;
            s.w += v4.w;
        }
        st_global_f4_gh200(
            ws.bias_acc + (static_cast<Sz>(blockIdx.x) * 4U + static_cast<Sz>(warp)) * kDim + d4,
            s
        );
    }
}

void ensure_event_gru_rec_bwd_smem_gh200(cudaStream_t stream) {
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
    const cudaError_t e_dyn = cudaFuncSetAttribute(
        v72_event_gru_rec_bwd_gh200_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kBwdDynSmemBytes)
    );
    check_cuda(e_dyn, "v72_event_gru_rec_bwd_gh200_smem");
    if (e_dyn == cudaSuccess) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

// Coalesced 4-CTA x 128-thread reduction over CTA-reduced bias_acc[num_rows, 4*kDim] (< 1.5 us).
__global__ void __launch_bounds__(kDim, 4) v72_event_bias_reduce_bwd_gh200_kernel(
    int num_rows,
    const float* __restrict__ bias_acc,
    float* __restrict__ d_gru_bx,
    float* __restrict__ d_gru_bh
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (blk >= 4 || d >= kDim) {
        return;
    }
    float sum = 0.0F;
    for (int r = 0; r < num_rows; ++r) {
        sum += __ldg(bias_acc + (static_cast<Sz>(r) * 4U + static_cast<Sz>(blk)) * kDim + d);
    }
    const int col = blk * kDim + d;
    if (blk < 2) {
        d_gru_bx[col] += sum;
        d_gru_bh[col] += sum;
    } else if (blk == 2) {
        d_gru_bx[col] += sum;
    } else {
        d_gru_bh[2 * kDim + d] += sum;
    }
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

// Vectorized 128-bit (16 floats -> 2x st.global.v4.u32) FP32->BF16 weight & cache_h cast.
__global__ void __launch_bounds__(256, 4) v72_event_bwd_prep_bf16_gh200_kernel(
    EventBwdPrepBf16Args a
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;

    constexpr Sz kW8 = static_cast<Sz>(kDim * k3) >> 3U;  // 6,144 exact (49,152 / 8)
    for (Sz i = idx; i < kW8; i += stride) {
        const float4 wx0 = __ldg(reinterpret_cast<const float4*>(a.gru_wx) + i * 2U);
        const float4 wx1 = __ldg(reinterpret_cast<const float4*>(a.gru_wx) + i * 2U + 1U);
        const float4 wh0 = __ldg(reinterpret_cast<const float4*>(a.gru_wh) + i * 2U);
        const float4 wh1 = __ldg(reinterpret_cast<const float4*>(a.gru_wh) + i * 2U + 1U);
        ptx::st_global_v4_u32(
            reinterpret_cast<uint4*>(a.wx_bf16) + i,
            make_uint4(
                pack_bf16x2_gh200(wx0.x, wx0.y),
                pack_bf16x2_gh200(wx0.z, wx0.w),
                pack_bf16x2_gh200(wx1.x, wx1.y),
                pack_bf16x2_gh200(wx1.z, wx1.w)
            )
        );
        ptx::st_global_v4_u32(
            reinterpret_cast<uint4*>(a.wh_bf16) + i,
            make_uint4(
                pack_bf16x2_gh200(wh0.x, wh0.y),
                pack_bf16x2_gh200(wh0.z, wh0.w),
                pack_bf16x2_gh200(wh1.x, wh1.y),
                pack_bf16x2_gh200(wh1.z, wh1.w)
            )
        );
    }

    const Sz ch16 = a.cache_h_elems >> 4U;
    for (Sz i = idx; i < ch16; i += stride) {
        const float4* src = reinterpret_cast<const float4*>(a.cache_h) + i * 4U;
        const float4 c0 = __ldg(src + 0U);
        const float4 c1 = __ldg(src + 1U);
        const float4 c2 = __ldg(src + 2U);
        const float4 c3 = __ldg(src + 3U);
        uint4* dst = reinterpret_cast<uint4*>(a.cache_h_bf16) + i * 2U;
        ptx::st_global_v4_u32(
            dst + 0U,
            make_uint4(
                pack_bf16x2_gh200(c0.x, c0.y),
                pack_bf16x2_gh200(c0.z, c0.w),
                pack_bf16x2_gh200(c1.x, c1.y),
                pack_bf16x2_gh200(c1.z, c1.w)
            )
        );
        ptx::st_global_v4_u32(
            dst + 1U,
            make_uint4(
                pack_bf16x2_gh200(c2.x, c2.y),
                pack_bf16x2_gh200(c2.z, c2.w),
                pack_bf16x2_gh200(c3.x, c3.y),
                pack_bf16x2_gh200(c3.z, c3.w)
            )
        );
    }
    const Sz rem_start = (ch16 << 2U);
    const Sz ch4 = a.cache_h_elems >> 2U;
    for (Sz i = rem_start + idx; i < ch4; i += stride) {
        const float4 ch = __ldg(reinterpret_cast<const float4*>(a.cache_h) + i);
        reinterpret_cast<uint2*>(a.cache_h_bf16)[i] =
            make_uint2(pack_bf16x2_gh200(ch.x, ch.y), pack_bf16x2_gh200(ch.z, ch.w));
    }
}

constexpr int kConvBwdGroups = 4;  // 4 games/CTA x 64 threads/game (2 ch/thread = float2/U32)
constexpr int kConvBwdThreads = kConvBwdGroups * 64;  // 256 (8 warps)

__device__ __forceinline__ void conv_bwd_add_ddw_gh200(
    float (&s_ddw)[12][2][64],
    int row,
    int gtid,
    float2 v
) noexcept {
    atomicAdd(&s_ddw[row][0][gtid], v.x);
    atomicAdd(&s_ddw[row][1][gtid], v.y);
}

// Persistent vectorized (float2/U32) DWConv1d + Embedding backward with ALL 66 embedding rows
// (including all 38 tile rows!) accumulated in conflict-free SMEM (zero in-loop global atomics!),
// single-MUFU shared-sigmoid SiLU derivative, L1 prefetching, and red.global.v4.f32.add epilogue.
__global__ void __launch_bounds__(kConvBwdThreads, 2) v72_event_conv_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    const Bf16* __restrict__ dc2_bf16,
    const std::int32_t* __restrict__ len_perm
) {
    alignas(16) __shared__ float s_demb[kEventEmbTotalRows][2][64];  // 33,792 B (0 bank conf)
    alignas(16) __shared__ float s_ddw[12][2][64];  // 6,144 B (0 bank conf)
    alignas(16) __shared__ U32 s_ev_pack[8][kMaxLen];  // 3,072 B -> 42.0 KiB total

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int grp = tid >> 6;  // 0..3
    const int gtid = tid & 63;  // 0..63 (2 channels/thread -> d2 = gtid * 2)
    const int d2 = gtid * 2;

    for (int i = tid; i < kEventEmbTotalRows * 128; i += kConvBwdThreads) {
        s_demb[i >> 7][(i >> 6) & 1][i & 63] = 0.0F;
    }
    for (int i = tid; i < 12 * 128; i += kConvBwdThreads) {
        s_ddw[i >> 7][(i >> 6) & 1][i & 63] = 0.0F;
    }
    __syncthreads();

    const float2 dw1_w0 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 0 * kDim + d2));
    const float2 dw1_w1 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 1 * kDim + d2));
    const float2 dw1_w2 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 2 * kDim + d2));
    const float2 dw1_w3 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 3 * kDim + d2));
    const float2 dw1_w4 = __ldg(reinterpret_cast<const float2*>(w.dw1_w + 4 * kDim + d2));
    const float2 dw2_w0 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 0 * kDim + d2));
    const float2 dw2_w1 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 1 * kDim + d2));
    const float2 dw2_w2 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 2 * kDim + d2));
    const float2 dw2_w3 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 3 * kDim + d2));
    const float2 dw2_w4 = __ldg(reinterpret_cast<const float2*>(w.dw2_w + 4 * kDim + d2));

    const float2 z2 = make_float2(0.0F, 0.0F);
    float2 acc_dw1_w0 = z2;
    float2 acc_dw1_w1 = z2;
    float2 acc_dw1_w2 = z2;
    float2 acc_dw1_w3 = z2;
    float2 acc_dw1_w4 = z2;
    float2 acc_dw1_b = z2;
    float2 acc_dw2_w0 = z2;
    float2 acc_dw2_w1 = z2;
    float2 acc_dw2_w2 = z2;
    float2 acc_dw2_w3 = z2;
    float2 acc_dw2_w4 = z2;
    float2 acc_dw2_b = z2;

    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const Sz b_stride = static_cast<Sz>(cfg.batch) * kDim;
    const int slot_stride = static_cast<int>(gridDim.x) * kConvBwdGroups;

    for (int slot = static_cast<int>(blockIdx.x) * kConvBwdGroups + grp; slot < cfg.batch;
         slot += slot_stride) {
        const int b = (len_perm != nullptr) ? __ldg(len_perm + slot) : slot;
        const int len_raw = (g.event_lens != nullptr) ? __ldg(g.event_lens + b) : cfg.max_len;
        const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
        if (len <= 0) {
            continue;
        }
        const Sz ev_base = static_cast<Sz>(b) * ev_stride;
        const Sz bd = static_cast<Sz>(b) * kDim + d2;

        for (int t = lane; t < len; t += 32) {
            s_ev_pack[warp][t] =
                pack_conv_ev_gh200(__ldg(g.events_u32 + ev_base + static_cast<Sz>(t)));
        }
        __syncwarp();

        float2 dp2_0 = z2;
        float2 dp2_1 = z2;
        float2 dp2_2 = z2;
        float2 dp2_3 = z2;
        float2 dp1_0 = z2;
        float2 dp1_1 = z2;
        float2 dp1_2 = z2;
        float2 dp1_3 = z2;

        for (int t = len - 1; t >= 0; --t) {
            const Sz td = static_cast<Sz>(t) * b_stride + bd;
            if (t > 0) {
                const Sz td_p = static_cast<Sz>(t - 1) * b_stride + bd;
                ptx::prefetch_global_l1(g.cache_c2 + td_p);
                ptx::prefetch_global_l1(g.cache_c1 + td_p);
                ptx::prefetch_global_l1(g.cache_x0 + td_p);
                ptx::prefetch_global_l1(dc2_bf16 + td_p);
            }
            const float2 p2 = __ldg(reinterpret_cast<const float2*>(g.cache_c2 + td));
            const float2 p1 = __ldg(reinterpret_cast<const float2*>(g.cache_c1 + td));
            const float2 x0 = __ldg(reinterpret_cast<const float2*>(g.cache_x0 + td));
            const float2 dc2 =
                unpack_bf16x2_gh200(__ldg(reinterpret_cast<const U32*>(dc2_bf16 + td)));

            const float2 s2 = make_float2(fast_sigmoid_gh200(p2.x), fast_sigmoid_gh200(p2.y));
            const float2 dp2 = make_float2(
                dc2.x * fast_dsilu_from_sig_gh200(p2.x, s2.x),
                dc2.y * fast_dsilu_from_sig_gh200(p2.y, s2.y)
            );
            acc_dw2_b.x += dp2.x;
            acc_dw2_b.y += dp2.y;
            const float2 dp2_4 = dp2_3;
            dp2_3 = dp2_2;
            dp2_2 = dp2_1;
            dp2_1 = dp2_0;
            dp2_0 = dp2;

            const float2 s1 = make_float2(fast_sigmoid_gh200(p1.x), fast_sigmoid_gh200(p1.y));
            const float2 c1 = make_float2(p1.x * s1.x, p1.y * s1.y);
            acc_dw2_w4.x = fmaf(c1.x, dp2_0.x, acc_dw2_w4.x);
            acc_dw2_w4.y = fmaf(c1.y, dp2_0.y, acc_dw2_w4.y);
            acc_dw2_w3.x = fmaf(c1.x, dp2_1.x, acc_dw2_w3.x);
            acc_dw2_w3.y = fmaf(c1.y, dp2_1.y, acc_dw2_w3.y);
            acc_dw2_w2.x = fmaf(c1.x, dp2_2.x, acc_dw2_w2.x);
            acc_dw2_w2.y = fmaf(c1.y, dp2_2.y, acc_dw2_w2.y);
            acc_dw2_w1.x = fmaf(c1.x, dp2_3.x, acc_dw2_w1.x);
            acc_dw2_w1.y = fmaf(c1.y, dp2_3.y, acc_dw2_w1.y);
            acc_dw2_w0.x = fmaf(c1.x, dp2_4.x, acc_dw2_w0.x);
            acc_dw2_w0.y = fmaf(c1.y, dp2_4.y, acc_dw2_w0.y);

            const float2 dc1 = make_float2(
                fmaf(
                    dw2_w4.x,
                    dp2_0.x,
                    fmaf(
                        dw2_w3.x,
                        dp2_1.x,
                        fmaf(dw2_w2.x, dp2_2.x, fmaf(dw2_w1.x, dp2_3.x, dw2_w0.x * dp2_4.x))
                    )
                ),
                fmaf(
                    dw2_w4.y,
                    dp2_0.y,
                    fmaf(
                        dw2_w3.y,
                        dp2_1.y,
                        fmaf(dw2_w2.y, dp2_2.y, fmaf(dw2_w1.y, dp2_3.y, dw2_w0.y * dp2_4.y))
                    )
                )
            );
            const float2 dp1 = make_float2(
                dc1.x * fast_dsilu_from_sig_gh200(p1.x, s1.x),
                dc1.y * fast_dsilu_from_sig_gh200(p1.y, s1.y)
            );
            acc_dw1_b.x += dp1.x;
            acc_dw1_b.y += dp1.y;
            const float2 dp1_4 = dp1_3;
            dp1_3 = dp1_2;
            dp1_2 = dp1_1;
            dp1_1 = dp1_0;
            dp1_0 = dp1;

            acc_dw1_w4.x = fmaf(x0.x, dp1_0.x, acc_dw1_w4.x);
            acc_dw1_w4.y = fmaf(x0.y, dp1_0.y, acc_dw1_w4.y);
            acc_dw1_w3.x = fmaf(x0.x, dp1_1.x, acc_dw1_w3.x);
            acc_dw1_w3.y = fmaf(x0.y, dp1_1.y, acc_dw1_w3.y);
            acc_dw1_w2.x = fmaf(x0.x, dp1_2.x, acc_dw1_w2.x);
            acc_dw1_w2.y = fmaf(x0.y, dp1_2.y, acc_dw1_w2.y);
            acc_dw1_w1.x = fmaf(x0.x, dp1_3.x, acc_dw1_w1.x);
            acc_dw1_w1.y = fmaf(x0.y, dp1_3.y, acc_dw1_w1.y);
            acc_dw1_w0.x = fmaf(x0.x, dp1_4.x, acc_dw1_w0.x);
            acc_dw1_w0.y = fmaf(x0.y, dp1_4.y, acc_dw1_w0.y);

            const U32 pk = s_ev_pack[warp][t];
            if (pk != 0U) {
                const float2 dx0 = make_float2(
                    fmaf(
                        dw1_w4.x,
                        dp1_0.x,
                        fmaf(
                            dw1_w3.x,
                            dp1_1.x,
                            fmaf(dw1_w2.x, dp1_2.x, fmaf(dw1_w1.x, dp1_3.x, dw1_w0.x * dp1_4.x))
                        )
                    ),
                    fmaf(
                        dw1_w4.y,
                        dp1_0.y,
                        fmaf(
                            dw1_w3.y,
                            dp1_1.y,
                            fmaf(dw1_w2.y, dp1_2.y, fmaf(dw1_w1.y, dp1_3.y, dw1_w0.y * dp1_4.y))
                        )
                    )
                );
                const int r_seat = kOffSeat + static_cast<int>((pk >> 1U) & 3U);
                const int r_kind = kOffKind + static_cast<int>((pk >> 3U) & 15U);
                const int r_tile = kOffTile + static_cast<int>((pk >> 7U) & 63U);
                const int r_turn = kOffTurn + static_cast<int>((pk >> 13U) & 7U);
                const int r_pr = kOffPostRii + static_cast<int>((pk >> 16U) & 1U);
                const int r_cg = kOffChiGeom + static_cast<int>((pk >> 17U) & 3U);
                atomicAdd(&s_demb[r_seat][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_seat][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_kind][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_kind][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_tile][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_tile][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_turn][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_turn][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_pr][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_pr][1][gtid], dx0.y);
                atomicAdd(&s_demb[r_cg][0][gtid], dx0.x);
                atomicAdd(&s_demb[r_cg][1][gtid], dx0.y);
            }
        }
    }

    conv_bwd_add_ddw_gh200(s_ddw, 0, gtid, acc_dw1_w0);
    conv_bwd_add_ddw_gh200(s_ddw, 1, gtid, acc_dw1_w1);
    conv_bwd_add_ddw_gh200(s_ddw, 2, gtid, acc_dw1_w2);
    conv_bwd_add_ddw_gh200(s_ddw, 3, gtid, acc_dw1_w3);
    conv_bwd_add_ddw_gh200(s_ddw, 4, gtid, acc_dw1_w4);
    conv_bwd_add_ddw_gh200(s_ddw, 5, gtid, acc_dw1_b);
    conv_bwd_add_ddw_gh200(s_ddw, 6, gtid, acc_dw2_w0);
    conv_bwd_add_ddw_gh200(s_ddw, 7, gtid, acc_dw2_w1);
    conv_bwd_add_ddw_gh200(s_ddw, 8, gtid, acc_dw2_w2);
    conv_bwd_add_ddw_gh200(s_ddw, 9, gtid, acc_dw2_w3);
    conv_bwd_add_ddw_gh200(s_ddw, 10, gtid, acc_dw2_w4);
    conv_bwd_add_ddw_gh200(s_ddw, 11, gtid, acc_dw2_b);
    __syncthreads();

    const int d4 = lane * 4;
    const int g0 = lane * 2;
    const int g1 = g0 + 1;
    for (int row = warp; row < kEventEmbTotalRows; row += 8) {
        const float v0 = s_demb[row][0][g0];
        const float v1 = s_demb[row][1][g0];
        const float v2 = s_demb[row][0][g1];
        const float v3 = s_demb[row][1][g1];
        if (v0 != 0.0F || v1 != 0.0F || v2 != 0.0F || v3 != 0.0F) {
            ptx::red_global_add_v4_f32(
                g.d_emb_table + static_cast<Sz>(row) * kDim + d4,
                v0,
                v1,
                v2,
                v3
            );
        }
    }
    for (int row = warp; row < 12; row += 8) {
        const float v0 = s_ddw[row][0][g0];
        const float v1 = s_ddw[row][1][g0];
        const float v2 = s_ddw[row][0][g1];
        const float v3 = s_ddw[row][1][g1];
        if (v0 == 0.0F && v1 == 0.0F && v2 == 0.0F && v3 == 0.0F) {
            continue;
        }
        float* dst = nullptr;
        if (row < 5) {
            dst = g.d_dw1_w + static_cast<Sz>(row) * kDim + d4;
        } else if (row == 5) {
            dst = g.d_dw1_b + d4;
        } else if (row < 11) {
            dst = g.d_dw2_w + static_cast<Sz>(row - 6) * kDim + d4;
        } else {
            dst = g.d_dw2_b + d4;
        }
        ptx::red_global_add_v4_f32(dst, v0, v1, v2, v3);
    }
}

}  // namespace

void launch_v72_event_gru_bwd_gh200(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruGradViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len <= 0 || cfg.max_len > kMaxLen) {
        throw std::invalid_argument(
            "event_gru_bwd_gh200 requires dim=128, conv_k=5, 1<=max_len<=96"
        );
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_bwd_gh200_stream");

    const int m = cfg.batch * cfg.max_len;
    const int m_prev = cfg.batch * (cfg.max_len - 1);
    const Sz bd = static_cast<Sz>(cfg.batch) * kDim;
    const Sz md = static_cast<Sz>(m) * kDim;
    const float alpha = 1.0F;
    const float beta_one = 1.0F;
    const float beta_zero = 0.0F;

    const Bf16* c2_bf16 = reinterpret_cast<const Bf16*>(ws.c2_act);
    Bf16* xg_bf16 = reinterpret_cast<Bf16*>(ws.x_gates);
    Bf16* dph_bf16 = reinterpret_cast<Bf16*>(ws.d_pre_h);
    Bf16* nh_bf16 = reinterpret_cast<Bf16*>(ws.nh_or_dc2);
    Bf16* cache_h_bf16 = nh_bf16 + md;

    ScopedStreamBf16 tmp_w{};
    Bf16* wx_bf16 = nullptr;
    Bf16* wh_bf16 = nullptr;
    if (eg_ws_fits_bf16_weights(cfg)) {
        wx_bf16 = xg_bf16 + 3U * md;
        wh_bf16 = dph_bf16 + 3U * md;
    } else {
        tmp_w.alloc(2U * static_cast<Sz>(kDim * k3), stream);
        wx_bf16 = tmp_w.ptr;
        wh_bf16 = tmp_w.ptr + static_cast<Sz>(kDim * k3);
    }

    const Sz ch_elems =
        (m_prev > 0 && v.cache_h != nullptr) ? (static_cast<Sz>(m_prev) * kDim) : 0U;
    const Sz ch16 = ch_elems >> 4U;
    constexpr Sz kW8 = static_cast<Sz>(kDim * k3) >> 3U;
    const Sz max_work = (ch16 > kW8) ? ch16 : kW8;
    const unsigned int need_b = static_cast<unsigned int>((max_work + 255U) / 256U);
    const unsigned int prep_blocks = (need_b < 528U) ? need_b : 528U;
    v72_event_bwd_prep_bf16_gh200_kernel<<<prep_blocks, 256U, 0U, stream>>>(
        {w.gru_wx, w.gru_wh, v.cache_h, wx_bf16, wh_bf16, cache_h_bf16, ch_elems}
    );
    check_cuda(cudaGetLastError(), "v72_event_bwd_prep_bf16_gh200");

    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                kDim,
                m_prev,
                kDim,
                &alpha,
                wh_bf16 + 2 * kDim,
                CUDA_R_16BF,
                k3,
                cache_h_bf16,
                CUDA_R_16BF,
                kDim,
                &beta_zero,
                nh_bf16 + bd,
                CUDA_R_16BF,
                kDim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_gh200_nh_bf16"
        );
    }

    const std::int32_t* len_perm = maybe_sort_event_lens_gh200(cfg, v.event_lens, ws, stream);

    ensure_event_gru_rec_bwd_smem_gh200(stream);
    const unsigned int rec_blocks =
        static_cast<unsigned int>((cfg.batch + kRecGames - 1) / kRecGames);
    v72_event_gru_rec_bwd_gh200_kernel<<<rec_blocks, kRecThreads, kBwdDynSmemBytes, stream>>>(
        cfg,
        w,
        v,
        ws,
        wh_bf16,
        len_perm
    );
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_bwd_gh200");

    v72_event_bias_reduce_bwd_gh200_kernel<<<4U, kDim, 0U, stream>>>(
        static_cast<int>(rec_blocks),
        ws.bias_acc,
        v.d_gru_bx,
        v.d_gru_bh
    );
    check_cuda(cudaGetLastError(), "v72_event_bias_reduce_bwd_gh200");

    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            k3,
            kDim,
            m,
            &alpha,
            xg_bf16,
            CUDA_R_16BF,
            k3,
            c2_bf16,
            CUDA_R_16BF,
            kDim,
            &beta_one,
            v.d_gru_wx,
            CUDA_R_32F,
            k3,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_gh200_dwx_bf16"
    );
    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                k3,
                kDim,
                m_prev,
                &alpha,
                dph_bf16 + static_cast<Sz>(cfg.batch) * k3,
                CUDA_R_16BF,
                k3,
                cache_h_bf16,
                CUDA_R_16BF,
                kDim,
                &beta_one,
                v.d_gru_wh,
                CUDA_R_32F,
                k3,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_gh200_dwh_bf16"
        );
    }
    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            kDim,
            m,
            k3,
            &alpha,
            wx_bf16,
            CUDA_R_16BF,
            k3,
            xg_bf16,
            CUDA_R_16BF,
            k3,
            &beta_zero,
            nh_bf16,
            CUDA_R_16BF,
            kDim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_gh200_dc2_bf16"
    );

    const unsigned int need_conv_bwd =
        static_cast<unsigned int>((cfg.batch + kConvBwdGroups - 1) / kConvBwdGroups);
    const unsigned int conv_bwd_blocks = (need_conv_bwd < 264U) ? need_conv_bwd : 264U;
    v72_event_conv_bwd_gh200_kernel<<<conv_bwd_blocks, kConvBwdThreads, 0U, stream>>>(
        cfg,
        w,
        v,
        nh_bf16,
        len_perm
    );
    check_cuda(cudaGetLastError(), "v72_event_conv_bwd_gh200");
}

}  // namespace hydra3::v72::gh200
