#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_block_ops.hpp"
#include "v72_block_ops_detail.cuh"

namespace hydra3::v72 {
using namespace block_ops_detail;

// Vectorized 16B (8xBF16) zero-modulo 2D Stem Fuse Add (for width % 8 == 0).
__global__ void __launch_bounds__(256, 4) v72_stem_fuse_add_vec8_kernel(
    StemFuseV72Config cfg,
    StemFuseV72Views v
) {
    const std::size_t seq_w8 =
        static_cast<std::size_t>(cfg.seq_len) * static_cast<std::size_t>(cfg.width >> 3);
    const std::size_t c8 =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    if (c8 >= seq_w8) {
        return;
    }
    const auto* rl8 = reinterpret_cast<const uint4*>(v.role_emb);
    const uint4 r = rl8[c8];
    const auto* sp8 = reinterpret_cast<const uint4*>(v.spatial_proj);
    const auto* ev8 = reinterpret_cast<const uint4*>(v.event_proj);
    auto* out8 = reinterpret_cast<uint4*>(v.out);
    for (int b = static_cast<int>(blockIdx.y); b < cfg.batch; b += static_cast<int>(gridDim.y)) {
        const std::size_t idx = static_cast<std::size_t>(b) * seq_w8 + c8;
        const uint4 s = sp8[idx];
        if (ev8 != nullptr) {
            const uint4 e = ev8[idx];
            out8[idx] = make_uint4(
                add3_bf16(s.x, r.x, e.x),
                add3_bf16(s.y, r.y, e.y),
                add3_bf16(s.z, r.z, e.z),
                add3_bf16(s.w, r.w, e.w)
            );
        } else {
            out8[idx] = make_uint4(
                add2_bf16(s.x, r.x),
                add2_bf16(s.y, r.y),
                add2_bf16(s.z, r.z),
                add2_bf16(s.w, r.w)
            );
        }
    }
}

__global__ void __launch_bounds__(kBlkThreads, 4) v72_stem_fuse_add_kernel(
    StemFuseV72Config cfg,
    StemFuseV72Views v
) {
    const std::size_t w2 = static_cast<std::size_t>(cfg.width >> 1);
    const std::size_t seq_w2 = static_cast<std::size_t>(cfg.seq_len) * w2;
    const std::size_t total2 = static_cast<std::size_t>(cfg.batch) * seq_w2;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * kBlkThreads + static_cast<std::size_t>(threadIdx.x);
    if (idx >= total2) {
        return;
    }
    const std::size_t tw2 = idx % seq_w2;
    const auto* sp2 = reinterpret_cast<const __nv_bfloat162*>(v.spatial_proj);
    const auto* rl2 = reinterpret_cast<const __nv_bfloat162*>(v.role_emb);
    auto* out2 = reinterpret_cast<__nv_bfloat162*>(v.out);

    float2 acc = __bfloat1622float2(sp2[idx]);
    const float2 r = __bfloat1622float2(rl2[tw2]);
    acc.x += r.x;
    acc.y += r.y;
    if (v.event_proj != nullptr) {
        const auto* ev2 = reinterpret_cast<const __nv_bfloat162*>(v.event_proj);
        const float2 e = __bfloat1622float2(ev2[idx]);
        acc.x += e.x;
        acc.y += e.y;
    }
    out2[idx] = __floats2bfloat162_rn(acc.x, acc.y);
}

// Exact Soft-KL distillation loss + analytical gradient over ragged legal actions (1 warp/decision).
__global__ void __launch_bounds__(kBlkThreads, 4) v72_distill_kl_loss_bwd_kernel(
    DistillKlV72Config cfg,
    DistillKlV72Views v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= cfg.batch) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(v.offsets[b]);
    const float inv_t = 1.0F / cfg.temperature;

    float max_t = -1.0e30F;
    float max_s = -1.0e30F;
    for (int a = lane; a < lc; a += 32) {
        max_t = fmaxf(max_t, v.teacher_logits[off + static_cast<std::size_t>(a)] * inv_t);
        max_s = fmaxf(max_s, v.student_logits[off + static_cast<std::size_t>(a)] * inv_t);
    }
    max_t = warp_max(max_t);
    max_s = warp_max(max_s);

    float sum_t = 0.0F;
    float sum_s = 0.0F;
    for (int a = lane; a < lc; a += 32) {
        sum_t += __expf(v.teacher_logits[off + static_cast<std::size_t>(a)] * inv_t - max_t);
        sum_s += __expf(v.student_logits[off + static_cast<std::size_t>(a)] * inv_t - max_s);
    }
    sum_t = warp_sum(sum_t);
    sum_s = warp_sum(sum_s);
    const float lse_t = max_t + logf(fmaxf(sum_t, 1.0e-30F));
    const float lse_s = max_s + logf(fmaxf(sum_s, 1.0e-30F));

    float kl_loc = 0.0F;
    int best_t_a = -1;
    float best_t_v = -1.0e30F;
    int best_s_a = -1;
    float best_s_v = -1.0e30F;

    const float grad_mult = cfg.loss_scale * cfg.temperature;
    for (int a = lane; a < lc; a += 32) {
        const float zt = v.teacher_logits[off + static_cast<std::size_t>(a)];
        const float zs = v.student_logits[off + static_cast<std::size_t>(a)];
        if (zt > best_t_v) {
            best_t_v = zt;
            best_t_a = a;
        }
        if (zs > best_s_v) {
            best_s_v = zs;
            best_s_a = a;
        }
        const float lpt = zt * inv_t - lse_t;
        const float lps = zs * inv_t - lse_s;
        const float pt = __expf(lpt);
        const float ps = __expf(lps);
        v.d_student_logits[off + static_cast<std::size_t>(a)] = grad_mult * (ps - pt);
        kl_loc += pt * (lpt - lps);
    }

    if (v.d_metrics_out != nullptr) {
        const float kl_sum = warp_sum(kl_loc) * (cfg.temperature * cfg.temperature);
        // Warp argmax for top-1 agreement telemetry.
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ot_v = __shfl_xor_sync(kFullMask, best_t_v, s);
            const int ot_a = __shfl_xor_sync(kFullMask, best_t_a, s);
            if (ot_v > best_t_v || (ot_v == best_t_v && ot_a < best_t_a)) {
                best_t_v = ot_v;
                best_t_a = ot_a;
            }
            const float os_v = __shfl_xor_sync(kFullMask, best_s_v, s);
            const int os_a = __shfl_xor_sync(kFullMask, best_s_a, s);
            if (os_v > best_s_v || (os_v == best_s_v && os_a < best_s_a)) {
                best_s_v = os_v;
                best_s_a = os_a;
            }
        }
        if (lane == 0) {
            atomicAdd(&v.d_metrics_out[0], kl_sum * cfg.loss_scale);
            if (best_t_a == best_s_a && best_t_a >= 0) {
                atomicAdd(&v.d_metrics_out[1], 1.0F);
            }
        }
    }
}

}  // namespace hydra3::v72
