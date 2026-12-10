#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/kernel_ops.cuh"

namespace hydra3::v71::kernels {

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using sz = std::size_t;

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kEvalThreads = 128;
constexpr int kEvalWarps = kEvalThreads / 32;
constexpr int kGatherThreads = 256;
constexpr int kGatherWarps = kGatherThreads / 32;

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, s);
    }
    return v;
}

__device__ __forceinline__ int wsum_i32(int v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, s);
    }
    return v;
}

__device__ __forceinline__ u32 wscan_u32(u32 v, int lane, int width) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        if (s < width) {
            const u32 p = __shfl_up_sync(kFullMask, v, s);
            if (lane >= s) {
                v += p;
            }
        }
    }
    return v;
}

__device__ __forceinline__ void atomic_max_f64(double* addr, double val) {
    if (val <= 0.0) {
        return;
    }
    auto* ull = reinterpret_cast<unsigned long long*>(addr);
    const auto nv = static_cast<unsigned long long>(__double_as_longlong(val));
    for (unsigned long long ob = *ull; __longlong_as_double(static_cast<long long>(ob)) < val;) {
        const unsigned long long prev = atomicCAS(ull, ob, nv);
        if (prev == ob) {
            break;
        }
        ob = prev;
    }
}

struct Softmax4 {
    float lse;
    float p0;
    float p1;
    float p2;
    float p3;
};

__device__ __forceinline__ Softmax4 softmax4(const float* z) {
    const float m = fmaxf(fmaxf(z[0], z[1]), fmaxf(z[2], z[3]));
    const float e0 = expf(z[0] - m);
    const float e1 = expf(z[1] - m);
    const float e2 = expf(z[2] - m);
    const float e3 = expf(z[3] - m);
    const float se = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    const float inv = 1.0F / se;
    return {m + logf(se), e0 * inv, e1 * inv, e2 * inv, e3 * inv};
}

template <typename T>
__device__ __forceinline__ void copy_n(T* d, const T* s, int i, u32 sd, sz n) {
    if (d != nullptr && s != nullptr) {
        for (sz k = 0U; k < n; ++k) {
            d[static_cast<sz>(i) * n + k] = s[static_cast<sz>(sd) * n + k];
        }
    }
}

template <typename T>
__device__ __forceinline__ void copy_1(T* d, const T* s, int i, u32 sd, T fb) {
    if (d != nullptr) {
        d[i] = (s != nullptr) ? s[sd] : fb;
    }
}

__device__ __forceinline__ void rec_cat(double* r, int b, double ce, double t1, bool gt, bool pr) {
    r[b] = 1.0;
    r[b + 1] = ce;
    r[b + 2] = t1;
    r[b + 3] = (gt && pr) ? 1.0 : 0.0;
    r[b + 4] = (!gt && pr) ? 1.0 : 0.0;
    r[b + 5] = (gt && !pr) ? 1.0 : 0.0;
}

__device__ __forceinline__ void eval_val4_row(const float* z, int cls, double* r) {
    const Softmax4 sm = softmax4(z);
    const auto sq = [](float x) {
        return x * x;
    };
    const float br = sq(sm.p0 - (cls == 0 ? 1.0F : 0.0F)) + sq(sm.p1 - (cls == 1 ? 1.0F : 0.0F)) +
        sq(sm.p2 - (cls == 2 ? 1.0F : 0.0F)) + sq(sm.p3 - (cls == 3 ? 1.0F : 0.0F));
    const float zc = (cls == 0) ? z[0] : (cls == 1 ? z[1] : (cls == 2 ? z[2] : z[3]));
    const int av = (z[0] >= z[1] && z[0] >= z[2] && z[0] >= z[3])
        ? 0
        : ((z[1] >= z[2] && z[1] >= z[3]) ? 1 : ((z[2] >= z[3]) ? 2 : 3));
    r[22] = static_cast<double>(sm.lse - zc);
    r[23] = static_cast<double>(br);
    r[24] = (av == cls) ? 1.0 : 0.0;
    r[25] = static_cast<double>(sm.p0);
    r[26] = static_cast<double>(sm.p1);
    r[27] = static_cast<double>(sm.p2);
    r[28] = static_cast<double>(sm.p3);
}

// 32-slot FP64 accumulator layout (`d_accum_f64[0..31]`):
//  0:decisions 1:trainable 2:ce_sum 3:top1_sum 4:top3_sum 5:ent_sum
//  6:disc_n 7:disc_ce 8:disc_top1 9:disc_top3 10:call_n 11:call_ce
// 12:call_top1 13:call_tp 14:call_fp 15:call_fn 16:rii_n 17:rii_ce
// 18:rii_top1 19:rii_tp 20:rii_fp 21:rii_fn 22:val_ce 23:val_brier
// 24:val_top1 25..28:val_p0..3 29:mean_conf 30:logit_std 31:logit_max_abs (max)
__global__ void __launch_bounds__(
    kEvalThreads,
    4
) v71_bc_eval_metrics_kernel(int batch, int cand_cap, BcV71EvalViews v) {
    __shared__ double sm[kEvalWarps][kBcV71MetricsFloats];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    sm[warp][lane] = 0.0;
    __syncwarp();

    const int b = static_cast<int>(blockIdx.x) * kEvalWarps + warp;
    if (b < batch) {
        const int lc = static_cast<int>(v.legal_cnt[b]);
        const int ch = static_cast<int>(v.chosen[b]);
        const u32 off = v.offsets[b];
        const bool ok = static_cast<u64>(off) + static_cast<u64>(lc) <= static_cast<u64>(cand_cap);
        const bool is_act = (lc > 1 && ch < lc && ok);
        float mx_abs = (!is_act && ok && lc == 1) ? fabsf(v.logits[off]) : 0.0F;
        double ce = 0.0;
        double t1 = 0.0;
        double t3 = 0.0;
        double ent = 0.0;
        double mp = 0.0;
        double zs = 0.0;
        int ck = -1;
        int pk = -1;
        unsigned int cfl = 0U;
        if (is_act) {
            float mx = -INFINITY;
            float sz1 = 0.0F;
            float sz2 = 0.0F;
            float zcl = 0.0F;
            int arg = lc;
            int lpk = -1;
            int ckl = -1;
            for (int k = lane; k < lc; k += 32) {
                const u32 row = off + static_cast<u32>(k);
                const float z = v.logits[row];
                mx_abs = fmaxf(mx_abs, fabsf(z));
                sz1 += z;
                sz2 += z * z;
                const int kd =
                    static_cast<int>(v.desc_i8[static_cast<sz>(row) * kActionWidth + 1U]);
                if (z > mx || (z == mx && k < arg)) {
                    mx = z;
                    arg = k;
                    lpk = kd;
                }
                if (k == ch) {
                    zcl = z;
                    ckl = kd;
                }
                cfl |= (kd >= 1 && kd <= 3) ? 1U : 0U;
                cfl |= (kd >= 4 && kd <= 8) ? 2U : 0U;
                cfl |= (kd == 3) ? 4U : 0U;
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float omx = __shfl_xor_sync(kFullMask, mx, s);
                const int oarg = __shfl_xor_sync(kFullMask, arg, s);
                const int opk = __shfl_xor_sync(kFullMask, lpk, s);
                if (omx > mx || (omx == mx && oarg < arg)) {
                    mx = omx;
                    arg = oarg;
                    lpk = opk;
                }
                mx_abs = fmaxf(mx_abs, __shfl_xor_sync(kFullMask, mx_abs, s));
                sz1 += __shfl_xor_sync(kFullMask, sz1, s);
                sz2 += __shfl_xor_sync(kFullMask, sz2, s);
                cfl |= __shfl_xor_sync(kFullMask, cfl, s);
            }
            const float zc = __shfl_sync(kFullMask, zcl, ch & 31);
            ck = __shfl_sync(kFullMask, ckl, ch & 31);
            pk = lpk;
            float se = 0.0F;
            float sedz = 0.0F;
            int better = 0;
            for (int k = lane; k < lc; k += 32) {
                const float z = v.logits[off + static_cast<u32>(k)];
                const float dz = z - mx;
                const float ex = expf(dz);
                se += ex;
                sedz += (ex > 0.0F) ? (ex * dz) : 0.0F;
                better += (z > zc || (z == zc && k < ch)) ? 1 : 0;
            }
            const float safe_se = fmaxf(wsum(se), 1.0e-30F);
            const float inv_lc = 1.0F / static_cast<float>(lc);
            sedz = wsum(sedz);
            better = wsum_i32(better);
            const float zm = sz1 * inv_lc;
            ce = static_cast<double>((mx + logf(safe_se)) - zc);
            t1 = (better == 0) ? 1.0 : 0.0;
            t3 = (better < 3) ? 1.0 : 0.0;
            ent = static_cast<double>(logf(safe_se) - sedz / safe_se);
            mp = static_cast<double>(1.0F / safe_se);
            zs = static_cast<double>(sqrtf(fmaxf(sz2 * inv_lc - zm * zm, 0.0F)));
        }
        if (lane == 0) {
            double* r = sm[warp];
            r[0] = 1.0;
            r[31] = static_cast<double>(mx_abs);
            if (is_act) {
                r[1] = 1.0;
                r[2] = ce;
                r[3] = t1;
                r[4] = t3;
                r[5] = ent;
                r[29] = mp;
                r[30] = zs;
                if ((cfl & 1U) != 0U) {
                    r[6] = 1.0;
                    r[7] = ce;
                    r[8] = t1;
                    r[9] = t3;
                }
                if ((cfl & 2U) != 0U) {
                    rec_cat(r, 10, ce, t1, ck >= 4 && ck <= 8, pk >= 4 && pk <= 8);
                }
                if ((cfl & 4U) != 0U) {
                    rec_cat(r, 16, ce, t1, ck == 3, pk == 3);
                }
            }
            if (v.value_4c && v.final_rank && v.final_rank[b] < 4U) {
                eval_val4_row(
                    v.value_4c + static_cast<sz>(b) * 4U,
                    static_cast<int>(v.final_rank[b]),
                    r
                );
            }
        }
    }
    __syncthreads();
    if (tid < kBcV71MetricsFloats && v.d_accum_f64 != nullptr) {
        double acc = 0.0;
#pragma unroll
        for (int w = 0; w < kEvalWarps; ++w) {
            acc = (tid == 31) ? fmax(acc, sm[w][31]) : (acc + sm[w][tid]);
        }
        if (tid == 31) {
            atomic_max_f64(&v.d_accum_f64[31], acc);
        } else if (acc != 0.0) {
            atomicAdd(&v.d_accum_f64[tid], acc);
        }
    }
}

__global__ void __launch_bounds__(kGatherThreads, 1) v71_bc_gather_offsets_kernel(
    BcV71GatherConfig cfg,
    BcV71GatherViews v
) {
    __shared__ u32 s_woff[kGatherWarps];
    __shared__ u32 s_ctot;
    __shared__ u32 s_ov;
    __shared__ u32 s_end;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        s_ov = 0U;
        s_end = 0U;
    }
    __syncthreads();

    u32 run = 0U;
    u32 loc_ov = 0U;
    u32 loc_end = 0U;
    for (int base = 0; base < cfg.batch; base += kGatherThreads) {
        const int i = base + tid;
        const bool valid = (i < cfg.batch);
        const u32 sd = valid ? v.row_idx[i] : 0U;
        const u8 lc = (valid && v.src_lc != nullptr) ? v.src_lc[sd] : 0U;
        const u32 scan = wscan_u32(static_cast<u32>(lc), lane, 32);
        if (lane == 31) {
            s_woff[warp] = scan;
        }
        __syncthreads();
        if (warp == 0) {
            const u32 wv = (lane < kGatherWarps) ? s_woff[lane] : 0U;
            const u32 ws = wscan_u32(wv, lane, kGatherWarps);
            if (lane < kGatherWarps) {
                s_woff[lane] = ws - wv;
            }
            if (lane == kGatherWarps - 1) {
                s_ctot = ws;
            }
        }
        __syncthreads();
        const u32 lcu = static_cast<u32>(lc);
        const u32 off = run + s_woff[warp] + (scan - lcu);
        run += s_ctot;
        if (valid) {
            const bool ok =
                (lcu == 0U) || (static_cast<u64>(off) + lcu <= static_cast<u64>(cfg.cand_cap));
            if (v.dst_off != nullptr) {
                v.dst_off[i] = (ok && lcu > 0U) ? off : 0U;
            }
            if (v.dst_lc != nullptr) {
                v.dst_lc[i] = ok ? lc : 0U;
            }
            loc_end = (ok && lcu > 0U && off + lcu > loc_end) ? (off + lcu) : loc_end;
            loc_ov += ok ? 0U : 1U;
            copy_1(v.dst_ch, v.src_ch, i, sd, static_cast<u8>(0U));
            copy_1(v.dst_aw, v.src_aw, i, sd, 1.0F);
            copy_n(v.dst_st4, v.src_st4, i, sd, 4U);
            copy_n(v.dst_b2a, v.src_b2a, i, sd, 3U);
            copy_n(v.dst_b2b, v.src_b2b, i, sd, 3U);
            copy_n(v.dst_b3d, v.src_b3d, i, sd, 1U);
            copy_n(v.dst_b3c, v.src_b3c, i, sd, 1U);
        }
        __syncthreads();
    }
    if (loc_ov > 0U) {
        atomicAdd(&s_ov, loc_ov);
    }
    if (loc_end > 0U) {
        atomicMax(&s_end, loc_end);
    }
    __syncthreads();
    if (tid == 0) {
        if (v.dst_total_cands != nullptr) {
            *v.dst_total_cands = s_end;
        }
        if (v.dst_overflow_cnt != nullptr && s_ov > 0U) {
            atomicAdd(v.dst_overflow_cnt, s_ov);
        }
    }
}

__global__ void __launch_bounds__(kGatherThreads, 4) v71_bc_gather_payload_kernel(
    BcV71GatherConfig cfg,
    BcV71GatherViews v
) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const u32 sd = v.row_idx[i];
    if (v.src_tok != nullptr && v.dst_tok_f32 != nullptr && cfg.token_elems > 0) {
        const auto te = static_cast<sz>(cfg.token_elems);
        const u16* st = v.src_tok + static_cast<sz>(sd) * te;
        float* dt = v.dst_tok_f32 + static_cast<sz>(i) * te;
        for (int k = tid; k < cfg.token_elems; k += kGatherThreads) {
            dt[k] = __bfloat162float(__ushort_as_bfloat16(st[k]));
        }
    }
    if (v.src_desc != nullptr && v.dst_desc != nullptr && v.src_off != nullptr &&
        v.dst_off != nullptr && v.dst_lc != nullptr) {
        const int bytes = static_cast<int>(v.dst_lc[i]) * kActionWidth;
        const sz so = static_cast<sz>(v.src_off[sd]) * kActionWidth;
        const sz d_o = static_cast<sz>(v.dst_off[i]) * kActionWidth;
        for (int k = tid; k < bytes; k += kGatherThreads) {
            v.dst_desc[d_o + static_cast<sz>(k)] = v.src_desc[so + static_cast<sz>(k)];
        }
    }
    if (v.src_b1 != nullptr && v.dst_b1 != nullptr && tid < kTileFaces) {
        const auto t = static_cast<sz>(tid);
        v.dst_b1[static_cast<sz>(i) * kTileFaces + t] =
            v.src_b1[static_cast<sz>(sd) * kTileFaces + t];
    }
}

}  // namespace

void launch_v71_bc_eval_metrics(int batch, int cand_cap, const BcV71EvalViews& v, cudaStream_t s) {
    if (batch <= 0 || cand_cap <= 0 || v.logits == nullptr || v.desc_i8 == nullptr ||
        v.offsets == nullptr || v.legal_cnt == nullptr || v.chosen == nullptr ||
        v.d_accum_f64 == nullptr) {
        return;
    }
    const auto grid = static_cast<unsigned int>((batch + kEvalWarps - 1) / kEvalWarps);
    v71_bc_eval_metrics_kernel<<<grid, kEvalThreads, 0U, s>>>(batch, cand_cap, v);
}

namespace common_impl {

void launch_v71_bc_gather_offsets_common(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || v.row_idx == nullptr) {
        if (v.dst_total_cands != nullptr) {
            (void)cudaMemsetAsync(v.dst_total_cands, 0, sizeof(u32), s);
        }
        return;
    }
    v71_bc_gather_offsets_kernel<<<1U, kGatherThreads, 0U, s>>>(cfg, v);
}

void launch_v71_bc_gather_minibatch_common(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& v,
    cudaStream_t s
) {
    launch_v71_bc_gather_offsets_common(cfg, v, s);
    if (cfg.batch <= 0 || v.row_idx == nullptr) {
        return;
    }
    const auto grid = static_cast<unsigned int>(cfg.batch);
    v71_bc_gather_payload_kernel<<<grid, kGatherThreads, 0U, s>>>(cfg, v);
}

}  // namespace common_impl

namespace {

__global__ void v71_stage_priv_leaves_kernel(V71StagePrivLeavesViews v) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= v.n_ready) {
        return;
    }
    const int r = v.src_r[idx];
    const int sl = v.src_sl[idx];
    const auto dst_i = static_cast<std::size_t>(v.dst_offset + idx);
    const auto tf = static_cast<std::size_t>(v.tok_floats);
    const auto pd = static_cast<std::size_t>(v.priv_dim);
    const float* st = v.src_tok + static_cast<std::size_t>(r) * tf;
    float* dt = v.dst_tok + dst_i * tf;
    for (int i = static_cast<int>(threadIdx.x); i < v.tok_floats;
         i += static_cast<int>(blockDim.x)) {
        dt[i] = st[i];
    }
    const float* sp = v.src_priv + static_cast<std::size_t>(sl) * pd;
    float* dp = v.dst_priv + dst_i * pd;
    for (int i = static_cast<int>(threadIdx.x); i < v.priv_dim; i += static_cast<int>(blockDim.x)) {
        dp[i] = sp[i];
    }
}

}  // namespace

void launch_v71_stage_priv_leaves(const V71StagePrivLeavesViews& views, cudaStream_t stream) {
    if (views.n_ready <= 0 || views.src_r == nullptr || views.src_sl == nullptr) {
        return;
    }
    v71_stage_priv_leaves_kernel<<<static_cast<unsigned int>(views.n_ready), 256U, 0U, stream>>>(
        views
    );
}

}  // namespace hydra3::v71::kernels
