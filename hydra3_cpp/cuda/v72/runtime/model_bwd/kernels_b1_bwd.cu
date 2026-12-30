#include "bwd_kernel_decls.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(256, 4) v72_b1_active_scale_kernel(
    const float* __restrict__ row_sums_4,
    int batch,
    float b1_weight,
    float* __restrict__ out2
) {
    const int tid = static_cast<int>(threadIdx.x);
    int local_active = 0;
    for (int b = tid; b < batch; b += 256) {
        const float* rs = row_sums_4 + static_cast<Sz>(b) * 4U;
        if (rs[0] + rs[1] + rs[2] + rs[3] > 0.0F) {
            ++local_active;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_active += __shfl_down_sync(0xFFFFFFFFU, local_active, off);
    }
    __shared__ int s_act[8];
    if ((tid & 31) == 0) {
        s_act[tid >> 5] = local_active;
    }
    __syncthreads();
    if (tid == 0) {
        const int active =
            s_act[0] + s_act[1] + s_act[2] + s_act[3] + s_act[4] + s_act[5] + s_act[6] + s_act[7];
        if (active > 0) {
            const float inv_act = 1.0F / static_cast<float>(active);
            out2[0] = b1_weight * inv_act;
            out2[1] = static_cast<float>(batch) * inv_act;
        } else {
            out2[0] = 0.0F;
            out2[1] = 0.0F;
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_b1_kl_loss_kernel(
    const float* __restrict__ probs,
    const float* __restrict__ targets,
    const float* __restrict__ row_sums_4,
    float* __restrict__ d_loss_out,
    float loss_scale,
    Sz total_elems,
    const float* __restrict__ loss_scale_dev_opt
) {
    const float eff_scale = (loss_scale_dev_opt != nullptr) ? loss_scale_dev_opt[0] : loss_scale;
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    float val = 0.0F;
    if (idx < total_elems && eff_scale > 0.0F) {
        const float t = targets[idx];
        if (t > 0.0F) {
            const Sz b = idx / 148U;
            const float n_unseen = fmaxf(
                row_sums_4[b * 4U + 0U] + row_sums_4[b * 4U + 1U] + row_sums_4[b * 4U + 2U] +
                    row_sums_4[b * 4U + 3U],
                1.0F
            );
            const float p = fmaxf(probs[idx], 1.0e-7F);
            val = t * (logf(t) - logf(p)) * (eff_scale / n_unseen);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, off);
    }
    __shared__ float s_red[8];
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = val;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        if (tot != 0.0F) {
            atomicAdd(d_loss_out, tot);
        }
    }
}

__global__ void __launch_bounds__(128, 6) v72_b1_bilinear_bwd_kernel(
    const float* d_logits,  // [B, 4, 37]
    const float* seat_p,  // [B, 4, 128]
    const float* tile_p,  // [B, 37, 128]
    float* d_seat_p,  // [B, 4, 128]
    float* d_tile_p,  // [B, 37, 128]
    float* d_b1_bias_io,  // [4, 37]
    int batch,
    const float* b1_rescale_dev_opt
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int r = static_cast<int>(threadIdx.x);  // 0..127
    constexpr int kR = kV72BeliefRank;
    const float b1_mult = (b1_rescale_dev_opt != nullptr) ? b1_rescale_dev_opt[0] : 1.0F;
    const float scale = rsqrtf(static_cast<float>(kR)) * b1_mult;
    const float* dl = d_logits + static_cast<Sz>(b) * 148U;
    const float* sp = seat_p + static_cast<Sz>(b) * 4U * kR;
    const float* tp = tile_p + static_cast<Sz>(b) * 37U * kR;
    float* dsp = d_seat_p + static_cast<Sz>(b) * 4U * kR;
    float* dtp = d_tile_p + static_cast<Sz>(b) * 37U * kR;

    for (int z = 0; z < 4; ++z) {
        float acc = 0.0F;
        for (int f = 0; f < 37; ++f) {
            acc += dl[z * 37 + f] * tp[f * kR + r];
        }
        dsp[z * kR + r] = acc * scale;
    }
    for (int f = 0; f < 37; ++f) {
        float acc = 0.0F;
        for (int z = 0; z < 4; ++z) {
            acc += dl[z * 37 + f] * sp[z * kR + r];
        }
        dtp[f * kR + r] = acc * scale;
    }
    for (int zf = r; zf < 148; zf += 128) {
        atomicAdd(d_b1_bias_io + zf, dl[zf] * b1_mult);
    }
}

__global__ void __launch_bounds__(256, 4) v72_b1_unpack_dtiles37_kernel(
    const float* dt37,  // [B, 37, 128]
    float* dt34,  // [B, 34, 128]
    float* dt3,  // [3, B, 128]
    int batch
) {
    const Sz bu = static_cast<Sz>(batch);
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = bu * 37U * kV72BeliefRank;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / kV72BeliefRank;
    const Sz c = idx - row * kV72BeliefRank;
    const Sz b = row / 37U;
    const Sz f = row - b * 37U;
    if (f < 34U) {
        dt34[(b * 34U + f) * kV72BeliefRank + c] = dt37[idx];
    } else {
        dt3[((f - 34U) * bu + b) * kV72BeliefRank + c] = dt37[idx];
    }
}

__global__ void __launch_bounds__(256, 4) v72_b1_scatter_tokens_kernel(
    const Bf16* d_zones,  // [B, 4, W] -> slots 35,36,37,38
    const Bf16* d_red5,  // [3, B, W] -> slots 4,13,22
    float* d_encoded_f32,
    int batch,
    int width
) {
    const Sz w = static_cast<Sz>(width);
    const Sz bu = static_cast<Sz>(batch);
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = bu * 7U * w;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / w;
    const Sz col = idx - row * w;
    const Sz b = row / 7U;
    const int slot = static_cast<int>(row - b * 7U);
    if (slot < 4) {
        const int tok = 35 + slot;
        d_encoded_f32[(b * 39U + static_cast<Sz>(tok)) * w + col] +=
            __bfloat162float(d_zones[(b * 4U + static_cast<Sz>(slot)) * w + col]);
    } else {
        const Sz rslot = static_cast<Sz>(slot - 4);
        const Sz red_face = 4U + 9U * rslot;
        d_encoded_f32[(b * 39U + red_face) * w + col] +=
            __bfloat162float(d_red5[(rslot * bu + b) * w + col]);
    }
}

// Re-gather B1 zone [B, 4, W] and red5 [3, B, W] input tokens for dW
__global__ void __launch_bounds__(256, 4) v72_b1_regather_tokens_kernel(
    const Bf16* encoded,
    Bf16* zones_out,
    Bf16* red5_out,
    int batch,
    int width
) {
    const Sz w = static_cast<Sz>(width);
    const Sz bu = static_cast<Sz>(batch);
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = bu * 7U * w;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / w;
    const Sz col = idx - row * w;
    const Sz b = row / 7U;
    const int slot = static_cast<int>(row - b * 7U);
    if (slot < 4) {
        zones_out[(b * 4U + static_cast<Sz>(slot)) * w + col] =
            encoded[(b * 39U + static_cast<Sz>(35 + slot)) * w + col];
    } else {
        const Sz rslot = static_cast<Sz>(slot - 4);
        const Sz red_face = 4U + 9U * rslot;
        red5_out[(rslot * bu + b) * w + col] = encoded[(b * 39U + red_face) * w + col];
    }
}

__global__ void __launch_bounds__(128, 6) v72_b1_bilinear_bwd_fused_bf16_kernel(
    B1BilinearBwdFusedArgs a
) {
    static_assert(
        kV72BeliefRank == 128,
        "v72_b1_bilinear_bwd_fused_bf16_kernel requires kV72BeliefRank == 128"
    );
    __shared__ float s_dl[148];
    __shared__ float s_dbias[148];

    const int r = static_cast<int>(threadIdx.x);  // 0..127
    constexpr int kR = kV72BeliefRank;
    const float b1_mult = (a.b1_rescale_dev_opt != nullptr) ? a.b1_rescale_dev_opt[0] : 1.0F;
    const float scale = rsqrtf(static_cast<float>(kR)) * b1_mult;
    const Sz batch_u = static_cast<Sz>(a.batch);

    for (int zf = r; zf < 148; zf += 128) {
        s_dbias[zf] = 0.0F;
    }

    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < a.batch; b += stride_b) {
        const Sz bu = static_cast<Sz>(b);
        const float* dl = a.d_logits + bu * 148U;
        for (int zf = r; zf < 148; zf += 128) {
            const float v = __ldg(dl + zf);
            s_dl[zf] = v;
            s_dbias[zf] += v * b1_mult;
        }
        __syncthreads();

        const float* sp = a.seat_p + bu * 4U * kR + r;
        const float sp0 = __ldg(sp);
        const float sp1 = __ldg(sp + kR);
        const float sp2 = __ldg(sp + 2 * kR);
        const float sp3 = __ldg(sp + 3 * kR);
        const float* tp = a.tile_p + bu * 37U * kR + r;

        float dsp0 = 0.0F;
        float dsp1 = 0.0F;
        float dsp2 = 0.0F;
        float dsp3 = 0.0F;
        for (int f = 0; f < 37; ++f) {
            const float tpf = __ldg(tp + f * kR);
            const float l0 = s_dl[f];
            const float l1 = s_dl[37 + f];
            const float l2 = s_dl[74 + f];
            const float l3 = s_dl[111 + f];
            dsp0 = fmaf(l0, tpf, dsp0);
            dsp1 = fmaf(l1, tpf, dsp1);
            dsp2 = fmaf(l2, tpf, dsp2);
            dsp3 = fmaf(l3, tpf, dsp3);
            const float dtf = fmaf(l0, sp0, fmaf(l1, sp1, fmaf(l2, sp2, l3 * sp3))) * scale;
            const Bf16 dtb = __float2bfloat16_rn(dtf);
            if (f < 34) {
                a.dt34_bf16_out[(bu * 34U + static_cast<Sz>(f)) * kR + r] = dtb;
            } else {
                a.dt3_bf16_out[(static_cast<Sz>(f - 34) * batch_u + bu) * kR + r] = dtb;
            }
        }
        Bf16* dsb = a.d_seat_bf16_out + bu * 4U * kR + r;
        dsb[0] = __float2bfloat16_rn(dsp0 * scale);
        dsb[kR] = __float2bfloat16_rn(dsp1 * scale);
        dsb[2 * kR] = __float2bfloat16_rn(dsp2 * scale);
        dsb[3 * kR] = __float2bfloat16_rn(dsp3 * scale);
        __syncthreads();
    }

    if (a.d_b1_bias_io != nullptr) {
        for (int zf = r; zf < 148; zf += 128) {
            const float v = s_dbias[zf];
            if (v != 0.0F) {
                atomicAdd(a.d_b1_bias_io + zf, v);
            }
        }
    }
}

// GH200-isolated vectorized 128-bit uint4 B1 token regather (W % 8 == 0, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_b1_regather_tokens_vec8_kernel(
    const Bf16* __restrict__ encoded,
    Bf16* __restrict__ zones_out,
    Bf16* __restrict__ red5_out,
    int batch,
    int width
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int w8 = width >> 3;
    const int tid = static_cast<int>(threadIdx.x);
    const Sz bu = static_cast<Sz>(batch);
    const Sz bs = static_cast<Sz>(b);
    const Sz wu = static_cast<Sz>(width);
    for (int i = tid; i < 7 * w8; i += 256) {
        const int slot = i / w8;
        const int c8 = i - slot * w8;
        if (slot < 4) {
            reinterpret_cast<uint4*>(zones_out + (bs * 4U + static_cast<Sz>(slot)) * wu)[c8] =
                __ldg(
                    reinterpret_cast<const uint4*>(
                        encoded + (bs * 39U + static_cast<Sz>(35 + slot)) * wu
                    ) +
                    c8
                );
        } else {
            const Sz rslot = static_cast<Sz>(slot - 4);
            const Sz red_face = 4U + 9U * rslot;
            reinterpret_cast<uint4*>(red5_out + (rslot * bu + bs) * wu)[c8] =
                __ldg(reinterpret_cast<const uint4*>(encoded + (bs * 39U + red_face) * wu) + c8);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_b1_scatter_all_gh200_kernel(B1ScatterAllArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.batch) {
        return;
    }
    const int vecs = a.width >> 3;
    const int local_v = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    const int t = (vecs == 32) ? (local_v >> 5) : (local_v / vecs);
    if (t >= kV72SeqLen || t == 34) {
        return;
    }
    const int c8 = (vecs == 32) ? (local_v & 31) : (local_v - t * vecs);
    const int col = c8 * 8;
    const Sz bu = static_cast<Sz>(a.batch);
    const Sz bs = static_cast<Sz>(b);
    const Sz wu = static_cast<Sz>(a.width);

    const Bf16* src = (t < 34) ? (a.d_tiles + (bs * 34U + static_cast<Sz>(t)) * wu + col)
                               : (a.d_zones + (bs * 4U + static_cast<Sz>(t - 35)) * wu + col);
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(src));
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));

    if (t == 4 || t == 13 || t == 22) {
        const Sz rslot = (t == 4) ? 0U : ((t == 13) ? 1U : 2U);
        const uint4 ur =
            __ldg(reinterpret_cast<const uint4*>(a.d_red5 + (rslot * bu + bs) * wu + col));
        const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.x));
        const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.y));
        const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.z));
        const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.w));
        f0.x += r0.x;
        f0.y += r0.y;
        f1.x += r1.x;
        f1.y += r1.y;
        f2.x += r2.x;
        f2.y += r2.y;
        f3.x += r3.x;
        f3.y += r3.y;
    }

    float* dst = a.d_encoded_f32_io + (bs * 39U + static_cast<Sz>(t)) * wu + col;
    float4 lo = *reinterpret_cast<const float4*>(dst);
    float4 hi = *reinterpret_cast<const float4*>(dst + 4);
    lo.x += f0.x;
    lo.y += f0.y;
    lo.z += f1.x;
    lo.w += f1.y;
    hi.x += f2.x;
    hi.y += f2.y;
    hi.z += f3.x;
    hi.w += f3.y;
    *reinterpret_cast<float4*>(dst) = lo;
    *reinterpret_cast<float4*>(dst + 4) = hi;
}

}  // namespace hydra3::v72
