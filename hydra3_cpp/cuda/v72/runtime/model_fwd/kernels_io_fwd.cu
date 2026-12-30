#include "fwd_common_detail.cuh"

namespace hydra3::v72 {

__device__ __forceinline__ std::uint32_t bias_silu_pair(
    std::uint32_t px,
    std::uint32_t pb,
    std::uint32_t pr,
    bool has_res,
    std::uint32_t& pre_out
) noexcept {
    const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&px));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pb));
    float v0 = x.x + b.x;
    float v1 = x.y + b.y;
    if (has_res) {
        const float2 r = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pr));
        v0 += r.x;
        v1 += r.y;
    }
    const __nv_bfloat162 pre = __floats2bfloat162_rn(v0, v1);
    pre_out = *reinterpret_cast<const std::uint32_t*>(&pre);
    const float a0 = v0 * __frcp_rn(1.0F + __expf(-v0));
    const float a1 = v1 * __frcp_rn(1.0F + __expf(-v1));
    const __nv_bfloat162 act = __floats2bfloat162_rn(a0, a1);
    return *reinterpret_cast<const std::uint32_t*>(&act);
}

// Zero-dead-warp W == 256 SiLU + bias (+ optional residual): 4 warps/CTA = 4 rows/CTA,
// 32 lanes x 8 BF16 (uint4) = 256 exact -> 100% active lanes, 0% dead warps, STACK: 0.
__global__ void __launch_bounds__(128, 8) v72_add_bias_silu_bf16_w256_kernel(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(bias) + lane);
    const bool has_res = (res_opt != nullptr);
    const bool want_pre = (pre_out != nullptr);
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < rows; r += row_stride) {
        const Sz off = static_cast<Sz>(r) * 256U;
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + off) + lane);
        const uint4 rv =
            has_res ? __ldg(reinterpret_cast<const uint4*>(res_opt + off) + lane) : uint4{};
        uint4 pv{};
        const uint4 av = make_uint4(
            bias_silu_pair(xv.x, bv.x, rv.x, has_res, pv.x),
            bias_silu_pair(xv.y, bv.y, rv.y, has_res, pv.y),
            bias_silu_pair(xv.z, bv.z, rv.z, has_res, pv.z),
            bias_silu_pair(xv.w, bv.w, rv.w, has_res, pv.w)
        );
        if (want_pre) {
            reinterpret_cast<uint4*>(pre_out + off)[lane] = pv;
        }
        reinterpret_cast<uint4*>(act_out + off)[lane] = av;
    }
}

__global__ void __launch_bounds__(128, 8) v72_add_bias_silu_bf16_vec8_kernel(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows,
    int cols
) {
    const int c8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int cols8 = cols >> 3;
    if (c8 >= cols8) {
        return;
    }
    const uint4 bv = reinterpret_cast<const uint4*>(bias)[c8];
    const bool has_res = (res_opt != nullptr);
    const bool want_pre = (pre_out != nullptr);
    const Sz cs = static_cast<Sz>(cols);
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        const Sz off = static_cast<Sz>(r) * cs;
        const uint4 xv = reinterpret_cast<const uint4*>(x + off)[c8];
        const uint4 rv = has_res ? reinterpret_cast<const uint4*>(res_opt + off)[c8] : uint4{};
        uint4 pv{};
        const uint4 av = make_uint4(
            bias_silu_pair(xv.x, bv.x, rv.x, has_res, pv.x),
            bias_silu_pair(xv.y, bv.y, rv.y, has_res, pv.y),
            bias_silu_pair(xv.z, bv.z, rv.z, has_res, pv.z),
            bias_silu_pair(xv.w, bv.w, rv.w, has_res, pv.w)
        );
        if (want_pre) {
            reinterpret_cast<uint4*>(pre_out + off)[c8] = pv;
        }
        reinterpret_cast<uint4*>(act_out + off)[c8] = av;
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_extract_hero_seat_bf16_kernel(const Bf16* seats, Bf16* hero_out, int batch, int width) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz b = g / static_cast<Sz>(w8);
    const int c8 = static_cast<int>(g - b * static_cast<Sz>(w8));
    const Sz wu = static_cast<Sz>(width);
    reinterpret_cast<uint4*>(hero_out + b * wu)[c8] =
        __ldg(reinterpret_cast<const uint4*>(seats + b * 4U * wu) + c8);
}

// Extracts 3 opponent seats [B, 3, W] from seats [B, 4, W] (slots 1..3) via 128-bit uint4 copies.
__global__ void __launch_bounds__(
    256,
    4
) v72_extract_opp_seats_bf16_kernel(const Bf16* seats, Bf16* opp_out, int batch, int width) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 3U * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz row = g / static_cast<Sz>(w8);
    const int c8 = static_cast<int>(g - row * static_cast<Sz>(w8));
    const Sz b = row / 3U;
    const Sz opp = row - b * 3U;
    const Sz wu = static_cast<Sz>(width);
    reinterpret_cast<uint4*>(opp_out + row * wu)[c8] =
        __ldg(reinterpret_cast<const uint4*>(seats + (b * 4U + 1U + opp) * wu) + c8);
}

// M4b CandDirect: adds FP32 uncapped w_cand_direct[kind, :] . cand_feat into logits_raw
// BEFORE softcap (exact parity with model.py:_cand_direct_delta, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_cand_direct_add_softcap_fwd_kernel(
    CandDirectFwdArgs a
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= a.total_cands) {
        return;
    }
    const int kr = static_cast<int>(a.desc_i8[static_cast<Sz>(c) * kV72ActionDescWidth + 1U]);
    const int kind = (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
    const float* wrow = a.w_cand_direct_f32 + static_cast<Sz>(kind) * kV73CandFeatCols;
    const Bf16* cf = a.cand_feat_bf16 + static_cast<Sz>(c) * kV73CandFeatCols;
    float delta = 0.0F;
#pragma unroll
    for (int j = 0; j < kV73CandFeatCols; ++j) {
        delta = fmaf(__ldg(wrow + j), __bfloat162float(cf[j]), delta);
    }
    const float raw = a.logits_raw_io[c] + delta;
    a.logits_raw_io[c] = raw;
    a.logits_out[c] = (a.softcap > 0.0F) ? (a.softcap * tanhf(raw / a.softcap)) : raw;
}

__global__ void __launch_bounds__(
    256,
    4
) v72_relu_bf16_fwd_kernel(const Bf16* __restrict__ x, Bf16* __restrict__ out, Sz numel) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (idx >= numel) {
        return;
    }
    const float v = __bfloat162float(x[idx]);
    out[idx] = __float2bfloat16((v > 0.0F) ? v : 0.0F);
}

__global__ void __launch_bounds__(
    256,
    4
) v72_add_bias_f32_kernel(float* y, const float* bias, int rows, int cols) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(rows) * static_cast<Sz>(cols);
    if (idx >= total) {
        return;
    }
    y[idx] += bias[idx % static_cast<Sz>(cols)];
}

__global__ void __launch_bounds__(256, 4) v72_add_loop_emb_bf16_kernel(
    const Bf16* src,
    const Bf16* loop_emb,
    Bf16* dst,
    int rows,
    int width
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(rows) * static_cast<Sz>(width);
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % static_cast<Sz>(width));
    dst[idx] = __float2bfloat16(__bfloat162float(src[idx]) + __bfloat162float(loop_emb[c]));
}

// Extracts B1 inputs: 4 zone tokens [B, 4, W] and 3 red5 tiles [3, B, W] (contiguous per red5!).
__global__ void __launch_bounds__(256, 4) v72_b1_gather_tokens_kernel(
    const Bf16* encoded,  // [B, 39, W]
    Bf16* zones_out,  // [B, 4, W]
    Bf16* red5_out,  // [3, B, W]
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
        const int tok = 35 + slot;  // 35=opp1, 36=opp2, 37=opp3, 38=glob(WallBag)
        zones_out[(b * 4U + static_cast<Sz>(slot)) * w + col] =
            encoded[(b * 39U + static_cast<Sz>(tok)) * w + col];
    } else {
        const Sz rslot = static_cast<Sz>(slot - 4);
        const Sz red_face = 4U + 9U * rslot;
        red5_out[(rslot * bu + b) * w + col] = encoded[(b * 39U + red_face) * w + col];
    }
}

// Packs [B, 34, 128] + [3, B, 128] -> [B, 37, 128]
__global__ void __launch_bounds__(256, 4) v72_b1_pack_tiles37_kernel(
    const float* t34,  // [B, 34, 128]
    const float* t3,  // [3, B, 128]
    float* out37,  // [B, 37, 128]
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
        out37[idx] = t34[(b * 34U + f) * kV72BeliefRank + c];
    } else {
        out37[idx] = t3[((f - 34U) * bu + b) * kV72BeliefRank + c];
    }
}

__global__ void __launch_bounds__(256, 4) v72_extract_slices_w256_gh200_kernel(
    ExtractSlicesW256Args a
) {
    const int b_local = static_cast<int>(blockIdx.x);
    if (b_local >= a.bc) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y) * 8 + (tid >> 5);
    if (t >= kV72SeqLen) {
        return;
    }
    const int lane = tid & 31;
    const Sz b = static_cast<Sz>(a.b0 + b_local);
    const uint4 val = __ldg(
        reinterpret_cast<const uint4*>(a.encoded + (b * 39U + static_cast<Sz>(t)) * 256U) + lane
    );
    if (t < 34) {
        reinterpret_cast<uint4*>(a.tiles_out + (b * 34U + static_cast<Sz>(t)) * 256U)[lane] = val;
    } else if (t < 38) {
        reinterpret_cast<uint4*>(a.seats_out + (b * 4U + static_cast<Sz>(t - 34)) * 256U)[lane] =
            val;
        if (t == 34 && a.hero_out_opt != nullptr) {
            reinterpret_cast<uint4*>(a.hero_out_opt + b * 256U)[lane] = val;
        }
    } else {
        reinterpret_cast<uint4*>(a.glob_out + b * 256U)[lane] = val;
    }
}

// GH200-isolated vectorized 128-bit uint4 (8 BF16) B1 token gather (W % 8 == 0, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_b1_gather_tokens_vec8_kernel(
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
            const Sz tok = 35U + static_cast<Sz>(slot);
            reinterpret_cast<uint4*>(zones_out + (bs * 4U + static_cast<Sz>(slot)) * wu)[c8] =
                __ldg(reinterpret_cast<const uint4*>(encoded + (bs * 39U + tok) * wu) + c8);
        } else {
            const Sz rslot = static_cast<Sz>(slot - 4);
            const Sz red_face = 4U + 9U * rslot;
            reinterpret_cast<uint4*>(red5_out + (rslot * bu + bs) * wu)[c8] =
                __ldg(reinterpret_cast<const uint4*>(encoded + (bs * 39U + red_face) * wu) + c8);
        }
    }
}

// GH200-isolated zero-division 128-bit float4 B1 tile pack [B,34,128]+[3,B,128]->[B,37,128].
__global__ void __launch_bounds__(256, 4) v72_b1_pack_tiles37_vec4_kernel(
    const float* __restrict__ t34,
    const float* __restrict__ t3,
    float* __restrict__ out37,
    int batch
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int f = static_cast<int>(blockIdx.y) * 8 + (tid >> 5);
    if (f >= 37) {
        return;
    }
    const int lane = tid & 31;
    const Sz bu = static_cast<Sz>(batch);
    const Sz bs = static_cast<Sz>(b);
    const Sz fu = static_cast<Sz>(f);
    const float4* src = (f < 34)
        ? reinterpret_cast<const float4*>(t34 + (bs * 34U + fu) * kV72BeliefRank)
        : reinterpret_cast<const float4*>(t3 + ((fu - 34U) * bu + bs) * kV72BeliefRank);
    reinterpret_cast<float4*>(out37 + (bs * 37U + fu) * kV72BeliefRank)[lane] = __ldg(src + lane);
}

// Transpose [B, 34, 3] -> [B, 3, 34] + bias [3]
__global__ void __launch_bounds__(256, 4) v72_b2_transpose_bias_kernel(
    const float* in_b34_3,
    const float* bias3,
    float* out_b3_34,
    int batch
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(batch) * 102U;
    if (idx >= total) {
        return;
    }
    const Sz b = idx / 102U;
    const Sz rem = idx - b * 102U;
    const Sz opp = rem / 34U;
    const Sz f = rem - opp * 34U;
    out_b3_34[idx] = in_b34_3[(b * 34U + f) * 3U + opp] + bias3[opp];
}

void launch_add_bias_silu_bf16(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (cols == 256) {
        const unsigned int raw_blk = static_cast<unsigned int>((rows + 3) / 4);
        const unsigned int blocks = (raw_blk < 65535U) ? raw_blk : 65535U;
        v72_add_bias_silu_bf16_w256_kernel<<<blocks, 128U, 0U, stream>>>(
            x,
            bias,
            res_opt,
            pre_out,
            act_out,
            rows
        );
        return;
    }
    const int cols8 = cols >> 3;
    const unsigned int gx = static_cast<unsigned int>((cols8 + 127) / 128);
    const unsigned int gy = static_cast<unsigned int>((rows < 65535) ? rows : 65535);
    v72_add_bias_silu_bf16_vec8_kernel<<<dim3(gx, gy), 128U, 0U, stream>>>(
        x,
        bias,
        res_opt,
        pre_out,
        act_out,
        rows,
        cols
    );
}

}  // namespace hydra3::v72
