// 100% GPU CUDA/cuBLAS Mortal v4 (`0308`, b54c256) Neural Backbone + Dueling DQN.
// Zero CPU inference, zero stack spills (STACK: 0), supports pedantic FP32, TF32, and BF16 TC.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ext/mortal_v4_common.cuh"
#include "hydra3/io_safetensors.hpp"

namespace hydra3::ext::mortal_detail {

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

void ck_bl(cublasStatus_t s, const char* msg) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ": cuBLAS status " + std::to_string(s));
    }
}

// Exact algebraic identity: tanh(ln(1 + e^x)) == 1 - 2 / (e^x * (e^x + 2) + 2)
// Replaces slow IEEE expf + log1pf + tanhf (~110 cycles) with 1 __expf + 3 FMAs (~8 cycles)!
__device__ __forceinline__ float mish_f32(float x) noexcept {
    if (x > 10.0F) {
        return x;
    }
    const float e = __expf(x);
    const float d = fmaf(e, e + 2.0F, 2.0F);
    return x * (1.0F - 2.0F * __frcp_rn(d));
}

struct StemIm2ColArgs {
    const float* obs_nchw;  // [B, 1012, 34]
    float* col_f32;  // [B * 34, 3036] (when !use_bf16)
    Bf16* col_bf16;  // [B * 34, 3036] (when use_bf16)
    int B;
};

// Grid: (B * 34), Block: 256 -> writes 3*1012 = 3036 coalesced outputs per (b, l)!
__global__ void __launch_bounds__(256, 4) mortal_stem_im2col_kernel(StemIm2ColArgs a) {
    const int bl = static_cast<int>(blockIdx.x);
    if (bl >= a.B * kLen) {
        return;
    }
    const int b = bl / kLen;
    const int l = bl - b * kLen;
    const float* base_obs = a.obs_nchw + static_cast<Sz>(b) * static_cast<Sz>(kInCh * kLen);
    const Sz row_off = static_cast<Sz>(bl) * static_cast<Sz>(3 * kInCh);

    for (int c = static_cast<int>(threadIdx.x); c < kInCh; c += 256) {
        const float* ch_ptr = base_obs + static_cast<Sz>(c) * static_cast<Sz>(kLen);
        const float v0 = (l > 0) ? ch_ptr[l - 1] : 0.0F;
        const float v1 = ch_ptr[l];
        const float v2 = (l + 1 < kLen) ? ch_ptr[l + 1] : 0.0F;
        if (a.col_bf16 != nullptr) {
            a.col_bf16[row_off + static_cast<Sz>(c)] = __float2bfloat16(v0);
            a.col_bf16[row_off + static_cast<Sz>(kInCh + c)] = __float2bfloat16(v1);
            a.col_bf16[row_off + static_cast<Sz>(2 * kInCh + c)] = __float2bfloat16(v2);
        } else {
            a.col_f32[row_off + static_cast<Sz>(c)] = v0;
            a.col_f32[row_off + static_cast<Sz>(kInCh + c)] = v1;
            a.col_f32[row_off + static_cast<Sz>(2 * kInCh + c)] = v2;
        }
    }
}

struct BnMishIm2ColArgs {
    const float* x_f32;  // optional [B, 34, 256]
    const Bf16* x_bf16;  // optional [B, 34, 256]
    const float* scale;  // [256]
    const float* shift;  // [256]
    float* col_f32;  // [B * 34, 768]
    Bf16* col_bf16;  // [B * 34, 768]
    int B;
};

// Roofline-optimal 1-read-per-element fused BN + Mish + 3-tap im2col!
// Grid: (B * 2), Block: 256 (c = threadIdx.x; each block handles 17 consecutive tile positions).
__global__ void __launch_bounds__(256, 4) mortal_bn_mish_im2col_kernel(BnMishIm2ColArgs a) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk >> 1;
    const int half = blk & 1;
    if (b >= a.B) {
        return;
    }
    const int c = static_cast<int>(threadIdx.x);
    const int l_begin = half * 17;
    const int l_end = l_begin + 17;
    const float sc = a.scale[c];
    const float sh = a.shift[c];
    const Sz b_off = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    const float* xb_f32 = (a.x_f32 != nullptr) ? (a.x_f32 + b_off) : nullptr;
    const Bf16* xb_bf16 = (a.x_bf16 != nullptr) ? (a.x_bf16 + b_off) : nullptr;

    auto eval_at = [&](int l) -> float {
        if (l < 0 || l >= kLen) {
            return 0.0F;
        }
        const Sz idx = static_cast<Sz>(l) * kC + static_cast<Sz>(c);
        const float xv = (xb_bf16 != nullptr) ? __bfloat162float(xb_bf16[idx]) : xb_f32[idx];
        return mish_f32(fmaf(xv, sc, sh));
    };

    float vp = eval_at(l_begin - 1);
    float vc = eval_at(l_begin);
    for (int l = l_begin; l < l_end; ++l) {
        const float vn = eval_at(l + 1);
        const Sz row = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * static_cast<Sz>(3 * kC);
        if (a.col_bf16 != nullptr) {
            a.col_bf16[row + static_cast<Sz>(c)] = __float2bfloat16(vp);
            a.col_bf16[row + static_cast<Sz>(kC + c)] = __float2bfloat16(vc);
            a.col_bf16[row + static_cast<Sz>(2 * kC + c)] = __float2bfloat16(vn);
        } else {
            a.col_f32[row + static_cast<Sz>(c)] = vp;
            a.col_f32[row + static_cast<Sz>(kC + c)] = vc;
            a.col_f32[row + static_cast<Sz>(2 * kC + c)] = vn;
        }
        vp = vc;
        vc = vn;
    }
}

struct CaResAddFusedArgs {
    float* x_nlc;  // [B, 34, 256] FP32 residual stream (updated in-place!)
    const void* h_ptr;  // Bf16* when h_is_bf16 else float* [B, 34, 256]
    const float* fc0_w;  // [16, 256]
    const float* fc0_b;  // [16]
    const float* fc1_w;  // [256, 16]
    const float* fc1_b;  // [256]
    const float* next_bn_s;  // [256] (next block bn0_s or head_bn_s)
    const float* next_bn_b;  // [256] (next block bn0_b or head_bn_b)
    void* next_col;  // Bf16* when h_is_bf16 else float* [B * 34, 768]
    int B;
    bool h_is_bf16;
};

// Fused ChannelAttention + ResAdd + NEXT block's BN0+Mish+3-tap-im2col!
// In BF16 mode caches h[34][256] in 17 KB SMEM (single DRAM read of h, single read/write of x,
// eliminates 54 out of 109 bn_mish_im2col launches, STACK: 0!).
__global__ void __launch_bounds__(256, 4) mortal_ca_resadd_kernel(CaResAddFusedArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.B) {
        return;
    }
    const int c = static_cast<int>(threadIdx.x);
    const Sz base = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    float* xb = a.x_nlc + base;
    const Bf16* hb_bf16 = a.h_is_bf16 ? (static_cast<const Bf16*>(a.h_ptr) + base) : nullptr;
    const float* hb_f32 = a.h_is_bf16 ? nullptr : (static_cast<const float*>(a.h_ptr) + base);

    __shared__ Bf16 s_h[kLen][kC];  // 17 KB SMEM cache for BF16 h_nlc
    __shared__ float s_avg[kC];
    __shared__ float s_mx[kC];
    __shared__ float s_h1_avg[kCaHidden];
    __shared__ float s_h1_mx[kCaHidden];

    float sum = 0.0F;
    float mx = -1.0e30F;
    for (int l = 0; l < kLen; ++l) {
        const Sz idx = static_cast<Sz>(l) * kC + static_cast<Sz>(c);
        float v = 0.0F;
        if (a.h_is_bf16) {
            const Bf16 bv = hb_bf16[idx];
            s_h[l][c] = bv;
            v = __bfloat162float(bv);
        } else {
            v = hb_f32[idx];
        }
        sum += v;
        mx = fmaxf(mx, v);
    }

    s_avg[c] = sum * (1.0F / static_cast<float>(kLen));
    s_mx[c] = mx;
    __syncthreads();

    // 16 groups of 16 threads compute fc0 (256 -> 16) + Mish via half-warp shuffle!
    const int k = c >> 4;
    const int sub = c & 15;
    float da = 0.0F;
    float dm = 0.0F;
    const float* w0k = a.fc0_w + static_cast<Sz>(k) * kC;
#pragma unroll
    for (int j = sub; j < kC; j += 16) {
        const float w = w0k[j];
        da = fmaf(w, s_avg[j], da);
        dm = fmaf(w, s_mx[j], dm);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        da += __shfl_xor_sync(0xFFFFFFFFU, da, off);
        dm += __shfl_xor_sync(0xFFFFFFFFU, dm, off);
    }
    if (sub == 0) {
        const float b0 = a.fc0_b[k];
        s_h1_avg[k] = mish_f32(da + b0);
        s_h1_mx[k] = mish_f32(dm + b0);
    }
    __syncthreads();

    // Thread c computes fc1 (16 -> 256), sigmoid gate, updates x_nlc, AND fuses next bn+mish+im2col!
    const float* w1c = a.fc1_w + static_cast<Sz>(c) * kCaHidden;
    float za = a.fc1_b[c];
    float zm = za;
#pragma unroll
    for (int i = 0; i < kCaHidden; ++i) {
        const float w = w1c[i];
        za = fmaf(w, s_h1_avg[i], za);
        zm = fmaf(w, s_h1_mx[i], zm);
    }
    const float gate = 1.0F / (1.0F + __expf(-(za + zm)));
    const float next_sc = a.next_bn_s[c];
    const float next_sh = a.next_bn_b[c];
    Bf16* col_bf16 = a.h_is_bf16 ? static_cast<Bf16*>(a.next_col) : nullptr;
    float* col_f32 = a.h_is_bf16 ? nullptr : static_cast<float*>(a.next_col);

    auto step_x_mish = [&](int l) -> float {
        const Sz idx = static_cast<Sz>(l) * kC + static_cast<Sz>(c);
        const float hv = a.h_is_bf16 ? __bfloat162float(s_h[l][c]) : hb_f32[idx];
        const float nx = fmaf(hv, gate, xb[idx]);
        xb[idx] = nx;
        return mish_f32(fmaf(nx, next_sc, next_sh));
    };

    float vp = 0.0F;
    float vc = step_x_mish(0);
    for (int l = 0; l < kLen; ++l) {
        const float vn = (l + 1 < kLen) ? step_x_mish(l + 1) : 0.0F;
        const Sz row = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * static_cast<Sz>(3 * kC);
        if (col_bf16 != nullptr) {
            col_bf16[row + static_cast<Sz>(c)] = __float2bfloat16(vp);
            col_bf16[row + static_cast<Sz>(kC + c)] = __float2bfloat16(vc);
            col_bf16[row + static_cast<Sz>(2 * kC + c)] = __float2bfloat16(vn);
        } else {
            col_f32[row + static_cast<Sz>(c)] = vp;
            col_f32[row + static_cast<Sz>(kC + c)] = vc;
            col_f32[row + static_cast<Sz>(2 * kC + c)] = vn;
        }
        vp = vc;
        vc = vn;
    }
}

struct BiasMishArgs {
    float* x_f32;
    Bf16* out_bf16_opt;
    const float* bias;
    int rows;
    int cols;
};

__global__ void __launch_bounds__(256, 4) mortal_bias_mish_kernel(BiasMishArgs a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(a.rows) * static_cast<Sz>(a.cols);
    if (idx >= total) {
        return;
    }
    const int col = static_cast<int>(idx % static_cast<Sz>(a.cols));
    const float v = mish_f32(a.x_f32[idx] + a.bias[col]);
    a.x_f32[idx] = v;
    if (a.out_bf16_opt != nullptr) {
        a.out_bf16_opt[idx] = __float2bfloat16(v);
    }
}

struct DuelingDqnArgs {
    const float* raw47;  // [B, 47]
    const float* bias47;  // [47]
    const std::uint8_t* mask46;  // [B, 46]
    float* q46_out;  // [B, 46]
    std::int32_t* act_out;  // optional [B]
    int B;
};

// 1 block (64 threads, 1st 46 active) per game -> exact Dueling DQN q = v + a - mean_legal(a)!
__global__ void __launch_bounds__(64, 8) mortal_dueling_dqn_kernel(DuelingDqnArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.B) {
        return;
    }
    const int t = static_cast<int>(threadIdx.x);
    const float* r = a.raw47 + static_cast<Sz>(b) * kDqnOut;
    const std::uint8_t* m = a.mask46 + static_cast<Sz>(b) * kActSpace;
    float* qout = (a.q46_out != nullptr) ? (a.q46_out + static_cast<Sz>(b) * kActSpace) : nullptr;

    __shared__ float s_adv[64];
    __shared__ int s_leg[64];
    __shared__ float s_v;
    if (t == 0) {
        s_v = r[0] + a.bias47[0];
    }
    if (t < kActSpace) {
        const int leg = (m[t] != 0U) ? 1 : 0;
        s_leg[t] = leg;
        s_adv[t] = (leg != 0) ? (r[t + 1] + a.bias47[t + 1]) : 0.0F;
    } else {
        s_leg[t] = 0;
        s_adv[t] = 0.0F;
    }
    __syncthreads();

    __shared__ float s_mean;
    if (t == 0) {
        float sum = 0.0F;
        int cnt = 0;
        int best_a = 45;
        float best_adv = -1.0e30F;
        for (int k = 0; k < kActSpace; ++k) {
            if (s_leg[k] != 0) {
                const float ak = s_adv[k];
                sum += ak;
                ++cnt;
                if (ak > best_adv) {
                    best_adv = ak;
                    best_a = k;
                }
            }
        }
        s_mean = (cnt > 0) ? (sum / static_cast<float>(cnt)) : 0.0F;
        if (a.act_out != nullptr) {
            a.act_out[b] = best_a;
        }
    }
    __syncthreads();

    if (qout != nullptr && t < kActSpace) {
        qout[t] = (s_leg[t] != 0) ? (s_v + s_adv[t] - s_mean) : -1.0e30F;
    }
}

struct CastF32ToBf16Args {
    const float* src;
    Bf16* dst;
    Sz n;
};

__global__ void __launch_bounds__(256, 4) mortal_cast_f32_bf16_kernel(CastF32ToBf16Args a) {
    const Sz i = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (i < a.n) {
        a.dst[i] = __float2bfloat16(a.src[i]);
    }
}

}  // namespace

struct MortalNetWeights {
    float* stem_w_f32 = nullptr;
    Bf16* stem_w_bf16 = nullptr;

    struct BlockW {
        float* bn0_s = nullptr;
        float* bn0_b = nullptr;
        float* conv0_w_f32 = nullptr;
        Bf16* conv0_w_bf16 = nullptr;
        float* bn1_s = nullptr;
        float* bn1_b = nullptr;
        float* conv1_w_f32 = nullptr;
        Bf16* conv1_w_bf16 = nullptr;
        float* ca_fc0_w = nullptr;
        float* ca_fc0_b = nullptr;
        float* ca_fc1_w = nullptr;
        float* ca_fc1_b = nullptr;
    };

    BlockW blocks[kBlocks]{};

    float* head_bn_s = nullptr;
    float* head_bn_b = nullptr;
    float* head_conv_w_f32 = nullptr;
    Bf16* head_conv_w_bf16 = nullptr;
    float* head_conv_b = nullptr;
    float* head_fc_w_f32 = nullptr;
    Bf16* head_fc_w_bf16 = nullptr;
    float* head_fc_b = nullptr;
    float* dqn_w_f32 = nullptr;
    float* dqn_b = nullptr;

    std::vector<void*> allocs;

    ~MortalNetWeights() {
        for (void* p : allocs) {
            if (p != nullptr) {
                (void)cudaFree(p);
            }
        }
    }

    float* upload_f32(const SafeTensorsFile& st, const std::string& name, Sz expected_n) {
        const auto sp = st.view<float>(name, StDtype::F32);
        if (sp.size() != expected_n) {
            throw std::runtime_error(
                "mortal_v4_net: tensor size mismatch for " + name + ": got " +
                std::to_string(sp.size()) + " expected " + std::to_string(expected_n)
            );
        }
        float* d = nullptr;
        ck(cudaMalloc(&d, expected_n * sizeof(float)), "mortal malloc f32");
        allocs.push_back(d);
        ck(cudaMemcpy(d, sp.data(), expected_n * sizeof(float), cudaMemcpyHostToDevice),
           "mortal h2d f32");
        return d;
    }

    Bf16* make_bf16(const float* d_f32, Sz n) {
        Bf16* d = nullptr;
        ck(cudaMalloc(&d, n * sizeof(Bf16)), "mortal malloc bf16");
        allocs.push_back(d);
        const unsigned int blks = static_cast<unsigned int>((n + 255U) / 256U);
        mortal_cast_f32_bf16_kernel<<<blks, 256U>>>({d_f32, d, n});
        ck(cudaGetLastError(), "mortal cast bf16");
        return d;
    }

    void load(const std::string& path, bool need_bf16) {
        SafeTensorsFile st(path);
        stem_w_f32 = upload_f32(st, "stem.weight", static_cast<Sz>(kC) * 3U * kInCh);
        if (need_bf16) {
            stem_w_bf16 = make_bf16(stem_w_f32, static_cast<Sz>(kC) * 3U * kInCh);
        }
        for (int b = 0; b < kBlocks; ++b) {
            const std::string p = "b" + std::to_string(b) + ".";
            auto& bw = blocks[b];
            bw.bn0_s = upload_f32(st, p + "bn0.scale", kC);
            bw.bn0_b = upload_f32(st, p + "bn0.shift", kC);
            bw.conv0_w_f32 = upload_f32(st, p + "conv0.weight", static_cast<Sz>(kC) * 3U * kC);
            if (need_bf16) {
                bw.conv0_w_bf16 = make_bf16(bw.conv0_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.bn1_s = upload_f32(st, p + "bn1.scale", kC);
            bw.bn1_b = upload_f32(st, p + "bn1.shift", kC);
            bw.conv1_w_f32 = upload_f32(st, p + "conv1.weight", static_cast<Sz>(kC) * 3U * kC);
            if (need_bf16) {
                bw.conv1_w_bf16 = make_bf16(bw.conv1_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.ca_fc0_w = upload_f32(st, p + "ca.fc0.weight", static_cast<Sz>(kCaHidden) * kC);
            bw.ca_fc0_b = upload_f32(st, p + "ca.fc0.bias", kCaHidden);
            bw.ca_fc1_w = upload_f32(st, p + "ca.fc1.weight", static_cast<Sz>(kC) * kCaHidden);
            bw.ca_fc1_b = upload_f32(st, p + "ca.fc1.bias", kC);
        }
        head_bn_s = upload_f32(st, "head.bn.scale", kC);
        head_bn_b = upload_f32(st, "head.bn.shift", kC);
        head_conv_w_f32 = upload_f32(st, "head.conv.weight", static_cast<Sz>(kHeadCh) * 3U * kC);
        if (need_bf16) {
            head_conv_w_bf16 = make_bf16(head_conv_w_f32, static_cast<Sz>(kHeadCh) * 3U * kC);
        }
        head_conv_b = upload_f32(st, "head.conv.bias", kHeadCh);
        head_fc_w_f32 = upload_f32(st, "head.fc.weight", static_cast<Sz>(kFcDim) * kFlatDim);
        if (need_bf16) {
            head_fc_w_bf16 = make_bf16(head_fc_w_f32, static_cast<Sz>(kFcDim) * kFlatDim);
        }
        head_fc_b = upload_f32(st, "head.fc.bias", kFcDim);
        dqn_w_f32 = upload_f32(st, "dqn.weight", static_cast<Sz>(kDqnOut) * kFcDim);
        dqn_b = upload_f32(st, "dqn.bias", kDqnOut);
        if (need_bf16) {
            ck(cudaDeviceSynchronize(), "mortal weight bf16 sync");
        }
    }
};

struct MortalNetWorkspace {
    static constexpr int kNumBuckets = 10;
    static constexpr int kBuckets[kNumBuckets] = {16, 32, 64, 128, 192, 256, 384, 512, 768, 1024};

    cublasHandle_t cublas = nullptr;
    void* cublas_ws = nullptr;
    int max_b = 0;
    MortalPrecision prec = MortalPrecision::Bf16;

    float* x_nlc = nullptr;  // [B, 34, 256] FP32 residual stream
    float* h_nlc = nullptr;  // [B, 34, 256] FP32 (when !Bf16)
    Bf16* h_nlc_bf16 = nullptr;  // [B, 34, 256] BF16 (when Bf16 -> 2x less DRAM & sm_120 TMA!)
    float* col_f32 = nullptr;  // [B * 34, 3036] (reused for 768!)
    Bf16* col_bf16 = nullptr;  // [B * 34, 3036]
    float* head_conv_out = nullptr;  // [B, 34, 32]
    Bf16* head_conv_bf16 = nullptr;  // [B, 1088]
    float* phi = nullptr;  // [B, 1024]
    float* raw47 = nullptr;  // [B, 47]

    // Bucketed CUDA Graph cache for fixed Pass-1 buffers (turns 270 launches into 1!)
    const float* g_obs = nullptr;
    const std::uint8_t* g_mask = nullptr;
    float* g_q46 = nullptr;
    std::int32_t* g_act = nullptr;
    cudaGraphExec_t graph_exec[kNumBuckets]{};

    void allocate(int max_batch, MortalPrecision p) {
        max_b = max_batch;
        prec = p;
        ck_bl(cublasCreate(&cublas), "mortal cublasCreate");
        constexpr Sz kCublasWsBytes = 16ULL * 1024ULL * 1024ULL;
        ck(cudaMalloc(&cublas_ws, kCublasWsBytes), "mortal cublas ws");
        ck_bl(cublasSetWorkspace(cublas, cublas_ws, kCublasWsBytes), "mortal setWorkspace");
        const Sz b = static_cast<Sz>(max_b);
        auto mal = [](auto*& ptr, Sz n) {
            ck(cudaMalloc(&ptr, n * sizeof(*ptr)), "mortal ws");
        };
        mal(x_nlc, b * kLen * kC);
        if (prec == MortalPrecision::Bf16) {
            mal(h_nlc_bf16, b * kLen * kC);
            mal(col_bf16, b * kLen * 3U * kInCh);
            mal(head_conv_bf16, b * kFlatDim);
        } else {
            mal(h_nlc, b * kLen * kC);
            mal(col_f32, b * kLen * 3U * kInCh);
        }
        mal(head_conv_out, b * kFlatDim);
        mal(phi, b * kFcDim);
        mal(raw47, b * kDqnOut);
    }

    ~MortalNetWorkspace() {
        for (int i = 0; i < kNumBuckets; ++i) {
            if (graph_exec[i] != nullptr) {
                (void)cudaGraphExecDestroy(graph_exec[i]);
                graph_exec[i] = nullptr;
            }
        }
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(x_nlc);
        fr(h_nlc);
        fr(h_nlc_bf16);
        fr(col_f32);
        fr(col_bf16);
        fr(head_conv_out);
        fr(head_conv_bf16);
        fr(phi);
        fr(raw47);
        if (cublas != nullptr) {
            (void)cublasDestroy(cublas);
            cublas = nullptr;
        }
        fr(cublas_ws);
    }

    void gemm_tn_bf16_out(
        int m_out,
        int n_rows,
        int k_in,
        const Bf16* w_bf16,
        const Bf16* a_bf16,
        Bf16* c_bf16
    ) {
        const float alpha = 1.0F;
        const float beta = 0.0F;
        ck_bl(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                m_out,
                n_rows,
                k_in,
                &alpha,
                w_bf16,
                CUDA_R_16BF,
                k_in,
                a_bf16,
                CUDA_R_16BF,
                k_in,
                &beta,
                c_bf16,
                CUDA_R_16BF,
                m_out,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ),
            "mortal gemm bf16->bf16"
        );
    }

    void gemm_tn(
        int m_out,
        int n_rows,
        int k_in,
        const float* w_f32,
        const Bf16* w_bf16,
        const float* a_f32,
        const Bf16* a_bf16,
        float* c_f32
    ) {
        const float alpha = 1.0F;
        const float beta = 0.0F;
        if (prec == MortalPrecision::Bf16 && w_bf16 != nullptr && a_bf16 != nullptr) {
            ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w_bf16,
                    CUDA_R_16BF,
                    k_in,
                    a_bf16,
                    CUDA_R_16BF,
                    k_in,
                    &beta,
                    c_f32,
                    CUDA_R_32F,
                    m_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ),
                "mortal gemm bf16"
            );
        } else {
            const cublasComputeType_t ct = (prec == MortalPrecision::Tf32)
                ? CUBLAS_COMPUTE_32F_FAST_TF32
                : CUBLAS_COMPUTE_32F_PEDANTIC;
            ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w_f32,
                    CUDA_R_32F,
                    k_in,
                    a_f32,
                    CUDA_R_32F,
                    k_in,
                    &beta,
                    c_f32,
                    CUDA_R_32F,
                    m_out,
                    ct,
                    CUBLAS_GEMM_DEFAULT
                ),
                "mortal gemm f32"
            );
        }
    }
};

void run_mortal_net_forward_eager(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int B,
    float* d_q46_out,
    std::int32_t* d_act_out,
    cudaStream_t stream
) {
    ck_bl(cublasSetStream(ws.cublas, stream), "mortal setStream");
    const int n_tok = B * kLen;
    const bool is_bf16 = (ws.prec == MortalPrecision::Bf16);
    void* const next_col =
        is_bf16 ? static_cast<void*>(ws.col_bf16) : static_cast<void*>(ws.col_f32);
    const void* const h_ptr =
        is_bf16 ? static_cast<const void*>(ws.h_nlc_bf16) : static_cast<const void*>(ws.h_nlc);

    // 1. Stem: Conv1d(1012 -> 256, k=3, pad=1, bias=False) -> FP32 x_nlc
    mortal_stem_im2col_kernel<<<static_cast<unsigned int>(n_tok), 256U, 0U, stream>>>(
        {d_obs_nchw, ws.col_f32, ws.col_bf16, B}
    );
    ws.gemm_tn(
        kC,
        n_tok,
        3 * kInCh,
        w.stem_w_f32,
        w.stem_w_bf16,
        ws.col_f32,
        ws.col_bf16,
        ws.x_nlc
    );

    // Prime block 0's BN0 + Mish + im2col once; blocks 0..53 fuse CA+ResAdd with NEXT BN0+Mish+im2col!
    mortal_bn_mish_im2col_kernel<<<static_cast<unsigned int>(B * 2), 256U, 0U, stream>>>(
        {ws.x_nlc, nullptr, w.blocks[0].bn0_s, w.blocks[0].bn0_b, ws.col_f32, ws.col_bf16, B}
    );

    // 2. 54 Pre-Activation Residual Blocks (Conv0 -> BN1+Mish+im2col -> Conv1 -> Fused CA+ResAdd+NextBN0!)
    for (int b = 0; b < kBlocks; ++b) {
        const auto& bw = w.blocks[b];
        if (is_bf16) {
            ws.gemm_tn_bf16_out(kC, n_tok, 3 * kC, bw.conv0_w_bf16, ws.col_bf16, ws.h_nlc_bf16);
            mortal_bn_mish_im2col_kernel<<<static_cast<unsigned int>(B * 2), 256U, 0U, stream>>>(
                {nullptr, ws.h_nlc_bf16, bw.bn1_s, bw.bn1_b, ws.col_f32, ws.col_bf16, B}
            );
            ws.gemm_tn_bf16_out(kC, n_tok, 3 * kC, bw.conv1_w_bf16, ws.col_bf16, ws.h_nlc_bf16);
        } else {
            ws.gemm_tn(kC, n_tok, 3 * kC, bw.conv0_w_f32, nullptr, ws.col_f32, nullptr, ws.h_nlc);
            mortal_bn_mish_im2col_kernel<<<static_cast<unsigned int>(B * 2), 256U, 0U, stream>>>(
                {ws.h_nlc, nullptr, bw.bn1_s, bw.bn1_b, ws.col_f32, nullptr, B}
            );
            ws.gemm_tn(kC, n_tok, 3 * kC, bw.conv1_w_f32, nullptr, ws.col_f32, nullptr, ws.h_nlc);
        }
        const float* const n_s = (b + 1 < kBlocks) ? w.blocks[b + 1].bn0_s : w.head_bn_s;
        const float* const n_b = (b + 1 < kBlocks) ? w.blocks[b + 1].bn0_b : w.head_bn_b;
        mortal_ca_resadd_kernel<<<static_cast<unsigned int>(B), 256U, 0U, stream>>>(
            {ws.x_nlc,
             h_ptr,
             bw.ca_fc0_w,
             bw.ca_fc0_b,
             bw.ca_fc1_w,
             bw.ca_fc1_b,
             n_s,
             n_b,
             next_col,
             B,
             is_bf16}
        );
    }

    // 3. ResNet Head (head_bn + Mish + im2col already produced by block 53's fused CA kernel!)
    ws.gemm_tn(
        kHeadCh,
        n_tok,
        3 * kC,
        w.head_conv_w_f32,
        w.head_conv_w_bf16,
        ws.col_f32,
        ws.col_bf16,
        ws.head_conv_out
    );
    {
        const Sz tot = static_cast<Sz>(B) * kFlatDim;
        const unsigned int blks = static_cast<unsigned int>((tot + 255U) / 256U);
        mortal_bias_mish_kernel<<<blks, 256U, 0U, stream>>>(
            {ws.head_conv_out, ws.head_conv_bf16, w.head_conv_b, n_tok, kHeadCh}
        );
    }
    ws.gemm_tn(
        kFcDim,
        B,
        kFlatDim,
        w.head_fc_w_f32,
        w.head_fc_w_bf16,
        ws.head_conv_out,
        ws.head_conv_bf16,
        ws.phi
    );
    {
        const Sz tot = static_cast<Sz>(B) * kFcDim;
        const unsigned int blks = static_cast<unsigned int>((tot + 255U) / 256U);
        mortal_bias_mish_kernel<<<blks, 256U, 0U, stream>>>(
            {ws.phi, nullptr, w.head_fc_b, B, kFcDim}
        );
    }

    // 4. Dueling DQN Head (always FP32 for exact Q-value precision!)
    ws.gemm_tn(kDqnOut, B, kFcDim, w.dqn_w_f32, nullptr, ws.phi, nullptr, ws.raw47);
    mortal_dueling_dqn_kernel<<<static_cast<unsigned int>(B), 64U, 0U, stream>>>(
        {ws.raw47, w.dqn_b, d_mask46, d_q46_out, d_act_out, B}
    );
}

void run_mortal_net_forward(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int B,
    float* d_q46_out,
    std::int32_t* d_act_out,
    cudaStream_t stream
) {
    if (B <= 0) {
        return;
    }
    if (B > ws.max_b) {
        throw std::invalid_argument("run_mortal_net_forward: B exceeds max_batch");
    }
    // Use bucketed CUDA Graph on non-default stream when pointers match fixed Pass-1 buffers!
    if (stream != nullptr) {
        int b_idx = -1;
        for (int i = 0; i < MortalNetWorkspace::kNumBuckets; ++i) {
            if (B <= MortalNetWorkspace::kBuckets[i]) {
                if (MortalNetWorkspace::kBuckets[i] <= ws.max_b) {
                    b_idx = i;
                }
                break;
            }
        }
        if (b_idx >= 0) {
            if (ws.g_obs == nullptr) {
                ws.g_obs = d_obs_nchw;
                ws.g_mask = d_mask46;
                ws.g_q46 = d_q46_out;
                ws.g_act = d_act_out;
            }
            if (d_obs_nchw == ws.g_obs && d_mask46 == ws.g_mask && d_q46_out == ws.g_q46 &&
                d_act_out == ws.g_act) {
                if (ws.graph_exec[b_idx] == nullptr) {
                    const int b_pad = MortalNetWorkspace::kBuckets[b_idx];
                    // One eager warm-up ensures cuBLAS kernels/heuristics are initialized before capture.
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        stream
                    );
                    cudaGraph_t graph = nullptr;
                    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                       "mortal graph begin");
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        stream
                    );
                    ck(cudaStreamEndCapture(stream, &graph), "mortal graph end");
                    ck(cudaGraphInstantiate(&ws.graph_exec[b_idx], graph, 0ULL),
                       "mortal graph instantiate");
                    (void)cudaGraphDestroy(graph);
                }
                ck(cudaGraphLaunch(ws.graph_exec[b_idx], stream), "mortal graph launch");
                return;
            }
        }
    }
    run_mortal_net_forward_eager(w, ws, d_obs_nchw, d_mask46, B, d_q46_out, d_act_out, stream);
}

MortalNetWeights* create_mortal_weights(const std::string& path, bool need_bf16) {
    auto* w = new MortalNetWeights();
    try {
        w->load(path, need_bf16);
    } catch (...) {
        delete w;
        throw;
    }
    return w;
}

void destroy_mortal_weights(MortalNetWeights* w) {
    delete w;
}

MortalNetWorkspace* create_mortal_workspace(int max_batch, MortalPrecision prec) {
    auto* ws = new MortalNetWorkspace();
    try {
        ws->allocate(max_batch, prec);
    } catch (...) {
        delete ws;
        throw;
    }
    return ws;
}

void destroy_mortal_workspace(MortalNetWorkspace* ws) {
    delete ws;
}

}  // namespace hydra3::ext::mortal_detail
