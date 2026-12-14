// Clean-room 100% GPU CUDA/cuBLAS Epsilon-Prism v760 (`epsilon-prism-v2`) Neural Backbone,
// DJL weights.bin loader, 7-nibble Flash-style Relational Self-Attention, Candidate Cross-Attention,
// and B/Delta Value Graph Head (zero CPU inference, STACK: 0).
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ext/epsilon_prism_common.cuh"

namespace hydra3::ext::epsilon_detail {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using mahcu::i16;
using mahcu::i32;
using mahcu::u16;
using mahcu::u32;
using mahcu::u8;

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

// ============================================================================
// Minimal Big-Endian DJL weights.bin Reader (verified against Epsilon v760)
// ============================================================================
struct DjlReader {
    std::vector<u8> data;
    Sz pos = 0U;

    explicit DjlReader(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("epsilon_prism: failed to open weights.bin: " + path);
        }
        const auto sz = f.tellg();
        if (sz <= 0) {
            throw std::runtime_error("epsilon_prism: empty weights.bin: " + path);
        }
        data.resize(static_cast<Sz>(sz));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(data.data()), sz)) {
            throw std::runtime_error("epsilon_prism: failed reading weights.bin: " + path);
        }
    }

    void need(Sz n) const {
        if (pos + n > data.size()) {
            throw std::runtime_error("epsilon_prism: unexpected EOF in weights.bin");
        }
    }

    u8 read_u8() {
        need(1U);
        return data[pos++];
    }

    u16 read_u16_be() {
        need(2U);
        const u16 v = static_cast<u16>((static_cast<u16>(data[pos]) << 8U) | data[pos + 1U]);
        pos += 2U;
        return v;
    }

    i32 read_i32_be() {
        need(4U);
        const u32 v = (static_cast<u32>(data[pos]) << 24U) |
            (static_cast<u32>(data[pos + 1U]) << 16U) | (static_cast<u32>(data[pos + 2U]) << 8U) |
            static_cast<u32>(data[pos + 3U]);
        pos += 4U;
        return static_cast<i32>(v);
    }

    std::int64_t read_i64_be() {
        const std::uint64_t hi = static_cast<u32>(read_i32_be());
        const std::uint64_t lo = static_cast<u32>(read_i32_be());
        return static_cast<std::int64_t>((hi << 32U) | lo);
    }

    std::string read_utf() {
        const u16 len = read_u16_be();
        need(len);
        std::string s(reinterpret_cast<const char*>(data.data() + pos), len);
        pos += len;
        return s;
    }

    void read_block_header() {
        const u8 ver = read_u8();
        const i32 n_shapes = read_i32_be();
        if (ver != 1U || n_shapes != 0) {
            throw std::runtime_error("epsilon_prism: unexpected DJL block header");
        }
    }

    std::vector<float> read_param(const char* expected_name, Sz expected_numel) {
        const u16 tag = read_u16_be();
        if (tag != 0x0050U) {
            throw std::runtime_error(
                std::string("epsilon_prism: expected present param for ") + expected_name
            );
        }
        (void)read_u8();  // paramVersion
        const std::string pname = read_utf();
        if (pname != expected_name) {
            throw std::runtime_error(
                std::string("epsilon_prism: param name mismatch: got ") + pname + " expected " +
                expected_name
            );
        }
        const std::string magic = read_utf();
        if (magic != "NDAR") {
            throw std::runtime_error("epsilon_prism: bad NDAR magic");
        }
        (void)read_i32_be();  // ndVersion
        const u8 has_name = read_u8();
        if (has_name != 0U) {
            (void)read_utf();
        }
        const std::string coding = read_utf();
        const std::string dtype = read_utf();
        if (coding != "DENSE" || dtype != "FLOAT32") {
            throw std::runtime_error(
                "epsilon_prism: unsupported coding/dtype: " + coding + "/" + dtype
            );
        }
        const i32 ndim = read_i32_be();
        Sz numel = 1U;
        for (int i = 0; i < ndim; ++i) {
            numel *= static_cast<Sz>(read_i64_be());
        }
        const i32 lay_len = read_i32_be();
        for (int i = 0; i < lay_len; ++i) {
            (void)read_u16_be();
        }
        const u8 endian = read_u8();
        const i32 nbytes = read_i32_be();
        if (endian != 0x3CU || numel != expected_numel ||
            static_cast<Sz>(nbytes) != expected_numel * sizeof(float)) {
            throw std::runtime_error(
                std::string("epsilon_prism: tensor shape/endian mismatch for ") + expected_name
            );
        }
        need(static_cast<Sz>(nbytes));
        std::vector<float> out(expected_numel);
        std::memcpy(out.data(), data.data() + pos, static_cast<Sz>(nbytes));
        pos += static_cast<Sz>(nbytes);
        return out;
    }
};

// ============================================================================
// Constant FieldPack tables (exact match to Epsilon v760 InputSchema)
// ============================================================================
__device__ __constant__ int kEmbG[11] = {0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 19};
__device__ __constant__ int kOffG[11] = {0, 5, 10, 23, 40, 57, 76, 95, 99, 104, 143};
__device__ __constant__ int kFlgG[10] = {7, 8, 9, 10, 11, 12, 13, 17, 18, 20};

__device__ __constant__ int kEmbP[15] = {0, 1, 2, 3, 7, 8, 9, 10, 11, 14, 16, 17, 18, 19, 20};
__device__ __constant__ int kOffP[15] =
    {0, 5, 10, 15, 25, 30, 35, 122, 128, 137, 163, 178, 193, 208, 223};
__device__ __constant__ int kFlgP[6] = {4, 5, 6, 12, 13, 15};

__device__ __constant__ int kEmbT[12] = {0, 1, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15};
__device__ __constant__ int kOffT[12] = {0, 35, 44, 49, 54, 63, 67, 71, 75, 78, 81, 84};
__device__ __constant__ int kFlgT[6] = {2, 3, 7, 8, 16, 17};

__device__ __constant__ int kEmbE[8] = {0, 1, 2, 6, 7, 8, 9, 10};
__device__ __constant__ int kOffE[8] = {0, 8, 13, 54, 59, 94, 99, 104};
__device__ __constant__ int kFlgE[4] = {3, 4, 5, 11};

__device__ __constant__ int kEmbC[16] = {0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
__device__ __constant__ int kOffC[16] =
    {0, 12, 47, 53, 92, 100, 110, 118, 133, 168, 182, 186, 210, 224, 236, 249};
__device__ __constant__ int kFlgC[2] = {4, 5};

__device__ __forceinline__ float silu_f32(float x) noexcept {
    return x / (1.0F + __expf(-x));
}

// ============================================================================
// Device Kernels (all <= 10 params via structs, STACK: 0)
// ============================================================================
struct PackTokArgs {
    const i32* cat;
    const float* table;
    const float* scl0;
    const float* scl1;
    float* out_f32;
    Bf16* out_bf16;
    int rows;
    int kind;  // 0=G, 1=P, 2=T, 3=E, 4=C
    int max_ev;  // for E: stride = kMaxEv
    const i32* ev_cnt;  // for E: mask padded rows!
};

__global__ void __launch_bounds__(256, 4) eps_pack_tokens_kernel(PackTokArgs a) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= a.rows)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const bool bf16 = (a.out_bf16 != nullptr);

    auto write_val = [&](Sz dst_i, float v) {
        if (bf16) {
            a.out_bf16[dst_i] = __float2bfloat16(v);
        } else {
            a.out_f32[dst_i] = v;
        }
    };

    if (a.kind == 0) {
        if (tid >= kProjInG)
            return;
        const i32* c = a.cat + static_cast<Sz>(row) * kRoundCatW;
        float v = 0.0F;
        if (tid < 11 * 16) {
            const int k = tid >> 4;
            const int d = tid & 15;
            const int id = c[kEmbG[k]] + kOffG[k];
            v = a.table[static_cast<Sz>(id) * 16U + static_cast<Sz>(d)];
        } else if (tid < 11 * 16 + 10) {
            v = static_cast<float>(c[kFlgG[tid - 11 * 16]]);
        } else {
            v = a.scl0[row];
        }
        write_val(static_cast<Sz>(row) * kProjInG + static_cast<Sz>(tid), v);
    } else if (a.kind == 1) {
        if (tid >= kProjInP)
            return;
        const i32* c = a.cat + static_cast<Sz>(row) * kSeatCatW;
        float v = 0.0F;
        if (tid < 15 * 16) {
            const int k = tid >> 4;
            const int d = tid & 15;
            const int id = c[kEmbP[k]] + kOffP[k];
            v = a.table[static_cast<Sz>(id) * 16U + static_cast<Sz>(d)];
        } else if (tid < 15 * 16 + 6) {
            v = static_cast<float>(c[kFlgP[tid - 15 * 16]]);
        } else {
            v = a.scl0[static_cast<Sz>(row) * 2U + static_cast<Sz>(tid - 246)];
        }
        write_val(static_cast<Sz>(row) * kProjInP + static_cast<Sz>(tid), v);
    } else if (a.kind == 2) {
        if (tid >= kProjInT)
            return;
        const i32* c = a.cat + static_cast<Sz>(row) * kTileCatW;
        float v = 0.0F;
        if (tid < 12 * 8) {
            const int k = tid >> 3;
            const int d = tid & 7;
            const int id = c[kEmbT[k]] + kOffT[k];
            v = a.table[static_cast<Sz>(id) * 8U + static_cast<Sz>(d)];
        } else {
            v = static_cast<float>(c[kFlgT[tid - 12 * 8]]);
        }
        write_val(static_cast<Sz>(row) * kProjInT + static_cast<Sz>(tid), v);
    } else if (a.kind == 3) {
        if (tid >= kProjInE)
            return;
        const int b = row / a.max_ev;
        const int ev = row - b * a.max_ev;
        float v = 0.0F;
        if (ev < a.ev_cnt[b]) {
            const Sz src_row = static_cast<Sz>(b) * kMaxEv + static_cast<Sz>(ev);
            const i32* c = a.cat + src_row * kEventCatW;
            if (tid < 8 * 8) {
                const int k = tid >> 3;
                const int d = tid & 7;
                const int id = c[kEmbE[k]] + kOffE[k];
                v = a.table[static_cast<Sz>(id) * 8U + static_cast<Sz>(d)];
            } else if (tid < 8 * 8 + 4) {
                v = static_cast<float>(c[kFlgE[tid - 64]]);
            } else {
                v = a.scl0[src_row];
            }
        }
        write_val(static_cast<Sz>(row) * kProjInE + static_cast<Sz>(tid), v);
    } else {
        if (tid >= kProjInC)
            return;
        const i32* c = a.cat + static_cast<Sz>(row) * kTransCatW;
        float v = 0.0F;
        if (tid < 16 * 8) {
            const int k = tid >> 3;
            const int d = tid & 7;
            const int id = c[kEmbC[k]] + kOffC[k];
            v = a.table[static_cast<Sz>(id) * 8U + static_cast<Sz>(d)];
        } else if (tid < 16 * 8 + 2) {
            v = static_cast<float>(c[kFlgC[tid - 128]]);
        } else if (tid < 16 * 8 + 8) {
            v = a.scl0[static_cast<Sz>(row) * 6U + static_cast<Sz>(tid - 130)];
        } else {
            v = a.scl1[static_cast<Sz>(row) * 8U + static_cast<Sz>(tid - 136)];
        }
        write_val(static_cast<Sz>(row) * kProjInC + static_cast<Sz>(tid), v);
    }
}

struct ScatterInitH0Args {
    const float* g_out;  // [B, 256]
    const float* p_out;  // [B*4, 256]
    const float* t_out;  // [B*34, 256]
    const float* e_out;  // [B*max_ev, 256]
    const float* bg;
    const float* bp;
    const float* bt;
    const float* be;
    const i32* ev_cnt;
    float* h0_out;  // [B, S, 256]
    int B;
    int max_ev;
    bool bf16_round;
};

__global__ void __launch_bounds__(256, 4) eps_scatter_h0_kernel(ScatterInitH0Args a) {
    const int S = kFixed + a.max_ev;
    const int bs = static_cast<int>(blockIdx.x);
    if (bs >= a.B * S)
        return;
    const int b = bs / S;
    const int s = bs - b * S;
    const int c = static_cast<int>(threadIdx.x);
    float v = 0.0F;
    if (s == 0) {
        v = a.g_out[static_cast<Sz>(b) * kHidden + static_cast<Sz>(c)] + a.bg[c];
    } else if (s < 5) {
        v = a.p_out
                [(static_cast<Sz>(b) * 4U + static_cast<Sz>(s - 1)) * kHidden +
                 static_cast<Sz>(c)] +
            a.bp[c];
    } else if (s < kFixed) {
        v = a.t_out
                [(static_cast<Sz>(b) * 34U + static_cast<Sz>(s - 5)) * kHidden +
                 static_cast<Sz>(c)] +
            a.bt[c];
    } else {
        const int ev = s - kFixed;
        if (ev < a.ev_cnt[b]) {
            v = a.e_out
                    [(static_cast<Sz>(b) * static_cast<Sz>(a.max_ev) + static_cast<Sz>(ev)) *
                         kHidden +
                     static_cast<Sz>(c)] +
                a.be[c];
        }
    }
    a.h0_out[static_cast<Sz>(bs) * kHidden + static_cast<Sz>(c)] = v;
}

struct RmsNormArgs {
    const float* x;  // [rows, 256]
    const float* gain;  // [256]
    float* out_f32;  // optional [rows, 256]
    Bf16* out_bf16;  // optional [rows, 256]
    int rows;
    bool bf16_round;
};

__global__ void __launch_bounds__(256, 4) eps_rmsnorm_256_kernel(RmsNormArgs a) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= a.rows)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const float v = a.x[static_cast<Sz>(row) * kHidden + static_cast<Sz>(c)];
    float sq = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    __shared__ float s_w[8];
    if ((c & 31) == 0) {
        s_w[c >> 5] = sq;
    }
    __syncthreads();
    float tot = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w)
        tot += s_w[w];
    const float inv = rsqrtf(tot * (1.0F / 256.0F) + 1.0e-5F);
    const float y = v * inv * a.gain[c];
    const Sz idx = static_cast<Sz>(row) * kHidden + static_cast<Sz>(c);
    if (a.out_f32 != nullptr)
        a.out_f32[idx] = y;
    if (a.out_bf16 != nullptr)
        a.out_bf16[idx] = __float2bfloat16(y);
}

struct BiasResRmsNormArgs {
    const float* y;  // [rows, 256]
    const float* bias;  // optional [256]
    float* res;  // [rows, 256] (in-place updated if write_res)
    const float* gain;  // [256]
    float* out_f32;  // optional [rows, 256]
    Bf16* out_bf16;  // optional [rows, 256]
    float* copy_fixed_opt;  // optional [B, 39, 256]
    int rows;
    int s_stride;  // S when copy_fixed_opt != nullptr, else 0
    bool write_res;
};

// Fused (y + bias + res -> res) + optional fixed-39 extract + RMSNorm -> (out_f32, out_bf16)!
__global__ void __launch_bounds__(256, 4) eps_bias_res_rmsnorm_256_kernel(BiasResRmsNormArgs a) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= a.rows)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const Sz idx = static_cast<Sz>(row) * kHidden + static_cast<Sz>(c);
    float v = a.y[idx] + a.res[idx];
    if (a.bias != nullptr)
        v += a.bias[c];
    if (a.write_res)
        a.res[idx] = v;
    if (a.copy_fixed_opt != nullptr && a.s_stride > 0) {
        const int b = row / a.s_stride;
        const int s = row - b * a.s_stride;
        if (s < kFixed) {
            a.copy_fixed_opt
                [(static_cast<Sz>(b) * kFixed + static_cast<Sz>(s)) * kHidden +
                 static_cast<Sz>(c)] = v;
        }
    }
    float sq = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    __shared__ float s_w[8];
    if ((c & 31) == 0) {
        s_w[c >> 5] = sq;
    }
    __syncthreads();
    float tot = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w)
        tot += s_w[w];
    const float inv = rsqrtf(tot * (1.0F / 256.0F) + 1.0e-5F);
    const float ny = v * inv * a.gain[c];
    if (a.out_f32 != nullptr)
        a.out_f32[idx] = ny;
    if (a.out_bf16 != nullptr)
        a.out_bf16[idx] = __float2bfloat16(ny);
}

struct AddBiasArgs {
    float* y;  // [rows, cols]
    const float* bias;  // [cols]
    float* res_opt;  // optional [rows, cols]
    Bf16* out_bf16_opt;  // optional [rows, cols]
    int rows;
    int cols;
    bool apply_silu;
    bool bf16_round;
    bool write_to_res;
};

__global__ void __launch_bounds__(256, 4) eps_bias_act_res_kernel(AddBiasArgs a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz tot = static_cast<Sz>(a.rows) * static_cast<Sz>(a.cols);
    if (idx >= tot)
        return;
    const int col = static_cast<int>(idx % static_cast<Sz>(a.cols));
    float v = a.y[idx] + ((a.bias != nullptr) ? a.bias[col] : 0.0F);
    if (a.apply_silu)
        v = silu_f32(v);
    if (a.res_opt != nullptr)
        v += a.res_opt[idx];
    if (a.write_to_res && a.res_opt != nullptr) {
        a.res_opt[idx] = v;
    } else {
        a.y[idx] = v;
    }
    if (a.out_bf16_opt != nullptr) {
        a.out_bf16_opt[idx] = __float2bfloat16(v);
    }
}

struct RelAttnArgs {
    const float* qkv;  // [B, S, 384] (Q=0..127, K=128..255, V=256..383)
    const float* qkv_bias;  // [384]
    const float* rel_table;  // [112, 8]
    const i16* rel_codes;  // [B, kMaxSeq, kMaxSeq, 2]
    const i32* ev_cnt;  // [B]
    float* out_f32;  // [B, Q_len, 128]
    Bf16* out_bf16;  // optional [B, Q_len, 128]
    int B;
    int Q_len;
    int S;
};

// Flash-style 8xQ-tiled SMEM K/V + lane-0 rel_bias broadcast 7-nibble relational self-attention!
// Grid: B * ceil(Q_len / 8), Block: (128, 2) = 256 threads (2 groups x 4 queries share 8-row K/V!).
// Shared memory: 11.5 KB -> 6 blocks/SM, STACK: 0, exact FP32 accumulation.
__global__ void __launch_bounds__(256, 4) eps_rel_attn_kernel(RelAttnArgs a) {
    constexpr int kTileK = 8;
    const int q_tiles = (a.Q_len + 7) >> 3;
    const int bqt = static_cast<int>(blockIdx.x);
    if (bqt >= a.B * q_tiles)
        return;
    const int b = bqt / q_tiles;
    const int qt = bqt - b * q_tiles;
    const int tid = static_cast<int>(threadIdx.x);  // 0..127 (8 heads x 16 dim)
    const int gy = static_cast<int>(threadIdx.y);  // 0..1
    const int lin_tid = (gy << 7) | tid;  // 0..255
    const int h = tid >> 4;  // 0..7
    const int head_lane = tid & 15;
    const int warp_head_root = tid & 16;

    const int q0 = qt * 8 + gy * 4;
    const int q1 = q0 + 1;
    const int q2 = q0 + 2;
    const int q3 = q0 + 3;
    const bool has_q0 = (q0 < a.Q_len);
    const bool has_q1 = (q1 < a.Q_len);
    const bool has_q2 = (q2 < a.Q_len);
    const bool has_q3 = (q3 < a.Q_len);

    __shared__ float s_rel[112 * 8];
    __shared__ float s_k[kTileK][kAttnDim];
    __shared__ float s_v[kTileK][kAttnDim];
    for (int i = lin_tid; i < 112 * 8; i += 256) {
        s_rel[i] = a.rel_table[i];
    }
    __syncthreads();

    const int valid_len = kFixed + a.ev_cnt[b];
    const int k_lim = (valid_len < a.S) ? valid_len : a.S;
    const Sz b_seq_base = static_cast<Sz>(b) * static_cast<Sz>(a.S);
    const float q_bias = a.qkv_bias[tid];
    const float k_bias = a.qkv_bias[128 + tid];
    const float v_bias = a.qkv_bias[256 + tid];

    const float qv0 = has_q0
        ? (a.qkv[(b_seq_base + static_cast<Sz>(q0)) * 384U + static_cast<Sz>(tid)] + q_bias)
        : 0.0F;
    const float qv1 = has_q1
        ? (a.qkv[(b_seq_base + static_cast<Sz>(q1)) * 384U + static_cast<Sz>(tid)] + q_bias)
        : 0.0F;
    const float qv2 = has_q2
        ? (a.qkv[(b_seq_base + static_cast<Sz>(q2)) * 384U + static_cast<Sz>(tid)] + q_bias)
        : 0.0F;
    const float qv3 = has_q3
        ? (a.qkv[(b_seq_base + static_cast<Sz>(q3)) * 384U + static_cast<Sz>(tid)] + q_bias)
        : 0.0F;

    // Only lanes 0..3 of each 16-thread head hold their assigned query's rel_codes row pointer!
    // Cuts 64-bit pointer register pressure by 4x AND parallelizes the 4x 7-nibble rel_bias lookups!
    const int my_q = (head_lane == 0)
        ? q0
        : ((head_lane == 1) ? q1 : ((head_lane == 2) ? q2 : ((head_lane == 3) ? q3 : -1)));
    const bool my_q_valid = (my_q >= 0 && my_q < a.Q_len);
    const u32* my_r_row = my_q_valid
        ? reinterpret_cast<const u32*>(
              a.rel_codes + ((static_cast<Sz>(b) * kMaxSeq + static_cast<Sz>(my_q)) * kMaxSeq) * 2U
          )
        : nullptr;

    float m0 = -1.0e30F, l0 = 0.0F, acc0 = 0.0F;
    float m1 = -1.0e30F, l1 = 0.0F, acc1 = 0.0F;
    float m2 = -1.0e30F, l2 = 0.0F, acc2 = 0.0F;
    float m3 = -1.0e30F, l3 = 0.0F, acc3 = 0.0F;

    auto rel_bias = [&](u32 pk) -> float {
        const int s0 = static_cast<int>(pk & 0xFU);
        const int s1 = static_cast<int>((pk >> 4U) & 0xFU);
        const int s2 = static_cast<int>((pk >> 8U) & 0xFU);
        const int s3 = static_cast<int>((pk >> 12U) & 0xFU);
        const int s4 = static_cast<int>((pk >> 16U) & 0xFU);
        const int s5 = static_cast<int>((pk >> 20U) & 0xFU);
        const int s6 = static_cast<int>((pk >> 24U) & 0xFU);
        return s_rel[(0 + s0) * 8 + h] + s_rel[(16 + s1) * 8 + h] + s_rel[(32 + s2) * 8 + h] +
            s_rel[(48 + s3) * 8 + h] + s_rel[(64 + s4) * 8 + h] + s_rel[(80 + s5) * 8 + h] +
            s_rel[(96 + s6) * 8 + h];
    };

    for (int k0 = 0; k0 < k_lim; k0 += kTileK) {
        const int lim_t = ((k_lim - k0) < kTileK) ? (k_lim - k0) : kTileK;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int tk = (st << 1) | gy;
            if (tk < lim_t) {
                const Sz k_base = (b_seq_base + static_cast<Sz>(k0 + tk)) * 384U;
                s_k[tk][tid] = a.qkv[k_base + 128U + static_cast<Sz>(tid)] + k_bias;
                s_v[tk][tid] = a.qkv[k_base + 256U + static_cast<Sz>(tid)] + v_bias;
            }
        }
        __syncthreads();

        if (has_q0) {
            for (int tk = 0; tk < lim_t; ++tk) {
                const float kv = s_k[tk][tid];
                const float vv = s_v[tk][tid];
                float d0 = qv0 * kv;
                float d1 = qv1 * kv;
                float d2 = qv2 * kv;
                float d3 = qv3 * kv;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    d0 += __shfl_xor_sync(0xFFFFFFFFU, d0, off);
                    d1 += __shfl_xor_sync(0xFFFFFFFFU, d1, off);
                    d2 += __shfl_xor_sync(0xFFFFFFFFU, d2, off);
                    d3 += __shfl_xor_sync(0xFFFFFFFFU, d3, off);
                }
                const float my_rb = my_q_valid ? rel_bias(my_r_row[k0 + tk]) : 0.0F;
                const float rb0 = __shfl_sync(0xFFFFFFFFU, my_rb, warp_head_root + 0);
                const float rb1 = __shfl_sync(0xFFFFFFFFU, my_rb, warp_head_root + 1);
                const float rb2 = __shfl_sync(0xFFFFFFFFU, my_rb, warp_head_root + 2);
                const float rb3 = __shfl_sync(0xFFFFFFFFU, my_rb, warp_head_root + 3);

                auto upd = [&](float d, float rb, float& m, float& l, float& acc) {
                    const float lg = fmaf(d, 0.25F, rb);
                    const float nm = fmaxf(m, lg);
                    const float al = __expf(m - nm);
                    const float p = __expf(lg - nm);
                    l = fmaf(l, al, p);
                    acc = fmaf(acc, al, p * vv);
                    m = nm;
                };
                upd(d0, rb0, m0, l0, acc0);
                if (has_q1)
                    upd(d1, rb1, m1, l1, acc1);
                if (has_q2)
                    upd(d2, rb2, m2, l2, acc2);
                if (has_q3)
                    upd(d3, rb3, m3, l3, acc3);
            }
        }
        __syncthreads();
    }

    auto emit = [&](int q, float acc, float l) {
        const float out = (l > 0.0F) ? (acc / l) : 0.0F;
        const Sz dst =
            (static_cast<Sz>(b) * static_cast<Sz>(a.Q_len) + static_cast<Sz>(q)) * kAttnDim +
            static_cast<Sz>(tid);
        if (a.out_f32 != nullptr)
            a.out_f32[dst] = out;
        if (a.out_bf16 != nullptr)
            a.out_bf16[dst] = __float2bfloat16(out);
    };
    if (has_q0)
        emit(q0, acc0, l0);
    if (has_q1)
        emit(q1, acc1, l1);
    if (has_q2)
        emit(q2, acc2, l2);
    if (has_q3)
        emit(q3, acc3, l3);
}

struct GatherTileStateArgs {
    const float* states;  // [B, 39, 256]
    const i32* trans_cat;  // [T_tot, 18]
    const i32* trans_batch;  // [T_tot]
    float* out_f32;  // [T_tot, 256]
    Bf16* out_bf16;  // optional [T_tot, 256]
    int T_tot;
};

__global__ void __launch_bounds__(256, 4) eps_gather_tile_state_kernel(GatherTileStateArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= a.T_tot)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const i32* tc = a.trans_cat + static_cast<Sz>(t) * kTransCatW;
    const int tid = (tc[3] > 0) ? tc[3] : tc[1];  // CALL_DISCARD else MAIN_TILE (0..34)
    float v = 0.0F;
    if (tid > 0 && tid <= 34) {
        const int b = a.trans_batch[t];
        v = a.states
                [(static_cast<Sz>(b) * kFixed + static_cast<Sz>(4 + tid)) * kHidden +
                 static_cast<Sz>(c)];
    }
    const Sz idx = static_cast<Sz>(t) * kHidden + static_cast<Sz>(c);
    if (a.out_f32 != nullptr)
        a.out_f32[idx] = v;
    if (a.out_bf16 != nullptr)
        a.out_bf16[idx] = __float2bfloat16(v);
}

struct CandCrossAttnArgs {
    const float* q_cand;  // [T_tot, 128]
    const float* q_bias;  // [128]
    const float* kv_fixed;  // [B, 39, 256]
    const float* kv_bias;  // [256]
    const float* code_key;  // [109, 128]
    const float* code_val;  // [109, 128]
    const i32* trans_code;  // [T_tot, 39]
    const i32* trans_batch;  // [T_tot]
    float* out_f32;  // [T_tot, 128]
    Bf16* out_bf16;  // optional [T_tot, 128]
    int T_tot;
    bool bf16_round;
};

// 1 block (128 threads = 8 heads x 16 dim) per transition -> Flash cross-attention over 39 fixed!
__global__ void __launch_bounds__(128, 6) eps_cand_cross_attn_kernel(CandCrossAttnArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= a.T_tot)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const int b = a.trans_batch[t];

    const float qb = a.q_bias[tid];
    const float kb = a.kv_bias[tid];
    const float vb = a.kv_bias[128 + tid];
    const float qv = a.q_cand[static_cast<Sz>(t) * kAttnDim + static_cast<Sz>(tid)] + qb;

    const i32* tcodes = a.trans_code + static_cast<Sz>(t) * kFixed;
    float m_max = -1.0e30F;
    float l_sum = 0.0F;
    float acc_v = 0.0F;

    for (int k = 0; k < kFixed; ++k) {
        const Sz kv_base = (static_cast<Sz>(b) * kFixed + static_cast<Sz>(k)) * 256U;
        const int code = tcodes[k];
        const float kv = a.kv_fixed[kv_base + static_cast<Sz>(tid)] + kb +
            a.code_key[static_cast<Sz>(code) * kAttnDim + static_cast<Sz>(tid)];
        const float vv = a.kv_fixed[kv_base + 128U + static_cast<Sz>(tid)] + vb +
            a.code_val[static_cast<Sz>(code) * kAttnDim + static_cast<Sz>(tid)];
        float dot = qv * kv;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, off);
        }
        const float logit = dot * 0.25F;
        const float new_m = fmaxf(m_max, logit);
        const float alpha = __expf(m_max - new_m);
        const float p = __expf(logit - new_m);
        l_sum = fmaf(l_sum, alpha, p);
        acc_v = fmaf(acc_v, alpha, p * vv);
        m_max = new_m;
    }

    const float out = (l_sum > 0.0F) ? (acc_v / l_sum) : 0.0F;
    const Sz dst = static_cast<Sz>(t) * kAttnDim + static_cast<Sz>(tid);
    if (a.out_f32 != nullptr)
        a.out_f32[dst] = out;
    if (a.out_bf16 != nullptr)
        a.out_bf16[dst] = __float2bfloat16(out);
}

struct DiscardValArgs {
    const float* u_hid;  // [T_tot, 256]
    const float* u_bias;  // [256]
    const float* dv_out;  // [256]
    const float* dv_exact;  // [8]
    const float* disc_exact;  // [T_tot, 8]
    float* B_out;  // [T_tot]
    int T_tot;
    bool bf16_round;
};

__global__ void __launch_bounds__(256, 4) eps_discard_value_kernel(DiscardValArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= a.T_tot)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const float u = a.u_hid[static_cast<Sz>(t) * kHidden + static_cast<Sz>(c)] + a.u_bias[c];
    float prod = silu_f32(u) * a.dv_out[c];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_xor_sync(0xFFFFFFFFU, prod, off);
    }
    __shared__ float s_w[8];
    if ((c & 31) == 0)
        s_w[c >> 5] = prod;
    __syncthreads();
    if (c == 0) {
        float val = 0.0F;
        for (int w = 0; w < 8; ++w)
            val += s_w[w];
        const float* ex = a.disc_exact + static_cast<Sz>(t) * 8U;
        for (int i = 0; i < 8; ++i)
            val += ex[i] * a.dv_exact[i];
        a.B_out[t] = val;
    }
}

struct PrepGatesArgs {
    const float* z_fp32;  // [T_tot, 256]
    const float* B_val;  // [T_tot]
    const float* states;  // [B, 39, 256]
    const float* gate_norm;  // [256]
    const i32* trans_off;  // [B]
    const i32* act_off;  // [B]
    const i32* act_cnt;  // [B]
    const i32* action_col;  // [A_tot, 6]
    float* g_in_f32;  // [A_tot, 768]
    Bf16* g_in_bf16;  // optional [A_tot, 768]
    int B;
    bool bf16_round;
};

// 1 block (256 threads) per active lane b -> builds [RMSNorm(chosen), RMSNorm(base), states[b,0]]!
__global__ void __launch_bounds__(256, 4) eps_prep_gates_kernel(PrepGatesArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.B)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const int toff = a.trans_off[b];
    const int aoff = a.act_off[b];
    const int acnt = a.act_cnt[b];
    if (acnt <= 0)
        return;

    __shared__ float s_bar[kHidden];
    __shared__ float s_w[8];
    __shared__ float s_inv;

    // 1. Compute `bar`: softmax(B / 0.01) over unique representative DISCARD (role == 0) transitions!
    float bar_v = 0.0F;
    {
        float max_b = -1.0e30F;
        int n_disc = 0;
        for (int ai = 0; ai < acnt; ++ai) {
            const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
            if (col[3] == 0 && col[5] == ai) {
                const float bv = a.B_val[toff + col[1]];
                if (bv > max_b)
                    max_b = bv;
                ++n_disc;
            }
        }
        if (n_disc == 1) {
            for (int ai = 0; ai < acnt; ++ai) {
                const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
                if (col[3] == 0 && col[5] == ai) {
                    bar_v = a.z_fp32[static_cast<Sz>(toff + col[1]) * kHidden + static_cast<Sz>(c)];
                    break;
                }
            }
        } else if (n_disc > 1) {
            float sum_w = 0.0F;
            float num = 0.0F;
            for (int ai = 0; ai < acnt; ++ai) {
                const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
                if (col[3] == 0 && col[5] == ai) {
                    const float w = expf((a.B_val[toff + col[1]] - max_b) * 100.0F);
                    sum_w += w;
                    num +=
                        w * a.z_fp32[static_cast<Sz>(toff + col[1]) * kHidden + static_cast<Sz>(c)];
                }
            }
            bar_v = (sum_w > 0.0F) ? (num / sum_w) : 0.0F;
        }
    }
    s_bar[c] = bar_v;
    __syncthreads();

    auto rms_norm_val = [&](float v) -> float {
        float sq = v * v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
        if ((c & 31) == 0)
            s_w[c >> 5] = sq;
        __syncthreads();
        if (c == 0) {
            float tot = 0.0F;
            for (int w = 0; w < 8; ++w)
                tot += s_w[w];
            s_inv = rsqrtf(tot * (1.0F / 256.0F) + 1.0e-5F);
        }
        __syncthreads();
        const float y = v * s_inv * a.gate_norm[c];
        return y;
    };

    const float bar_norm = rms_norm_val(s_bar[c]);
    const float st0 = a.states[(static_cast<Sz>(b) * kFixed) * kHidden + static_cast<Sz>(c)];

    for (int ai = 0; ai < acnt; ++ai) {
        const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
        const int role = col[3];
        if (role < 1 || role > 6)
            continue;
        const int rep = col[5];
        const i32* rcol = a.action_col + static_cast<Sz>(aoff + rep) * 6U;
        const int first_t = toff + rcol[1];
        const int cnt_t = rcol[2];

        // chosen[ai]: temperature-0.01 softmax pool over [first_t, first_t + cnt_t)
        float chosen_v = 0.0F;
        if (cnt_t == 1) {
            chosen_v = a.z_fp32[static_cast<Sz>(first_t) * kHidden + static_cast<Sz>(c)];
        } else if (cnt_t > 1) {
            float mb = -1.0e30F;
            for (int k = 0; k < cnt_t; ++k) {
                const float bv = a.B_val[first_t + k];
                if (bv > mb)
                    mb = bv;
            }
            float sw = 0.0F, num = 0.0F;
            for (int k = 0; k < cnt_t; ++k) {
                const float w = expf((a.B_val[first_t + k] - mb) * 100.0F);
                sw += w;
                num += w * a.z_fp32[static_cast<Sz>(first_t + k) * kHidden + static_cast<Sz>(c)];
            }
            chosen_v = (sw > 0.0F) ? (num / sw) : 0.0F;
        }
        const float ch_norm = rms_norm_val(chosen_v);

        float b_norm = bar_norm;
        if (role == 1 || role == 2 || role == 5) {
            const int base_ai = col[4];
            float bv = 0.0F;
            if (base_ai >= 0 && base_ai < acnt) {
                const int base_rep = a.action_col[static_cast<Sz>(aoff + base_ai) * 6U + 5U];
                const int base_t = toff + a.action_col[static_cast<Sz>(aoff + base_rep) * 6U + 1U];
                bv = a.z_fp32[static_cast<Sz>(base_t) * kHidden + static_cast<Sz>(c)];
            }
            b_norm = rms_norm_val(bv);
        }

        const Sz row = static_cast<Sz>(aoff + ai) * 768U;
        if (a.g_in_bf16 != nullptr) {
            a.g_in_bf16[row + static_cast<Sz>(c)] = __float2bfloat16(ch_norm);
            a.g_in_bf16[row + 256U + static_cast<Sz>(c)] = __float2bfloat16(b_norm);
            a.g_in_bf16[row + 512U + static_cast<Sz>(c)] = __float2bfloat16(st0);
        } else {
            a.g_in_f32[row + static_cast<Sz>(c)] = ch_norm;
            a.g_in_f32[row + 256U + static_cast<Sz>(c)] = b_norm;
            a.g_in_f32[row + 512U + static_cast<Sz>(c)] = st0;
        }
    }
}

struct GateDeltaArgs {
    const float* g_hid;  // [A_tot, 256]
    const float* g_hid_bias;  // [256]
    const float* kind_off;  // [6, 256]
    const float* exact_proj;  // [6, 256, 10]
    const float* g_out;  // [6, 256]
    const float* g_out_bias;  // [6]
    const float* exact_out;  // [6, 10]
    const i32* action_col;  // [A_tot, 6]
    const float* action_exact;  // [A_tot, 10]
    float* delta_out;  // [A_tot]
    int A_tot;
    bool bf16_round;
};

__global__ void __launch_bounds__(256, 4) eps_gate_delta_kernel(GateDeltaArgs a) {
    const int ai = static_cast<int>(blockIdx.x);
    if (ai >= a.A_tot)
        return;
    const int role = a.action_col[static_cast<Sz>(ai) * 6U + 3U];
    if (role < 1 || role > 6)
        return;
    const int kind = role - 1;
    const int c = static_cast<int>(threadIdx.x);

    float u = a.g_hid[static_cast<Sz>(ai) * kHidden + static_cast<Sz>(c)] + a.g_hid_bias[c];
    u += a.kind_off[static_cast<Sz>(kind) * kHidden + static_cast<Sz>(c)];

    const float* ex = a.action_exact + static_cast<Sz>(ai) * 10U;
    const float* ep = a.exact_proj + (static_cast<Sz>(kind) * kHidden + static_cast<Sz>(c)) * 10U;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        u = fmaf(ep[i], ex[i], u);
    }
    float prod = silu_f32(u) * a.g_out[static_cast<Sz>(kind) * kHidden + static_cast<Sz>(c)];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        prod += __shfl_xor_sync(0xFFFFFFFFU, prod, off);
    __shared__ float s_w[8];
    if ((c & 31) == 0)
        s_w[c >> 5] = prod;
    __syncthreads();
    if (c == 0) {
        float d = a.g_out_bias[kind];
        for (int w = 0; w < 8; ++w)
            d += s_w[w];
        const float* eo = a.exact_out + static_cast<Sz>(kind) * 10U;
        for (int i = 0; i < 10; ++i)
            d += eo[i] * ex[i];
        a.delta_out[ai] = d;
    }
}

struct ComposeGreedyArgs {
    const float* B_val;
    const float* delta_val;
    const float* prior;
    const i32* trans_off;
    const i32* act_off;
    const i32* act_cnt;
    const i32* action_col;
    const i32* act_mahcu_id;
    const int* active_lanes;
    const u8* is_trivial;
    const i32* trivial_mahcu_act;
    float* scores_out;
    i32* chosen_idx_out;
    i32* mahcu_actions_out;
    int B;
};

__global__ void __launch_bounds__(128, 4) eps_compose_greedy_kernel(ComposeGreedyArgs a) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= a.B)
        return;
    if (a.is_trivial != nullptr && a.is_trivial[b] != 0U) {
        if (a.chosen_idx_out != nullptr)
            a.chosen_idx_out[b] = 0;
        if (a.mahcu_actions_out != nullptr && a.active_lanes != nullptr) {
            a.mahcu_actions_out[a.active_lanes[b]] = a.trivial_mahcu_act[b];
        }
        return;
    }

    const int toff = a.trans_off[b];
    const int aoff = a.act_off[b];
    const int acnt = a.act_cnt[b];
    if (acnt <= 0)
        return;

    // Pass 1: score DISCARD (0), RIICHI (1), CALL (2), RON (5), PASS (7) and compute `peak`!
    float peak = -1.0e30F;
    bool has_peak = false;
    for (int ai = 0; ai < acnt; ++ai) {
        const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
        const int role = col[3];
        float sc = 0.0F;
        if (role == 0) {
            const int rep = col[5];
            const int t0 = toff + a.action_col[static_cast<Sz>(aoff + rep) * 6U + 1U];
            sc = a.B_val[t0];
            if (sc > peak)
                peak = sc;
            has_peak = true;
        } else if (role == 1) {
            const int base_ai = col[4];
            const int base_rep = a.action_col[static_cast<Sz>(aoff + base_ai) * 6U + 5U];
            const int bt = toff + a.action_col[static_cast<Sz>(aoff + base_rep) * 6U + 1U];
            sc = a.B_val[bt] + a.delta_val[aoff + ai];
            if (sc > peak)
                peak = sc;
            has_peak = true;
        } else if (role == 2 || role == 5) {
            sc = a.delta_val[aoff + ai];
        } else if (role == 7) {
            sc = 0.0F;
        }
        a.scores_out[aoff + ai] = sc;
    }
    const float peak_val = has_peak ? peak : 0.0F;

    // Pass 2: score turn gates KAN (3), TSUMO (4), KYUSHU (6) and pick Greedy.argmax!
    int best_i = 0;
    float best_s = -1.0e30F;
    float best_p = -1.0e30F;
    for (int ai = 0; ai < acnt; ++ai) {
        const int role = a.action_col[static_cast<Sz>(aoff + ai) * 6U + 3U];
        float sc = a.scores_out[aoff + ai];
        if (role == 3 || role == 4 || role == 6) {
            sc = peak_val + a.delta_val[aoff + ai];
            a.scores_out[aoff + ai] = sc;
        }
        const float pr = a.prior[aoff + ai];
        if (ai == 0 || sc > best_s || (sc == best_s && pr > best_p)) {
            best_i = ai;
            best_s = sc;
            best_p = pr;
        }
    }
    if (a.chosen_idx_out != nullptr) {
        a.chosen_idx_out[b] = best_i;
    }
    if (a.mahcu_actions_out != nullptr && a.active_lanes != nullptr && a.act_mahcu_id != nullptr) {
        a.mahcu_actions_out[a.active_lanes[b]] = a.act_mahcu_id[aoff + best_i];
    }
}

struct CastF32Bf16Args {
    const float* src;
    Bf16* dst;
    Sz n;
};

__global__ void __launch_bounds__(256, 4) eps_cast_f32_bf16_kernel(CastF32Bf16Args a) {
    const Sz i = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (i < a.n)
        a.dst[i] = __float2bfloat16(a.src[i]);
}

}  // namespace

struct EpsilonNetWeights {
    struct LinW {
        float* f32 = nullptr;
        Bf16* bf16 = nullptr;
        float* bias = nullptr;
    };

    struct EncW {
        float* attn_norm = nullptr;
        LinW qkv{};
        float* rel = nullptr;
        LinW out{};
        float* ffn_norm = nullptr;
        LinW up{};
        LinW down{};
    };

    float* tabG = nullptr;
    LinW projG{};
    float* tabP = nullptr;
    LinW projP{};
    float* tabT = nullptr;
    LinW projT{};
    float* tabE = nullptr;
    LinW projE{};

    EncW enc[2]{};
    float* final_gain = nullptr;

    float* cand_tab = nullptr;
    LinW cand_proj{};
    LinW cand_tile_entry{};
    float* cand_qnorm = nullptr;
    LinW cand_q{};
    LinW cand_kv{};
    float* cand_code_k = nullptr;
    float* cand_code_v = nullptr;
    LinW cand_out{};
    float* cand_ffn_norm = nullptr;
    LinW cand_up{};
    LinW cand_down{};

    float* dv_norm = nullptr;
    LinW dv_hid{};
    float* dv_out = nullptr;
    float* dv_exact = nullptr;

    float* g_norm = nullptr;
    LinW g_hid{};
    float* g_kind_off = nullptr;
    float* g_exact_proj = nullptr;
    float* g_out = nullptr;
    float* g_out_bias = nullptr;
    float* g_exact_out = nullptr;

    std::vector<void*> allocs;

    ~EpsilonNetWeights() {
        for (void* p : allocs) {
            if (p != nullptr)
                (void)cudaFree(p);
        }
    }

    float* upload(const std::vector<float>& v) {
        float* d = nullptr;
        ck(cudaMalloc(&d, v.size() * sizeof(float)), "eps malloc w");
        allocs.push_back(d);
        ck(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "eps h2d w");
        return d;
    }

    Bf16* to_bf16(const float* src, Sz n) {
        Bf16* d = nullptr;
        ck(cudaMalloc(&d, n * sizeof(Bf16)), "eps malloc bf16");
        allocs.push_back(d);
        const unsigned int blks = static_cast<unsigned int>((n + 255U) / 256U);
        eps_cast_f32_bf16_kernel<<<blks, 256U>>>({src, d, n});
        return d;
    }

    void load(const std::string& path, bool need_bf16) {
        DjlReader r(path);
        auto up_mat = [&](const char* nm, Sz n, bool mk_bf16) -> LinW {
            LinW lw{};
            lw.f32 = upload(r.read_param(nm, n));
            if (mk_bf16)
                lw.bf16 = to_bf16(lw.f32, n);
            return lw;
        };
        auto up_vec = [&](const char* nm, Sz n) -> float* {
            return upload(r.read_param(nm, n));
        };

        // Root PrismNetwork
        r.read_block_header();
        // 1. stateEmbedding
        r.read_block_header();
        tabG = up_vec("tableG", 149U * 16U);
        projG = up_mat("projectG", 256U * kProjInG, need_bf16);
        projG.bias = up_vec("projectGBias", 256U);
        tabP = up_vec("tableP", 238U * 16U);
        projP = up_mat("projectP", 256U * kProjInP, need_bf16);
        projP.bias = up_vec("projectPBias", 256U);
        tabT = up_vec("tableT", 91U * 8U);
        projT = up_mat("projectT", 256U * kProjInT, need_bf16);
        projT.bias = up_vec("projectTBias", 256U);
        tabE = up_vec("tableE", 193U * 8U);
        projE = up_mat("projectE", 256U * kProjInE, need_bf16);
        projE.bias = up_vec("projectEBias", 256U);
        // 2 & 3. encoder0, encoder1
        for (int e = 0; e < 2; ++e) {
            r.read_block_header();
            enc[e].attn_norm = up_vec("attentionNorm", 256U);
            enc[e].qkv = up_mat("qkv", 384U * 256U, need_bf16);
            enc[e].qkv.bias = up_vec("qkvBias", 384U);
            enc[e].rel = up_vec("relation", 112U * 8U);
            enc[e].out = up_mat("output", 256U * 128U, need_bf16);
            enc[e].out.bias = up_vec("outputBias", 256U);
            enc[e].ffn_norm = up_vec("ffnNorm", 256U);
            enc[e].up = up_mat("up", 512U * 256U, need_bf16);
            enc[e].up.bias = up_vec("upBias", 512U);
            enc[e].down = up_mat("down", 256U * 512U, need_bf16);
            enc[e].down.bias = up_vec("downBias", 256U);
        }
        // 4. finalNorm
        r.read_block_header();
        final_gain = up_vec("gain", 256U);
        // 5. candidate
        r.read_block_header();
        cand_tab = up_vec("table", 255U * 8U);
        cand_proj = up_mat("project", 256U * kProjInC, need_bf16);
        cand_proj.bias = up_vec("projectBias", 256U);
        cand_tile_entry = up_mat("tileEntry", 256U * 256U, need_bf16);
        cand_qnorm = up_vec("queryNorm", 256U);
        cand_q = up_mat("query", 128U * 256U, need_bf16);
        cand_q.bias = up_vec("queryBias", 128U);
        cand_kv = up_mat("keyValue", 256U * 256U, need_bf16);
        cand_kv.bias = up_vec("keyValueBias", 256U);
        cand_code_k = up_vec("codeKey", kCandCodes * 128U);
        cand_code_v = up_vec("codeValue", kCandCodes * 128U);
        cand_out = up_mat("output", 256U * 128U, need_bf16);
        cand_out.bias = up_vec("outputBias", 256U);
        cand_ffn_norm = up_vec("ffnNorm", 256U);
        cand_up = up_mat("up", 512U * 256U, need_bf16);
        cand_up.bias = up_vec("upBias", 512U);
        cand_down = up_mat("down", 256U * 512U, need_bf16);
        cand_down.bias = up_vec("downBias", 256U);
        // 6. discardValue
        r.read_block_header();
        dv_norm = up_vec("norm", 256U);
        dv_hid = up_mat("hidden", 256U * 256U, need_bf16);
        dv_hid.bias = up_vec("hiddenBias", 256U);
        dv_out = up_vec("output", 256U);
        dv_exact = up_vec("exact", 8U);
        // 7. gates
        r.read_block_header();
        g_norm = up_vec("norm", 256U);
        g_hid = up_mat("hidden", 256U * 768U, need_bf16);
        g_hid.bias = up_vec("hiddenBias", 256U);
        g_kind_off = up_vec("kindOffset", kGateKinds * 256U);
        g_exact_proj = up_vec("exactProjection", kGateKinds * 256U * 10U);
        g_out = up_vec("output", kGateKinds * 256U);
        g_out_bias = up_vec("outputBias", kGateKinds);
        g_exact_out = up_vec("exactOutput", kGateKinds * 10U);
        if (need_bf16) {
            ck(cudaDeviceSynchronize(), "eps weights bf16 sync");
        }
    }
};

struct EpsilonNetWorkspace {
    cublasHandle_t cublas = nullptr;
    int max_b = 0;
    int max_t = 0;
    int max_a = 0;
    EpsilonPrecision prec = EpsilonPrecision::Bf16;

    float* pack_f32 = nullptr;
    Bf16* pack_bf16 = nullptr;
    float* g_out = nullptr;
    float* p_out = nullptr;
    float* t_out = nullptr;
    float* e_out = nullptr;
    float* h0 = nullptr;  // [B, kMaxSeq, 256]
    float* h_norm = nullptr;  // [B, kMaxSeq, 256]
    Bf16* h_norm_bf16 = nullptr;
    float* qkv = nullptr;  // [B, kMaxSeq, 384]
    float* attn_f32 = nullptr;  // [B, kMaxSeq, 128]
    Bf16* attn_bf16 = nullptr;
    float* ffn_mid = nullptr;  // [B, kMaxSeq, 512]
    Bf16* ffn_mid_bf16 = nullptr;
    float* h_fixed = nullptr;  // [B, 39, 256]
    float* states = nullptr;  // [B, 39, 256]
    Bf16* states_bf16 = nullptr;

    float* cand_start = nullptr;  // [max_t, 256]
    float* cand_tile = nullptr;  // [max_t, 256]
    Bf16* cand_tile_bf16 = nullptr;
    float* cand_q = nullptr;  // [max_t, 128]
    float* cand_kv = nullptr;  // [B, 39, 256]
    float* cand_attn = nullptr;  // [max_t, 128]
    Bf16* cand_attn_bf16 = nullptr;
    float* cand_ffn = nullptr;  // [max_t, 512]
    Bf16* cand_ffn_bf16 = nullptr;
    float* cand_z = nullptr;  // [max_t, 256]
    float* B_val = nullptr;  // [max_t]

    float* g_in_f32 = nullptr;  // [max_a, 768]
    Bf16* g_in_bf16 = nullptr;
    float* g_hid = nullptr;  // [max_a, 256]
    float* delta_val = nullptr;  // [max_a]

    std::vector<void*> allocs;

    void allocate(int max_batch, EpsilonPrecision p) {
        max_b = max_batch;
        max_t = max_batch * kMaxTransPerGame;
        max_a = max_batch * kMaxActPerGame;
        prec = p;
        ck_bl(cublasCreate(&cublas), "eps cublasCreate");
        const Sz b = static_cast<Sz>(max_b);
        const Sz mt = static_cast<Sz>(max_t);
        const Sz ma = static_cast<Sz>(max_a);
        const bool bf16 = (prec == EpsilonPrecision::Bf16);
        auto mal = [&](auto*& ptr, Sz n) {
            ck(cudaMalloc(&ptr, n * sizeof(*ptr)), "eps ws malloc");
            allocs.push_back(ptr);
        };
        const Sz max_pack = std::max<Sz>(
            {b * kProjInG,
             b * 4U * kProjInP,
             b * 34U * kProjInT,
             b * kMaxEv * kProjInE,
             mt * kProjInC}
        );
        if (bf16) {
            mal(pack_bf16, max_pack);
            mal(h_norm_bf16, std::max<Sz>(b * kMaxSeq, mt) * kHidden);
            mal(attn_bf16, b * kMaxSeq * kAttnDim);
            mal(ffn_mid_bf16, b * kMaxSeq * kFfn);
            mal(states_bf16, b * kFixed * kHidden);
            mal(cand_tile_bf16, mt * kHidden);
            mal(cand_attn_bf16, mt * kAttnDim);
            mal(cand_ffn_bf16, mt * kFfn);
        } else {
            mal(pack_f32, max_pack);
        }
        mal(g_in_f32, ma * 768U);
        mal(g_out, b * kHidden);
        mal(p_out, b * 4U * kHidden);
        mal(t_out, b * 34U * kHidden);
        mal(e_out, b * kMaxEv * kHidden);
        mal(h0, b * kMaxSeq * kHidden);
        mal(h_norm, std::max<Sz>(b * kMaxSeq, mt) * kHidden);
        mal(qkv, b * kMaxSeq * 384U);
        mal(attn_f32, b * kMaxSeq * kAttnDim);
        mal(ffn_mid, b * kMaxSeq * kFfn);
        mal(h_fixed, b * kFixed * kHidden);
        mal(states, b * kFixed * kHidden);
        mal(cand_start, mt * kHidden);
        mal(cand_tile, mt * kHidden);
        mal(cand_q, mt * kAttnDim);
        mal(cand_kv, b * kFixed * kHidden);
        mal(cand_attn, mt * kAttnDim);
        mal(cand_ffn, mt * kFfn);
        mal(cand_z, mt * kHidden);
        mal(B_val, mt);
        mal(g_hid, ma * kHidden);
        mal(delta_val, ma);
    }

    ~EpsilonNetWorkspace() {
        for (void* p : allocs) {
            if (p != nullptr)
                (void)cudaFree(p);
        }
        if (cublas != nullptr) {
            (void)cublasDestroy(cublas);
            cublas = nullptr;
        }
    }

    void gemm(
        int m_out,
        int n_rows,
        int k_in,
        const EpsilonNetWeights::LinW& w,
        const float* x_f32,
        const Bf16* x_bf16,
        float* y_f32,
        float beta = 0.0F
    ) {
        if (n_rows <= 0)
            return;
        const float alpha = 1.0F;
        if (prec == EpsilonPrecision::Bf16 && x_bf16 != nullptr && w.bf16 != nullptr) {
            ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w.bf16,
                    CUDA_R_16BF,
                    k_in,
                    x_bf16,
                    CUDA_R_16BF,
                    k_in,
                    &beta,
                    y_f32,
                    CUDA_R_32F,
                    m_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ),
                "eps gemm bf16"
            );
        } else {
            const bool use_tf32 =
                (prec == EpsilonPrecision::Tf32) || (prec == EpsilonPrecision::Bf16);
            const cublasComputeType_t ctype =
                use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F_PEDANTIC;
            const cublasGemmAlgo_t algo =
                use_tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
            ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w.f32,
                    CUDA_R_32F,
                    k_in,
                    x_f32,
                    CUDA_R_32F,
                    k_in,
                    &beta,
                    y_f32,
                    CUDA_R_32F,
                    m_out,
                    ctype,
                    algo
                ),
                "eps gemm f32"
            );
        }
    }
};

EpsilonNetWeights* create_epsilon_weights(const std::string& weights_bin, bool need_bf16) {
    auto* w = new EpsilonNetWeights();
    try {
        w->load(weights_bin, need_bf16);
    } catch (...) {
        delete w;
        throw;
    }
    return w;
}

void destroy_epsilon_weights(EpsilonNetWeights* w) {
    delete w;
}

EpsilonNetWorkspace* create_epsilon_workspace(int max_batch, EpsilonPrecision prec) {
    auto* ws = new EpsilonNetWorkspace();
    try {
        ws->allocate(max_batch, prec);
    } catch (...) {
        delete ws;
        throw;
    }
    return ws;
}

void destroy_epsilon_workspace(EpsilonNetWorkspace* ws) {
    delete ws;
}

void allocate_epsilon_batch_buf(EpsilonBatchDeviceBuf& buf, int max_batch) {
    buf = EpsilonBatchDeviceBuf{};
    buf.max_b = max_batch;
    buf.max_trans_tot = max_batch * kMaxTransPerGame;
    buf.max_act_tot = max_batch * kMaxActPerGame;
    const Sz b = static_cast<Sz>(max_batch);
    const Sz mt = static_cast<Sz>(buf.max_trans_tot);
    const Sz ma = static_cast<Sz>(buf.max_act_tot);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "eps batch buf malloc");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "eps batch buf memset");
    };
    mal(buf.active_lanes, b);
    mal(buf.active_count, 1U);
    mal(buf.meta_counters, 3U);
    buf.max_ev_len = buf.meta_counters + 0;
    buf.total_trans = buf.meta_counters + 1;
    buf.total_act = buf.meta_counters + 2;
    mal(buf.round_cat, b * kRoundCatW);
    mal(buf.round_scalar, b);
    mal(buf.seat_cat, b * 4U * kSeatCatW);
    mal(buf.seat_scalar, b * 4U * 2U);
    mal(buf.tile_cat, b * 34U * kTileCatW);
    mal(buf.event_cat, b * kMaxEv * kEventCatW);
    mal(buf.event_scalar, b * kMaxEv);
    mal(buf.event_count, b);
    mal(buf.relation_attr, b * kMaxSeq * 9U);
    mal(buf.rel_codes, b * kMaxSeq * kMaxSeq * 2U);
    mal(buf.trans_off, b);
    mal(buf.trans_cnt, b);
    mal(buf.trans_batch, mt);
    mal(buf.trans_cat, mt * kTransCatW);
    mal(buf.trans_scalar, mt * 6U);
    mal(buf.trans_code, mt * kFixed);
    mal(buf.discard_exact, mt * 8U);
    mal(buf.act_off, b);
    mal(buf.act_cnt, b);
    mal(buf.action_col, ma * 6U);
    mal(buf.action_exact, ma * 10U);
    mal(buf.prior, ma);
    mal(buf.act_mahcu_id, ma);
    mal(buf.act_scores, ma);
    mal(buf.chosen_idx, b);
    mal(buf.is_trivial, b);
    mal(buf.trivial_mahcu_act, b);
}

void free_epsilon_batch_buf(EpsilonBatchDeviceBuf& buf) {
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(buf.active_lanes);
    fr(buf.active_count);
    fr(buf.meta_counters);
    buf.max_ev_len = nullptr;
    buf.total_trans = nullptr;
    buf.total_act = nullptr;
    fr(buf.round_cat);
    fr(buf.round_scalar);
    fr(buf.seat_cat);
    fr(buf.seat_scalar);
    fr(buf.tile_cat);
    fr(buf.event_cat);
    fr(buf.event_scalar);
    fr(buf.event_count);
    fr(buf.relation_attr);
    fr(buf.rel_codes);
    fr(buf.trans_off);
    fr(buf.trans_cnt);
    fr(buf.trans_batch);
    fr(buf.trans_cat);
    fr(buf.trans_scalar);
    fr(buf.trans_code);
    fr(buf.discard_exact);
    fr(buf.act_off);
    fr(buf.act_cnt);
    fr(buf.action_col);
    fr(buf.action_exact);
    fr(buf.prior);
    fr(buf.act_mahcu_id);
    fr(buf.act_scores);
    fr(buf.chosen_idx);
    fr(buf.is_trivial);
    fr(buf.trivial_mahcu_act);
}

void run_epsilon_net_forward(
    const EpsilonNetWeights& w,
    EpsilonNetWorkspace& ws,
    const EpsilonForwardArgs& a,
    cudaStream_t stream
) {
    const int B = a.active_b;
    const int max_ev = a.max_ev;
    const int S = kFixed + max_ev;
    const int T_tot = a.total_trans;
    const int A_tot = a.total_act;
    if (B <= 0)
        return;
    const auto& buf = *a.buf;
    const bool bf16 = (ws.prec == EpsilonPrecision::Bf16);
    ck_bl(cublasSetStream(ws.cublas, stream), "eps setStream");

    auto bias_act_res = [&](float* y,
                            const float* bias,
                            float* res,
                            Bf16* out_bf,
                            int rows,
                            int cols,
                            bool silu,
                            bool write_to_res = false) {
        const Sz tot = static_cast<Sz>(rows) * static_cast<Sz>(cols);
        const unsigned int blks = static_cast<unsigned int>((tot + 255U) / 256U);
        if (blks == 0U)
            return;
        eps_bias_act_res_kernel<<<blks, 256U, 0U, stream>>>(
            {y, bias, res, out_bf, rows, cols, silu, bf16, write_to_res}
        );
    };

    // 1. State Token Embeddings (ROUND, SEAT, TILE, EVENT -> H0[B, S, 256])
    eps_pack_tokens_kernel<<<static_cast<unsigned int>(B), 256U, 0U, stream>>>(
        {buf.round_cat,
         w.tabG,
         buf.round_scalar,
         nullptr,
         ws.pack_f32,
         ws.pack_bf16,
         B,
         0,
         0,
         nullptr}
    );
    ws.gemm(kHidden, B, kProjInG, w.projG, ws.pack_f32, ws.pack_bf16, ws.g_out);

    eps_pack_tokens_kernel<<<static_cast<unsigned int>(B * 4), 256U, 0U, stream>>>(
        {buf.seat_cat,
         w.tabP,
         buf.seat_scalar,
         nullptr,
         ws.pack_f32,
         ws.pack_bf16,
         B * 4,
         1,
         0,
         nullptr}
    );
    ws.gemm(kHidden, B * 4, kProjInP, w.projP, ws.pack_f32, ws.pack_bf16, ws.p_out);

    eps_pack_tokens_kernel<<<static_cast<unsigned int>(B * 34), 128U, 0U, stream>>>(
        {buf.tile_cat, w.tabT, nullptr, nullptr, ws.pack_f32, ws.pack_bf16, B * 34, 2, 0, nullptr}
    );
    ws.gemm(kHidden, B * 34, kProjInT, w.projT, ws.pack_f32, ws.pack_bf16, ws.t_out);

    if (max_ev > 0) {
        eps_pack_tokens_kernel<<<static_cast<unsigned int>(B * max_ev), 128U, 0U, stream>>>(
            {buf.event_cat,
             w.tabE,
             buf.event_scalar,
             nullptr,
             ws.pack_f32,
             ws.pack_bf16,
             B * max_ev,
             3,
             max_ev,
             buf.event_count}
        );
        ws.gemm(kHidden, B * max_ev, kProjInE, w.projE, ws.pack_f32, ws.pack_bf16, ws.e_out);
    }

    eps_scatter_h0_kernel<<<static_cast<unsigned int>(B * S), 256U, 0U, stream>>>(
        {ws.g_out,
         ws.p_out,
         ws.t_out,
         ws.e_out,
         w.projG.bias,
         w.projP.bias,
         w.projT.bias,
         w.projE.bias,
         buf.event_count,
         ws.h0,
         B,
         max_ev,
         bf16}
    );

    // 2. encoder0 (8xQ SMEM Flash K/V + fused bias+res+RMSNorm + fixed-39 extract!)
    {
        const auto& e0 = w.enc[0];
        const auto& e1 = w.enc[1];
        const unsigned int q0_blks = static_cast<unsigned int>(B * ((S + 7) >> 3));
        eps_rmsnorm_256_kernel<<<static_cast<unsigned int>(B * S), 256U, 0U, stream>>>(
            {ws.h0, e0.attn_norm, ws.h_norm, ws.h_norm_bf16, B * S, false}
        );
        ws.gemm(384, B * S, kHidden, e0.qkv, ws.h_norm, ws.h_norm_bf16, ws.qkv);
        eps_rel_attn_kernel<<<q0_blks, dim3(128U, 2U, 1U), 0U, stream>>>(
            {ws.qkv,
             e0.qkv.bias,
             e0.rel,
             buf.rel_codes,
             buf.event_count,
             ws.attn_f32,
             ws.attn_bf16,
             B,
             S,
             S}
        );
        ws.gemm(kHidden, B * S, kAttnDim, e0.out, ws.attn_f32, ws.attn_bf16, ws.h_norm);
        eps_bias_res_rmsnorm_256_kernel<<<static_cast<unsigned int>(B * S), 256U, 0U, stream>>>(
            {ws.h_norm,
             e0.out.bias,
             ws.h0,
             e0.ffn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             B * S,
             0,
             true}
        );
        ws.gemm(kFfn, B * S, kHidden, e0.up, ws.h_norm, ws.h_norm_bf16, ws.ffn_mid);
        bias_act_res(ws.ffn_mid, e0.up.bias, nullptr, ws.ffn_mid_bf16, B * S, kFfn, true);
        ws.gemm(kHidden, B * S, kFfn, e0.down, ws.ffn_mid, ws.ffn_mid_bf16, ws.h_norm);
        eps_bias_res_rmsnorm_256_kernel<<<static_cast<unsigned int>(B * S), 256U, 0U, stream>>>(
            {ws.h_norm,
             e0.down.bias,
             ws.h0,
             e1.attn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             ws.h_fixed,
             B * S,
             S,
             true}
        );
    }

    // 3. encoder1 (queries = 39 fixed ONLY, keys/vals = ALL S tokens; 8xQ SMEM Flash + fused norms!)
    {
        const auto& e1 = w.enc[1];
        const unsigned int q1_blks = static_cast<unsigned int>(B * ((kFixed + 7) >> 3));
        ws.gemm(384, B * S, kHidden, e1.qkv, ws.h_norm, ws.h_norm_bf16, ws.qkv);
        eps_rel_attn_kernel<<<q1_blks, dim3(128U, 2U, 1U), 0U, stream>>>(
            {ws.qkv,
             e1.qkv.bias,
             e1.rel,
             buf.rel_codes,
             buf.event_count,
             ws.attn_f32,
             ws.attn_bf16,
             B,
             kFixed,
             S}
        );
        ws.gemm(kHidden, B * kFixed, kAttnDim, e1.out, ws.attn_f32, ws.attn_bf16, ws.h_norm);
        eps_bias_res_rmsnorm_256_kernel<<<
            static_cast<unsigned int>(B * kFixed),
            256U,
            0U,
            stream>>>(
            {ws.h_norm,
             e1.out.bias,
             ws.h_fixed,
             e1.ffn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             B * kFixed,
             0,
             true}
        );
        ws.gemm(kFfn, B * kFixed, kHidden, e1.up, ws.h_norm, ws.h_norm_bf16, ws.ffn_mid);
        bias_act_res(ws.ffn_mid, e1.up.bias, nullptr, ws.ffn_mid_bf16, B * kFixed, kFfn, true);
        ws.gemm(kHidden, B * kFixed, kFfn, e1.down, ws.ffn_mid, ws.ffn_mid_bf16, ws.h_norm);
        // 4. finalNorm fused with residual add -> states[B, 39, 256]
        eps_bias_res_rmsnorm_256_kernel<<<
            static_cast<unsigned int>(B * kFixed),
            256U,
            0U,
            stream>>>(
            {ws.h_norm,
             e1.down.bias,
             ws.h_fixed,
             w.final_gain,
             ws.states,
             ws.states_bf16,
             nullptr,
             B * kFixed,
             0,
             false}
        );
    }

    // 5. CandidateLayer (ragged T_tot transitions x 39 fixed tokens, fused res+RMSNorm!)
    if (T_tot > 0 && A_tot > 0) {
        eps_pack_tokens_kernel<<<static_cast<unsigned int>(T_tot), 256U, 0U, stream>>>(
            {buf.trans_cat,
             w.cand_tab,
             buf.trans_scalar,
             buf.discard_exact,
             ws.pack_f32,
             ws.pack_bf16,
             T_tot,
             4,
             0,
             nullptr}
        );
        ws.gemm(kHidden, T_tot, kProjInC, w.cand_proj, ws.pack_f32, ws.pack_bf16, ws.cand_start);
        bias_act_res(ws.cand_start, w.cand_proj.bias, nullptr, nullptr, T_tot, kHidden, false);

        eps_gather_tile_state_kernel<<<static_cast<unsigned int>(T_tot), 256U, 0U, stream>>>(
            {ws.states, buf.trans_cat, buf.trans_batch, ws.cand_tile, ws.cand_tile_bf16, T_tot}
        );
        ws.gemm(
            kHidden,
            T_tot,
            kHidden,
            w.cand_tile_entry,
            ws.cand_tile,
            ws.cand_tile_bf16,
            ws.h_norm
        );
        eps_bias_res_rmsnorm_256_kernel<<<static_cast<unsigned int>(T_tot), 256U, 0U, stream>>>(
            {ws.h_norm,
             nullptr,
             ws.cand_start,
             w.cand_qnorm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             T_tot,
             0,
             true}
        );
        ws.gemm(kAttnDim, T_tot, kHidden, w.cand_q, ws.h_norm, ws.h_norm_bf16, ws.cand_q);
        ws.gemm(256, B * kFixed, kHidden, w.cand_kv, ws.states, ws.states_bf16, ws.cand_kv);

        eps_cand_cross_attn_kernel<<<static_cast<unsigned int>(T_tot), 128U, 0U, stream>>>(
            {ws.cand_q,
             w.cand_q.bias,
             ws.cand_kv,
             w.cand_kv.bias,
             w.cand_code_k,
             w.cand_code_v,
             buf.trans_code,
             buf.trans_batch,
             ws.cand_attn,
             ws.cand_attn_bf16,
             T_tot,
             false}
        );
        ws.gemm(kHidden, T_tot, kAttnDim, w.cand_out, ws.cand_attn, ws.cand_attn_bf16, ws.h_norm);
        eps_bias_res_rmsnorm_256_kernel<<<static_cast<unsigned int>(T_tot), 256U, 0U, stream>>>(
            {ws.h_norm,
             w.cand_out.bias,
             ws.cand_start,
             w.cand_ffn_norm,
             ws.h_norm,
             ws.h_norm_bf16,
             nullptr,
             T_tot,
             0,
             true}
        );
        ws.gemm(kFfn, T_tot, kHidden, w.cand_up, ws.h_norm, ws.h_norm_bf16, ws.cand_ffn);
        bias_act_res(ws.cand_ffn, w.cand_up.bias, nullptr, ws.cand_ffn_bf16, T_tot, kFfn, true);
        ws.gemm(kHidden, T_tot, kFfn, w.cand_down, ws.cand_ffn, ws.cand_ffn_bf16, ws.cand_z);
        // 6. DiscardValue -> B_val[T_tot] (always FP32/TF32 head for tight value margins!)
        eps_bias_res_rmsnorm_256_kernel<<<static_cast<unsigned int>(T_tot), 256U, 0U, stream>>>(
            {ws.cand_z,
             w.cand_down.bias,
             ws.cand_start,
             w.dv_norm,
             ws.h_norm,
             nullptr,
             nullptr,
             T_tot,
             0,
             true}
        );
        ws.gemm(kHidden, T_tot, kHidden, w.dv_hid, ws.h_norm, nullptr, ws.cand_tile);
        eps_discard_value_kernel<<<static_cast<unsigned int>(T_tot), 256U, 0U, stream>>>(
            {ws.cand_tile,
             w.dv_hid.bias,
             w.dv_out,
             w.dv_exact,
             buf.discard_exact,
             ws.B_val,
             T_tot,
             false}
        );

        // 7. ValueGraphHead -> Delta[A_tot] (always FP32/TF32 head!) -> Greedy.argmax!
        eps_prep_gates_kernel<<<static_cast<unsigned int>(B), 256U, 0U, stream>>>(
            {ws.cand_start,
             ws.B_val,
             ws.states,
             w.g_norm,
             buf.trans_off,
             buf.act_off,
             buf.act_cnt,
             buf.action_col,
             ws.g_in_f32,
             nullptr,
             B,
             false}
        );
        ws.gemm(kHidden, A_tot, 768, w.g_hid, ws.g_in_f32, nullptr, ws.g_hid);
        eps_gate_delta_kernel<<<static_cast<unsigned int>(A_tot), 256U, 0U, stream>>>(
            {ws.g_hid,
             w.g_hid.bias,
             w.g_kind_off,
             w.g_exact_proj,
             w.g_out,
             w.g_out_bias,
             w.g_exact_out,
             buf.action_col,
             buf.action_exact,
             ws.delta_val,
             A_tot,
             false}
        );
    }

    const unsigned int g_blks = static_cast<unsigned int>((B + 127) / 128);
    eps_compose_greedy_kernel<<<g_blks, 128U, 0U, stream>>>(
        {ws.B_val,
         ws.delta_val,
         buf.prior,
         buf.trans_off,
         buf.act_off,
         buf.act_cnt,
         buf.action_col,
         buf.act_mahcu_id,
         buf.active_lanes,
         buf.is_trivial,
         buf.trivial_mahcu_act,
         buf.act_scores,
         buf.chosen_idx,
         a.mahcu_actions_out,
         B}
    );
}

}  // namespace hydra3::ext::epsilon_detail
