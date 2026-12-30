#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

__global__ void __launch_bounds__(128, 6) v72_ddp_compact_desc_kernel(DdpCompactArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games) {
        return;
    }
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * 16U
    );
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        const bool ok = (act < kMaxActV71) &&
            (a.dense_desc[(static_cast<Sz>(g) * kMaxActV71 + act) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    const U32 lc = c[0] + c[1] + c[2] + c[3];
    U32 base = 0U;
    if (lane == 0) {
        if (a.event_lens != nullptr) {
            const int ev = a.event_lens[g];
            if (ev > 0) {
                atomicMax(a.d_tc2 + 1, static_cast<U32>(ev));
            }
        }
        base = (lc > 0U) ? atomicAdd(a.d_tc2, lc) : 0U;
        if (base + lc > a.cap_cands) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        } else {
            a.offsets_out[g] = base;
            a.lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFullMask, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }
    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    const bool copy_cf = (a.dense_cand_feat != nullptr && a.compact_cand_feat != nullptr);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
            if (copy_cf) {
                const auto* src_cf = reinterpret_cast<const uint4*>(
                    a.dense_cand_feat +
                    (static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) + static_cast<Sz>(act)) *
                        static_cast<Sz>(kV73CandFeatCols)
                );
                auto* dst_cf = reinterpret_cast<uint4*>(
                    a.compact_cand_feat + static_cast<Sz>(idx) * static_cast<Sz>(kV73CandFeatCols)
                );
                dst_cf[0] = src_cf[0];
                dst_cf[1] = src_cf[1];
            }
        }
        prefix += c[p];
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_ddp_bf16_to_f32_kernel(const std::uint16_t* src_u16, float* dst_f32, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 8U;
    if (idx + 8U <= numel) {
        const uint4 u = *reinterpret_cast<const uint4*>(src_u16 + idx);
        __nv_bfloat162 b0, b1, b2, b3;
        *reinterpret_cast<U32*>(&b0) = u.x;
        *reinterpret_cast<U32*>(&b1) = u.y;
        *reinterpret_cast<U32*>(&b2) = u.z;
        *reinterpret_cast<U32*>(&b3) = u.w;
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        *reinterpret_cast<float4*>(dst_f32 + idx) = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4*>(dst_f32 + idx + 4U) = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        for (Sz i = idx; i < numel; ++i) {
            Bf16 h;
            *reinterpret_cast<std::uint16_t*>(&h) = src_u16[i];
            dst_f32[i] = __bfloat162float(h);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_ddp_unpack_b2_wait_danger_kernel(
    const U64* b2_wait_u64,
    const U64* b2_danger_u64,
    float* b2_wait_out,
    float* b2_danger_out,
    int games
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(games) * 102U;
    if (idx >= total) {
        return;
    }
    const Sz go = idx / 34U;
    const unsigned int f = static_cast<unsigned int>(idx - go * 34U);
    b2_wait_out[idx] = (((b2_wait_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
    b2_danger_out[idx] = (((b2_danger_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
}

__global__ void __launch_bounds__(
    256,
    4
) v72_ddp_teacher_soft_rank4_kernel(const float* teacher_val4c, float* rank4_soft_out, int games) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    const float* v4 = teacher_val4c + static_cast<Sz>(g) * 4U;
    float mx = v4[0];
#pragma unroll
    for (int r = 1; r < 4; ++r) {
        mx = fmaxf(mx, v4[r]);
    }
    float e[4];
    float sm = 0.0F;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        e[r] = expf(v4[r] - mx);
        sm += e[r];
    }
    const float inv_s = 1.0F / fmaxf(sm, 1.0e-12F);
    float* dst = rank4_soft_out + static_cast<Sz>(g) * 16U;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        dst[r] = e[r] * inv_s;
    }
#pragma unroll
    for (int i = 4; i < 16; ++i) {
        dst[i] = 0.0F;
    }
}

cudaError_t launch_v72_ddp_compact_desc(const DdpCompactArgs& a, cudaStream_t stream) {
    v72_ddp_compact_desc_kernel<<<static_cast<unsigned int>((a.games + 3) / 4), 128U, 0U, stream>>>(
        a
    );
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_bf16_to_f32(
    const std::uint16_t* src_u16,
    float* dst_f32,
    Sz numel,
    cudaStream_t stream
) {
    v72_ddp_bf16_to_f32_kernel<<<
        static_cast<unsigned int>(((numel + 7U) / 8U + 255U) / 256U),
        256U,
        0U,
        stream>>>(src_u16, dst_f32, numel);
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_unpack_b2_wait_danger(
    const U64* b2_wait_u64,
    const U64* b2_danger_u64,
    float* b2_wait_out,
    float* b2_danger_out,
    int games,
    cudaStream_t stream
) {
    v72_ddp_unpack_b2_wait_danger_kernel<<<
        static_cast<unsigned int>((games * 102 + 255) / 256),
        256U,
        0U,
        stream>>>(b2_wait_u64, b2_danger_u64, b2_wait_out, b2_danger_out, games);
    return cudaGetLastError();
}

cudaError_t launch_v72_ddp_teacher_soft_rank4(
    const float* teacher_val4c,
    float* rank4_soft_out,
    int games,
    cudaStream_t stream
) {
    v72_ddp_teacher_soft_rank4_kernel<<<
        static_cast<unsigned int>((games + 255) / 256),
        256U,
        0U,
        stream>>>(teacher_val4c, rank4_soft_out, games);
    return cudaGetLastError();
}

}  // namespace hydra3::v72::ddp
