#include "fwd_common_detail.cuh"

namespace hydra3::v72 {

template <int kN>
__global__ void __launch_bounds__(128, 4) v72_small_out_proj_fwd_kernel(SmallOutProjFwdArgs a) {
    extern __shared__ uint4 s_w_u4[];
    __shared__ float s_bias[kN];

    const int tid = static_cast<int>(threadIdx.x);
    const int w_u4 = a.width >> 3;
    const int total_w_u4 = kN * w_u4;
    const auto* w_g = reinterpret_cast<const uint4*>(a.w);
    for (int i = tid; i < total_w_u4; i += 128) {
        s_w_u4[i] = __ldg(w_g + i);
    }
    if (tid < kN) {
        s_bias[tid] = (a.bias != nullptr) ? __ldg(a.bias + tid) : 0.0F;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const Sz wu = static_cast<Sz>(a.width);

    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < a.rows; r += row_stride) {
        float acc[kN]{};
        const auto* x_row = reinterpret_cast<const uint4*>(a.x + static_cast<Sz>(r) * wu);
        for (int c = lane; c < w_u4; c += 32) {
            const uint4 xv = __ldg(x_row + c);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                acc[n] += dot_f2x4_u4_fwd(x0, x1, x2, x3, s_w_u4[n * w_u4 + c]);
            }
        }
#pragma unroll
        for (int n = 0; n < kN; ++n) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[n] += __shfl_down_sync(0xFFFFFFFFU, acc[n], off);
            }
        }
        if (lane == 0) {
            if constexpr (kN == 1) {
                const float raw = acc[0] + s_bias[0];
                a.y_out[r] = raw;
                if (a.softcap_out_opt != nullptr) {
                    a.softcap_out_opt[r] =
                        (a.softcap > 0.0F) ? (a.softcap * tanhf(raw / a.softcap)) : raw;
                }
            } else {
                float* dst = a.y_out + static_cast<Sz>(r) * static_cast<Sz>(kN);
#pragma unroll
                for (int n = 0; n < kN; ++n) {
                    dst[n] = acc[n] + s_bias[n];
                }
            }
        }
    }
}

void launch_v72_small_out_proj_fwd_kernel_impl(
    int kN,
    const SmallOutProjFwdArgs& a,
    unsigned int blocks,
    Sz smem_bytes,
    cudaStream_t stream
) {
    switch (kN) {
        case 1:
            v72_small_out_proj_fwd_kernel<1><<<blocks, 128U, smem_bytes, stream>>>(a);
            break;
        case 3:
            v72_small_out_proj_fwd_kernel<3><<<blocks, 128U, smem_bytes, stream>>>(a);
            break;
        case 4:
            v72_small_out_proj_fwd_kernel<4><<<blocks, 128U, smem_bytes, stream>>>(a);
            break;
        case 8:
            v72_small_out_proj_fwd_kernel<8><<<blocks, 128U, smem_bytes, stream>>>(a);
            break;
        case 12:
            v72_small_out_proj_fwd_kernel<12><<<blocks, 128U, smem_bytes, stream>>>(a);
            break;
        default:
            break;
    }
}

}  // namespace hydra3::v72
