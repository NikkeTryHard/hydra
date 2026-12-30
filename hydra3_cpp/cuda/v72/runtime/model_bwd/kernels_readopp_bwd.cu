#include "bwd_kernel_decls.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(128, 4) v72_read_opp_proj_bwd_scatter_kernel(
    ReadOppProjBwdScatterArgs a
) {
    constexpr int kN = kV73ReadingOppDim;
    alignas(16) __shared__ Bf16 s_w[kN][128];
    alignas(16) __shared__ float s_dw[2][128];
    __shared__ float s_db[2][kN];

    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 6;  // 0..1 (2 rows/CTA)
    const int rl = tid & 63;  // 0..63 (2 cols/thread = 128 cols)
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col_t = col_base + tid;
    const int col_v = col_base + rl * 2;
    const bool col_ok = (col_t < a.width);
    const bool vec_ok = (col_v < a.width);
    const Sz wu = static_cast<Sz>(a.width);

    if (col_ok) {
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            s_w[n][tid] = __ldg(a.w_bf16 + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
        }
    }
    const bool do_db = (blockIdx.y == 0U && a.db_f32_io != nullptr);
    if (do_db && rl < kN) {
        s_db[rg][rl] = 0.0F;
    }
    __syncthreads();

    float dw[kN][2]{};
    const int total_rows = a.batch * 3;
    const int row_stride = static_cast<int>(gridDim.x) * 2;

    for (int r = static_cast<int>(blockIdx.x) * 2 + rg; r < total_rows; r += row_stride) {
        const Sz b = static_cast<Sz>(r / 3);
        const Sz opp = static_cast<Sz>(r) - b * 3U;
        float dy[kN];
        const float* dy_row = a.dy_f32 + static_cast<Sz>(r) * static_cast<Sz>(kN);
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            dy[n] = __ldg(dy_row + n);
        }
        if (do_db && rl == 0) {
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                s_db[rg][n] += dy[n];
            }
        }
        if (vec_ok) {
            float xv[2];
            load_bf16_vec_bwd<2>(
                a.seats_bf16 + (b * 4U + 1U + opp) * wu + static_cast<Sz>(col_v),
                xv
            );
            float dxv[2] = {0.0F, 0.0F};
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                float wv[2];
                load_bf16_smem_vec_bwd<2>(&s_w[n][rl * 2], wv);
                dxv[0] = fmaf(dy[n], wv[0], dxv[0]);
                dxv[1] = fmaf(dy[n], wv[1], dxv[1]);
                dw[n][0] = fmaf(dy[n], xv[0], dw[n][0]);
                dw[n][1] = fmaf(dy[n], xv[1], dw[n][1]);
            }
            float* enc_dst =
                a.d_encoded_f32_io + (b * 39U + 35U + opp) * wu + static_cast<Sz>(col_v);
            float2 cur = *reinterpret_cast<const float2*>(enc_dst);
            cur.x += dxv[0];
            cur.y += dxv[1];
            *reinterpret_cast<float2*>(enc_dst) = cur;
        }
    }

#pragma unroll
    for (int n = 0; n < kN; ++n) {
        if (vec_ok) {
            s_dw[rg][rl * 2 + 0] = dw[n][0];
            s_dw[rg][rl * 2 + 1] = dw[n][1];
        }
        __syncthreads();
        if (col_ok) {
            const float tot = s_dw[0][tid] + s_dw[1][tid];
            if (tot != 0.0F) {
                atomicAdd(a.dw_f32_io + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t), tot);
            }
        }
        __syncthreads();
    }

    if (do_db) {
        if (tid < kN) {
            const float tot = s_db[0][tid] + s_db[1][tid];
            if (tot != 0.0F) {
                atomicAdd(a.db_f32_io + tid, tot);
            }
        }
    }
}

[[nodiscard]] bool try_launch_read_opp_proj_bwd_scatter(
    const ReadOppProjBwdScatterArgs& a,
    cudaStream_t stream
) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.batch <= 0) {
        return true;
    }
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.dy_f32 == nullptr ||
        a.seats_bf16 == nullptr || a.w_bf16 == nullptr || a.d_encoded_f32_io == nullptr ||
        a.dw_f32_io == nullptr || !al16_bwd(a.seats_bf16) || !al16_bwd(a.w_bf16) ||
        !al16_bwd(a.d_encoded_f32_io)) {
        return false;
    }
    const int total_rows = a.batch * 3;
    const unsigned int gy = static_cast<unsigned int>((a.width + 127) / 128);
    const unsigned int raw_gx = static_cast<unsigned int>((total_rows + 1) / 2);
    const unsigned int gx = (raw_gx < 256U) ? raw_gx : 256U;
    v72_read_opp_proj_bwd_scatter_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(a);
    detail::ck_cuda(cudaGetLastError(), "v72_read_opp_proj_bwd_scatter");
    return true;
}

}  // namespace hydra3::v72
