#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "hydra3/v72/opt_muon_v72.hpp"
#include "opt_muon_v72_detail.cuh"
#include "opt_muon_v72_lt.cuh"

namespace hydra3::v72 {
using namespace opt_muon_detail;

__global__ void v72_muon_prep_kernel(MuonPrepArgs a);
__global__ void v72_muon_frob_norm_kernel(MuonPrepArgs a);
__global__ void v72_muon_prep_frob_1cta_kernel(MuonPrepArgs a);
__global__ void v72_muon_zero_wsq_kernel(float* d_scalars_all, int num_slices);
__global__ void v72_muon_apply_kernel(MuonApplyArgs a);
__global__ void v72_muon_row_tangent_proj_kernel(MuonRowTangentArgs a);
__global__ void v72_muon_hb_stats_kernel(MuonHyperballArgs a);
__global__ void v72_muon_hb_step_kernel(MuonHyperballArgs a);
__global__ void v72_muon_hb_proj_kernel(MuonHyperballArgs a);
__global__ void v72_muon_hb_fused_1cta_kernel(MuonHyperballArgs a);

void launch_v72_muon_group_step(
    cublasHandle_t cublas,
    const MuonV72Config& cfg,
    const MuonV72GroupViews& v,
    cudaStream_t stream
) {
    (void)cublas;
    if (cfg.rows <= 0 || cfg.cols <= 0 || cfg.num_slices <= 0 || cfg.lr <= 0.0F ||
        v.num_items <= 0 || v.items == nullptr || v.weight_f32 == nullptr ||
        v.grad_f32 == nullptr || v.mom_f32 == nullptr || v.scratch_f32 == nullptr) {
        return;
    }
    if (v.num_items > kV72MuonMaxGroupSpecs) {
        throw std::invalid_argument(
            "launch_v72_muon_group_step: num_items > kV72MuonMaxGroupSpecs"
        );
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        dev = 0;
    }

    MuonGroupSpecMeta meta{};
    meta.slices_per_spec = cfg.num_slices;
    meta.num_specs = v.num_items;
    for (int i = 0; i < v.num_items; ++i) {
        meta.param_off[i] = v.items[i].param_offset;
        meta.radius_off[i] = v.items[i].radius_offset;
        meta.sr_seed[i] = v.items[i].sr_seed;
    }

    const int m = cfg.rows;
    const int n = cfg.cols;
    const int sl_per = cfg.num_slices;
    const int total_sl = v.num_items * sl_per;
    const std::size_t mn = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    const bool wide = (m <= n);
    const int s_dim = wide ? m : n;
    const int max_dim = wide ? n : m;
    const std::size_t ss = static_cast<std::size_t>(s_dim) * static_cast<std::size_t>(s_dim);
    const bool is_pion = (cfg.ns_mode != V72NsMode::PolarExpress5);
    const bool use_pe = (!is_pion && cfg.ns_iters >= 5);
    const int pion_kp = (cfg.ns_mode == V72NsMode::Pion23) ? 2 : 3;
    const bool use_bf16 = cfg.bf16_ns;
    const int full_cols = cfg.col_slices ? (sl_per * n) : n;
    const cudaDataType_t dtype = use_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    const std::size_t elem_bytes = use_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const cublasComputeType_t ct =
        (!use_bf16 && cfg.allow_tf32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;

    const std::size_t total_sl_u = static_cast<std::size_t>(total_sl);
    float* x_f32_all = v.scratch_f32;
    float* second_all = x_f32_all + total_sl_u * mn;
    float* gram_a_all = second_all + total_sl_u * mn;
    float* gram_b_all = gram_a_all + total_sl_u * ss;
    float* scalars_all = gram_b_all + total_sl_u * ss;

    void* x_cur = use_bf16 ? static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(second_all))
                           : static_cast<void*>(x_f32_all);
    void* x_nxt = use_bf16
        ? static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(second_all) + total_sl_u * mn)
        : static_cast<void*>(second_all);
    void* gram_a = static_cast<void*>(gram_a_all);
    void* gram_b = static_cast<void*>(gram_b_all);

    const std::size_t need = (mn + kThreads - 1U) / kThreads;
    const unsigned int cap_x = (total_sl > 4) ? ((1024U / static_cast<unsigned int>(total_sl)) > 0U
                                                     ? (1024U / static_cast<unsigned int>(total_sl))
                                                     : 1U)
                                              : kMaxBlocks;
    const unsigned int max_x = (cap_x < kMaxBlocks) ? cap_x : kMaxBlocks;
    const unsigned int grid_1d = static_cast<unsigned int>(need < max_x ? need : max_x);
    const dim3 grid_2d(grid_1d, static_cast<unsigned int>(total_sl));
    const float eff_rms_scale = cfg.rms_scale * std::sqrt(static_cast<float>(max_dim));
    const bool use_1cta_fused = (total_sl >= 4 && mn <= 65536U);
    const bool use_hb = cfg.enable_hyperball;

    const MuonPrepArgs prep{
        v.grad_f32,
        v.mom_f32,
        x_f32_all,
        use_bf16 ? reinterpret_cast<__nv_bfloat16*>(x_cur) : nullptr,
        scalars_all,
        v.grad_norm_sq,
        v.nonfinite_flag,
        mn,
        n,
        full_cols,
        total_sl,
        cfg.col_slices,
        cfg.beta1,
        cfg.max_grad_norm,
        (use_pe || is_pion) ? 1.01F : 1.0F,
        cfg.grad_scale,
        meta
    };
    if (use_1cta_fused) {
        v72_muon_prep_frob_1cta_kernel<<<
            static_cast<unsigned int>(total_sl),
            kThreads,
            0U,
            stream>>>(prep);
    } else {
        check_cuda(
            cudaMemsetAsync(scalars_all, 0, total_sl_u * 4U * sizeof(float), stream),
            "v72_muon_zero_sc"
        );
        v72_muon_prep_kernel<<<grid_2d, kThreads, 0U, stream>>>(prep);
        v72_muon_frob_norm_kernel<<<grid_2d, kThreads, 0U, stream>>>(prep);
    }
    check_cuda(cudaGetLastError(), "v72_muon_prep");

    const std::int64_t stride_mn = static_cast<std::int64_t>(mn);
    const std::int64_t stride_ss = static_cast<std::int64_t>(ss);
    const std::size_t gram_bytes = total_sl_u * ss * elem_bytes;
    const std::size_t x_bytes = total_sl_u * mn * elem_bytes;

    for (int it = 0; it < cfg.ns_iters; ++it) {
        float ca = kStaticNsA;
        float cb = kStaticNsB;
        float cc = kStaticNsC;
        if (is_pion) {
            const float* coeff = (it < pion_kp) ? kPionPromo : kPionSupp;
            ca = coeff[0];
            cb = coeff[1];
            cc = coeff[2];
        } else if (use_pe) {
            const int pe_idx = (it < 5) ? it : 4;
            ca = kPolarExpress5[pe_idx][0];
            cb = kPolarExpress5[pe_idx][1];
            cc = kPolarExpress5[pe_idx][2];
        }

        if (wide) {
            run_muon_lt_gemm(
                {dev,       CUBLAS_OP_T, CUBLAS_OP_N, m,          m,         n,
                 n,         n,           m,           total_sl,   stride_mn, stride_mn,
                 stride_ss, dtype,       ct,          1.0F,       0.0F,      x_cur,
                 x_cur,     gram_a,      gram_a,      gram_bytes, stream,    "v72_muon_gram_wide"}
            );
        } else {
            run_muon_lt_gemm(
                {dev,       CUBLAS_OP_N, CUBLAS_OP_T, n,          n,         m,
                 n,         n,           n,           total_sl,   stride_mn, stride_mn,
                 stride_ss, dtype,       ct,          1.0F,       0.0F,      x_cur,
                 x_cur,     gram_a,      gram_a,      gram_bytes, stream,    "v72_muon_gram_tall"}
            );
        }

        // Out-of-place C != D: gram_b = cc * (gram_a @ gram_a) + cb * gram_a (zero D2D copy!).
        run_muon_lt_gemm(
            {dev,       CUBLAS_OP_N, CUBLAS_OP_N, s_dim,      s_dim,     s_dim,
             s_dim,     s_dim,       s_dim,       total_sl,   stride_ss, stride_ss,
             stride_ss, dtype,       ct,          cc,         cb,        gram_a,
             gram_a,    gram_a,      gram_b,      gram_bytes, stream,    "v72_muon_b_poly"}
        );

        // Out-of-place C != D: x_nxt = B @ X + ca * X (or X @ B + ca * X) with zero D2D copy!
        const void* c_apply = (ca != 0.0F) ? x_cur : x_nxt;
        if (wide) {
            run_muon_lt_gemm(
                {dev,       CUBLAS_OP_N, CUBLAS_OP_N, n,        m,         m,
                 n,         m,           n,           total_sl, stride_mn, stride_ss,
                 stride_mn, dtype,       ct,          1.0F,     ca,        x_cur,
                 gram_b,    c_apply,     x_nxt,       x_bytes,  stream,    "v72_muon_apply_wide"}
            );
        } else {
            run_muon_lt_gemm(
                {dev,       CUBLAS_OP_N, CUBLAS_OP_N, n,        m,         n,
                 n,         n,           n,           total_sl, stride_ss, stride_mn,
                 stride_mn, dtype,       ct,          1.0F,     ca,        gram_b,
                 x_cur,     c_apply,     x_nxt,       x_bytes,  stream,    "v72_muon_apply_tall"}
            );
        }
        void* tmp = x_cur;
        x_cur = x_nxt;
        x_nxt = tmp;
    }

    if (cfg.row_tangent_proj) {
        const MuonRowTangentArgs rta{
            v.weight_f32,
            use_bf16 ? nullptr : static_cast<float*>(x_cur),
            use_bf16 ? static_cast<__nv_bfloat16*>(x_cur) : nullptr,
            scalars_all,
            v.grad_norm_sq,
            v.nonfinite_flag,
            m,
            n,
            full_cols,
            total_sl,
            cfg.col_slices,
            meta
        };
        const dim3 rt_grid(static_cast<unsigned int>(m), static_cast<unsigned int>(total_sl));
        v72_muon_row_tangent_proj_kernel<<<rt_grid, kThreads, 0U, stream>>>(rta);
    }
    if (use_hb) {
        const MuonHyperballArgs hb{
            v.weight_f32,
            v.weight_bf16,
            use_bf16 ? nullptr : static_cast<const float*>(x_cur),
            use_bf16 ? static_cast<const __nv_bfloat16*>(x_cur) : nullptr,
            v.hyperball_radii_f32,
            scalars_all,
            v.grad_norm_sq,
            v.nonfinite_flag,
            mn,
            n,
            full_cols,
            total_sl,
            cfg.col_slices,
            cfg.lr,
            cfg.fair_cast_sr,
            cfg.row_tangent_proj,
            cfg.step,
            meta
        };
        if (use_1cta_fused) {
            v72_muon_hb_fused_1cta_kernel<<<
                static_cast<unsigned int>(total_sl),
                kThreads,
                0U,
                stream>>>(hb);
        } else {
            if (v.hyperball_radii_f32 == nullptr) {
                const unsigned int z_blk = static_cast<unsigned int>((total_sl + 255) / 256);
                v72_muon_zero_wsq_kernel<<<z_blk, 256U, 0U, stream>>>(scalars_all, total_sl);
            }
            v72_muon_hb_stats_kernel<<<grid_2d, kThreads, 0U, stream>>>(hb);
            v72_muon_hb_step_kernel<<<grid_2d, kThreads, 0U, stream>>>(hb);
            if (!cfg.row_tangent_proj) {
                v72_muon_hb_proj_kernel<<<grid_2d, kThreads, 0U, stream>>>(hb);
            }
        }
    } else {
        const float eff_l2_init_wd =
            (cfg.row_tangent_proj || cfg.l2_init_wd <= 0.0F) ? 0.0F : cfg.l2_init_wd;
        const float* eff_init_ptr = (eff_l2_init_wd > 0.0F) ? v.weight_init_f32 : nullptr;
        const MuonApplyArgs apply{
            v.weight_f32,
            v.weight_bf16,
            use_bf16 ? nullptr : static_cast<const float*>(x_cur),
            use_bf16 ? static_cast<const __nv_bfloat16*>(x_cur) : nullptr,
            eff_init_ptr,
            scalars_all,
            v.grad_norm_sq,
            v.nonfinite_flag,
            mn,
            n,
            full_cols,
            total_sl,
            cfg.col_slices,
            cfg.lr,
            eff_rms_scale,
            cfg.row_tangent_proj ? 0.0F : cfg.weight_decay,
            eff_l2_init_wd,
            cfg.cautious_wd,
            cfg.fair_cast_sr,
            cfg.step,
            meta
        };
        v72_muon_apply_kernel<<<grid_2d, kThreads, 0U, stream>>>(apply);
    }
    check_cuda(cudaGetLastError(), "v72_muon_step");
}

void launch_v72_muon_step(
    cublasHandle_t cublas,
    const MuonV72Config& cfg,
    const MuonV72Views& v,
    cudaStream_t stream
) {
    const MuonV72GroupItem item{0U, 0U, cfg.sr_seed};
    const MuonV72GroupViews gv{
        v.weight_f32,
        v.weight_bf16,
        v.grad_f32,
        v.mom_f32,
        v.scratch_f32,
        v.grad_norm_sq,
        v.nonfinite_flag,
        v.hyperball_radii_f32,
        v.weight_init_f32,
        &item,
        1
    };
    launch_v72_muon_group_step(cublas, cfg, gv, stream);
}

}  // namespace hydra3::v72
