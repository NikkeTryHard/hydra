#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <string>

#include "params_internal.hpp"
#include "params_kernels_detail.cuh"

namespace hydra3::v72 {

void v72_project_s3_equiv(V72ModelParams& params, cudaStream_t stream) {
    if (params.master_f32 == nullptr) {
        return;
    }
    project_s3_equiv_ptrs(
        params.f32,
        (params.weight_bf16 != nullptr) ? &params.bf16 : nullptr,
        params.cfg,
        stream
    );
    if (params.ema_f32 != nullptr) {
        project_s3_equiv_ptrs(params.ema, nullptr, params.cfg, stream);
    }
}

void v72_project_s3_equiv_flat(
    const V72ModelParams& ref_params,
    float* flat_f32,
    cudaStream_t stream
) {
    if (ref_params.master_f32 == nullptr || flat_f32 == nullptr) {
        return;
    }
    const float* base = ref_params.master_f32;
    auto remap = [base, flat_f32](const float* p) noexcept -> float* {
        return (p != nullptr) ? (flat_f32 + (p - base)) : nullptr;
    };
    V72ParamPtrs<float> pf{};
    pf.pos_emb = remap(ref_params.f32.pos_emb);
    pf.eg_emb_table = remap(ref_params.f32.eg_emb_table);
    pf.w_b1_red5 = remap(ref_params.f32.w_b1_red5);
    pf.b1_bias = remap(ref_params.f32.b1_bias);
    project_s3_equiv_ptrs(pf, nullptr, ref_params.cfg, stream);
}

void V72ModelParams::refresh_hyperball_radii(cudaStream_t stream) const {
    if (hyperball_radii_f32 == nullptr || master_f32 == nullptr || hyperball_radii_count == 0U) {
        return;
    }
    const int H = cfg.heads;
    for (const auto& sp : muon_specs) {
        const int sr_w = sp.rows / sp.num_slices;
        const SliceRadiusArgs ra_whole{
            master_f32 + sp.offset,
            hyperball_radii_f32 + sp.radius_off_whole,
            sr_w,
            sp.cols,
            sp.cols,
            sp.num_slices,
            false
        };
        launch_v72_compute_slice_frob_radii(ra_whole, stream);
        if (sp.is_attn_head && sp.radius_off_perhead != sp.radius_off_whole && H > 0) {
            const int ph_slices = sp.col_slices ? H : (4 * H);
            const int ph_rows = sp.col_slices ? sp.rows : (sp.rows / ph_slices);
            const int ph_cols = sp.col_slices ? (sp.cols / ph_slices) : sp.cols;
            const SliceRadiusArgs ra_ph{
                master_f32 + sp.offset,
                hyperball_radii_f32 + sp.radius_off_perhead,
                ph_rows,
                ph_cols,
                sp.cols,
                ph_slices,
                sp.col_slices
            };
            launch_v72_compute_slice_frob_radii(ra_ph, stream);
        }
    }
}

}  // namespace hydra3::v72
