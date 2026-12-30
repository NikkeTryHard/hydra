#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "params_internal.hpp"
#include "params_kernels_detail.cuh"

namespace hydra3::v72 {

void v72_model_optimizer_step(
    V72ModelParams& params,
    V72OptState& opt,
    V72ModelWorkspace& ws,
    const V72OptConfig& ocfg,
    cudaStream_t stream
) {
    // 1. Global gradient norm + nonfinite check across entire flat grad buffer.
    ck(cudaMemsetAsync(opt.grad_norm_sq_dev, 0, 4U * sizeof(float), stream), "v72 zero norm");
    ck(cudaMemsetAsync(opt.nonfinite_dev, 0, sizeof(std::uint32_t), stream), "v72 zero nonfin");
    hydra3::kernels::v8::launch_v8_component_gradnorm3(
        params.grad_f32,
        0U,
        params.muon_numel,
        params.total_numel,
        params.total_numel,
        opt.grad_norm_sq_dev,
        opt.nonfinite_dev,
        stream
    );
    v72_accum_opt_gen_stats(opt.grad_norm_sq_dev, opt.nonfinite_dev, stream);
    if (ocfg.max_grad_norm > 0.0F) {
        const Sz vecs = (params.total_numel + 3U) / 4U;
        const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
        launch_v72_scale_grads(
            params.grad_f32,
            opt.grad_norm_sq_dev,
            opt.nonfinite_dev,
            ocfg.max_grad_norm,
            params.total_numel,
            blocks,
            stream
        );
    }
    if (params.cfg.enable_s3_equiv) {
        project_s3_equiv_ptrs(params.grad, nullptr, params.cfg, stream);
    }

    // 2. Region A: Cross-layer shape-grouped Polar-Express / Pion MuonV72 (+ Hyperball, Muown & L2-Init).
    const bool use_pion_recipe = ocfg.per_head_pion || (ocfg.ns_mode != V72NsMode::PolarExpress5);
    const int H = params.cfg.heads;
    const float v73_lr_mult =
        (ocfg.v73_new_layer_lr_mult > 0.0F) ? ocfg.v73_new_layer_lr_mult : 1.0F;
    const float eff_l2_init_wd =
        (ocfg.l2_init_wd > 0.0F && params.init_f32 != nullptr) ? ocfg.l2_init_wd : 0.0F;

    struct MuonBatchGroup {
        MuonV72Config cfg{};
        std::vector<MuonV72GroupItem> items;
    };

    std::vector<MuonBatchGroup> muon_groups;
    muon_groups.reserve(12U);
    for (Sz i = 0U; i < params.muon_specs.size(); ++i) {
        const auto& sp = params.muon_specs[i];
        const bool use_per_head = ocfg.per_head_pion && sp.is_attn_head && H > 0;
        MuonV72Config mcfg{};
        if (use_per_head) {
            const int ph_slices = sp.col_slices ? H : (4 * H);
            mcfg.rows = sp.col_slices ? sp.rows : (sp.rows / ph_slices);
            mcfg.cols = sp.col_slices ? (sp.cols / ph_slices) : sp.cols;
            mcfg.num_slices = ph_slices;
            mcfg.col_slices = sp.col_slices;
            mcfg.ns_mode = V72NsMode::Pion23;
        } else {
            mcfg.rows = sp.rows / sp.num_slices;
            mcfg.cols = sp.cols;
            mcfg.num_slices = sp.num_slices;
            mcfg.col_slices = false;
            mcfg.ns_mode = use_pion_recipe
                ? ((ocfg.ns_mode == V72NsMode::Pion23 && !ocfg.per_head_pion) ? V72NsMode::Pion23
                                                                              : V72NsMode::Pion32)
                : V72NsMode::PolarExpress5;
        }
        mcfg.lr = sp.is_v73_new_layer ? (ocfg.lr_muon * v73_lr_mult) : ocfg.lr_muon;
        mcfg.beta1 = ocfg.muon_momentum;
        mcfg.weight_decay = (ocfg.enable_hyperball || sp.is_row_sphere) ? 0.0F : ocfg.muon_wd;
        mcfg.l2_init_wd = (ocfg.enable_hyperball || sp.is_row_sphere) ? 0.0F : eff_l2_init_wd;
        mcfg.max_grad_norm = 0.0F;
        mcfg.cautious_wd = ocfg.cautious_wd;
        mcfg.bf16_ns = ocfg.bf16_ns;
        mcfg.allow_tf32 = false;  // P2-04: exact IEEE FP32 NS parity with TPU Precision.HIGHEST
        mcfg.enable_hyperball = ocfg.enable_hyperball;
        mcfg.row_tangent_proj = ocfg.enable_hyperball && sp.is_row_sphere;
        mcfg.step = static_cast<std::uint32_t>(std::max(1, ocfg.step_idx));
        const std::uint64_t seed =
            (static_cast<std::uint64_t>(ocfg.step_idx) << 16U) ^ static_cast<std::uint64_t>(i);
        const MuonV72GroupItem item{
            sp.offset,
            use_per_head ? sp.radius_off_perhead : sp.radius_off_whole,
            seed
        };

        MuonBatchGroup* grp = nullptr;
        for (auto& g : muon_groups) {
            if (g.cfg.rows == mcfg.rows && g.cfg.cols == mcfg.cols &&
                g.cfg.num_slices == mcfg.num_slices && g.cfg.col_slices == mcfg.col_slices &&
                g.cfg.ns_mode == mcfg.ns_mode && g.cfg.enable_hyperball == mcfg.enable_hyperball &&
                g.cfg.row_tangent_proj == mcfg.row_tangent_proj &&
                g.cfg.weight_decay == mcfg.weight_decay && g.cfg.l2_init_wd == mcfg.l2_init_wd &&
                g.cfg.lr == mcfg.lr) {
                grp = &g;
                break;
            }
        }
        if (grp == nullptr) {
            muon_groups.push_back(MuonBatchGroup{mcfg, {}});
            grp = &muon_groups.back();
        }
        grp->items.push_back(item);
    }

    for (const auto& grp : muon_groups) {
        const Sz per_item_floats =
            v72_muon_scratch_floats(grp.cfg.rows, grp.cfg.cols, grp.cfg.num_slices);
        int max_chunk = kV72MuonMaxGroupSpecs;
        if (per_item_floats > 0U && opt.muon_scratch_floats >= per_item_floats) {
            const Sz fit = opt.muon_scratch_floats / per_item_floats;
            if (fit < static_cast<Sz>(max_chunk)) {
                max_chunk = static_cast<int>(fit);
            }
        } else {
            max_chunk = 1;
        }
        max_chunk = std::max(1, max_chunk);
        const int n_items = static_cast<int>(grp.items.size());
        for (int off = 0; off < n_items; off += max_chunk) {
            const int cnt = std::min(max_chunk, n_items - off);
            MuonV72GroupViews gv{};
            gv.weight_f32 = params.master_f32;
            gv.weight_bf16 = params.weight_bf16;
            gv.grad_f32 = params.grad_f32;
            gv.mom_f32 = opt.muon_m_f32;
            gv.scratch_f32 = opt.muon_scratch_f32;
            gv.grad_norm_sq = opt.grad_norm_sq_dev;
            gv.nonfinite_flag = opt.nonfinite_dev;
            gv.hyperball_radii_f32 = (grp.cfg.enable_hyperball && !grp.cfg.row_tangent_proj)
                ? params.hyperball_radii_f32
                : nullptr;
            gv.weight_init_f32 = (grp.cfg.l2_init_wd > 0.0F && !grp.cfg.enable_hyperball &&
                                  !grp.cfg.row_tangent_proj)
                ? params.init_f32
                : nullptr;
            gv.items = grp.items.data() + off;
            gv.num_items = cnt;
            launch_v72_muon_group_step(ws.cublas, grp.cfg, gv, stream);
        }
    }

    // 3. SimBaV2 unit-sphere L2 weight projection on w_sb1, w_sb2 (nonfinite-guarded).
    //    Deferred to Smooth-GPA when skip_simbav2_proj is set so row normalization does not
    //    corrupt dz = y_in - y_old before Eq. 12 displacement blending.
    if (!ocfg.skip_simbav2_proj) {
        const int W = params.cfg.width;
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            params.f32.w_sb1,
            params.bf16.w_sb1,
            1.0e-6F,
            stream,
            opt.nonfinite_dev
        );
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            params.f32.w_sb2,
            params.bf16.w_sb2,
            1.0e-6F,
            stream,
            opt.nonfinite_dev
        );
    }

    // 4. Region B: Single fused AdamW pass across all 1D/emb/stem/GRU/head params, applying
    //    fan-in-matched event_gru_dw_lr_mult on dw1_w/dw2_w, v73_new_layer_lr_mult on
    //    zero-init v7.3 lanes, and optional L2-Init decay on WD-eligible lanes.
    if (params.adamw_numel > 0U) {
        const Sz n4 = params.adamw_numel / 4U;
        if (n4 > 0U) {
            const int step = std::max(1, ocfg.step_idx);
            const float bc1_inv =
                1.0F / (1.0F - std::pow(ocfg.adam_beta1, static_cast<float>(step)));
            const float bc2_inv =
                1.0F / (1.0F - std::pow(ocfg.adam_beta2, static_cast<float>(step)));
            Sz dw1_n4_beg = 0U;
            Sz dw1_n4_end = 0U;
            Sz dw2_n4_beg = 0U;
            Sz dw2_n4_end = 0U;
            if (params.cfg.enable_event_gru) {
                for (const auto& sl : params.slices) {
                    if (sl.offset < params.muon_numel) {
                        continue;
                    }
                    if (sl.name == "event_gru.dw1_w") {
                        const Sz rel = sl.offset - params.muon_numel;
                        dw1_n4_beg = rel >> 2U;
                        dw1_n4_end = (rel + sl.numel + 3U) >> 2U;
                    } else if (sl.name == "event_gru.dw2_w") {
                        const Sz rel = sl.offset - params.muon_numel;
                        dw2_n4_beg = rel >> 2U;
                        dw2_n4_end = (rel + sl.numel + 3U) >> 2U;
                    }
                }
            }
            V72RegionBAdamWArgs a{};
            a.param_f32 = params.master_f32 + params.muon_numel;
            a.param_bf16_opt = params.weight_bf16 + params.muon_numel;
            a.m_f32 = opt.adam_m_f32;
            a.v_f32 = opt.adam_v_f32;
            a.grad_f32 = params.grad_f32 + params.muon_numel;
            a.init_f32_opt =
                (eff_l2_init_wd > 0.0F) ? (params.init_f32 + params.muon_numel) : nullptr;
            a.nonfinite_dev_opt = opt.nonfinite_dev;
            a.live_mask4_opt = params.adam_live_lane_mask4;
            a.wd_mask4_opt = params.adam_wd_lane_mask4;
            a.v73_mask4_opt = params.adam_v73_lane_mask4;
            a.n4 = n4;
            a.dw1_n4_beg = dw1_n4_beg;
            a.dw1_n4_end = dw1_n4_end;
            a.dw2_n4_beg = dw2_n4_beg;
            a.dw2_n4_end = dw2_n4_end;
            a.lr = ocfg.lr_adamw;
            a.dw_lr_mult = ocfg.event_gru_dw_lr_mult;
            a.v73_lr_mult = v73_lr_mult;
            a.beta1 = ocfg.adam_beta1;
            a.beta2 = ocfg.adam_beta2;
            a.eps = 1.0e-8F;
            a.weight_decay = ocfg.adam_wd;
            a.l2_init_wd = eff_l2_init_wd;
            a.bc1_inv = bc1_inv;
            a.bc2_inv = bc2_inv;
            a.cautious_wd = ocfg.cautious_wd;
            a.cautious_mask = ocfg.cautious_mask;
            const Sz blks_need = (n4 + 255U) / 256U;
            const unsigned int grid =
                static_cast<unsigned int>(blks_need < 256U ? blks_need : 256U);
            launch_v72_region_b_adamw(a, grid, stream);
            ck(cudaGetLastError(), "v72 region-b adamw");
        }
    }
    if (params.cfg.enable_s3_equiv) {
        v72_project_s3_equiv(params, stream);
    }
}

}  // namespace hydra3::v72
