#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "params_internal.hpp"
#include "params_kernels_detail.cuh"

namespace hydra3::v72 {

V72ModelParams::~V72ModelParams() {
    free_all();
}

V72ModelParams::V72ModelParams(V72ModelParams&& o) noexcept {
    *this = std::move(o);
}

V72ModelParams& V72ModelParams::operator=(V72ModelParams&& o) noexcept {
    if (this == &o) {
        return *this;
    }
    free_all();
    cfg = o.cfg;
    enable_qboost_4seat = std::exchange(o.enable_qboost_4seat, false);
    muon_numel = std::exchange(o.muon_numel, 0U);
    adamw_numel = std::exchange(o.adamw_numel, 0U);
    total_numel = std::exchange(o.total_numel, 0U);
    master_f32 = std::exchange(o.master_f32, nullptr);
    weight_bf16 = std::exchange(o.weight_bf16, nullptr);
    grad_f32 = std::exchange(o.grad_f32, nullptr);
    ema_f32 = std::exchange(o.ema_f32, nullptr);
    init_f32 = std::exchange(o.init_f32, nullptr);
    adam_live_lane_mask4 = std::exchange(o.adam_live_lane_mask4, nullptr);
    adam_wd_lane_mask4 = std::exchange(o.adam_wd_lane_mask4, nullptr);
    adam_v73_lane_mask4 = std::exchange(o.adam_v73_lane_mask4, nullptr);
    hyperball_radii_f32 = std::exchange(o.hyperball_radii_f32, nullptr);
    hyperball_radii_count = std::exchange(o.hyperball_radii_count, 0U);
    f32 = std::exchange(o.f32, {});
    bf16 = std::exchange(o.bf16, {});
    grad = std::exchange(o.grad, {});
    ema = std::exchange(o.ema, {});
    slices = std::move(o.slices);
    muon_specs = std::move(o.muon_specs);
    return *this;
}

void V72ModelParams::free_all() noexcept {
    if (master_f32 != nullptr)
        (void)cudaFree(master_f32);
    if (weight_bf16 != nullptr)
        (void)cudaFree(weight_bf16);
    if (grad_f32 != nullptr)
        (void)cudaFree(grad_f32);
    if (ema_f32 != nullptr)
        (void)cudaFree(ema_f32);
    if (init_f32 != nullptr)
        (void)cudaFree(init_f32);
    if (adam_live_lane_mask4 != nullptr)
        (void)cudaFree(adam_live_lane_mask4);
    if (adam_wd_lane_mask4 != nullptr)
        (void)cudaFree(adam_wd_lane_mask4);
    if (adam_v73_lane_mask4 != nullptr)
        (void)cudaFree(adam_v73_lane_mask4);
    if (hyperball_radii_f32 != nullptr)
        (void)cudaFree(hyperball_radii_f32);
    master_f32 = nullptr;
    weight_bf16 = nullptr;
    grad_f32 = nullptr;
    ema_f32 = nullptr;
    init_f32 = nullptr;
    adam_live_lane_mask4 = nullptr;
    adam_wd_lane_mask4 = nullptr;
    adam_v73_lane_mask4 = nullptr;
    hyperball_radii_f32 = nullptr;
    hyperball_radii_count = 0U;
    f32 = {};
    bf16 = {};
    grad = {};
    ema = {};
    slices.clear();
    muon_specs.clear();
    enable_qboost_4seat = false;
    total_numel = muon_numel = adamw_numel = 0U;
}

void V72ModelParams::zero_grad(cudaStream_t stream) const {
    if (grad_f32 != nullptr && total_numel > 0U) {
        ck(cudaMemsetAsync(grad_f32, 0, total_numel * sizeof(float), stream), "v72 zero_grad");
    }
}

void V72ModelParams::sync_bf16_from_f32(cudaStream_t stream) const {
    if (master_f32 != nullptr && weight_bf16 != nullptr) {
        launch_v72_f32_to_bf16(master_f32, weight_bf16, total_numel, stream);
    }
}

void V72ModelParams::sync_bf16_from_ema(cudaStream_t stream) const {
    if (ema_f32 != nullptr && weight_bf16 != nullptr) {
        launch_v72_f32_to_bf16(ema_f32, weight_bf16, total_numel, stream);
    }
}

void V72ModelParams::update_ema(float beta, cudaStream_t stream) const {
    if (ema_f32 == nullptr || master_f32 == nullptr || total_numel == 0U) {
        return;
    }
    launch_v72_ema_update(ema_f32, master_f32, beta, total_numel, stream);
}

void V72ModelParams::init_privq_from_actor(const V72ModelParams& actor, cudaStream_t stream) const {
    if (!cfg.is_priv_qcritic || actor.cfg.is_priv_qcritic || master_f32 == nullptr ||
        actor.master_f32 == nullptr) {
        return;
    }
    if (cfg.width != actor.cfg.width || cfg.depth != actor.cfg.depth ||
        cfg.heads != actor.cfg.heads || cfg.swiglu_ff != actor.cfg.swiglu_ff ||
        cfg.enable_event_gru != actor.cfg.enable_event_gru ||
        cfg.enable_graph_bias != actor.cfg.enable_graph_bias ||
        cfg.enable_attn_res != actor.cfg.enable_attn_res ||
        cfg.rec_core_len != actor.cfg.rec_core_len || cfg.rec_loops != actor.cfg.rec_loops) {
        return;
    }
    for (const auto& dst_s : slices) {
        if (dst_s.name == "scorer.w_out" || dst_s.name == "scorer.b_out" ||
            dst_s.name == "scorer.w_q_rank4" || dst_s.name == "scorer.b_q_rank4" ||
            dst_s.name == "scorer.w_q_rank4_opp" || dst_s.name == "scorer.b_q_rank4_opp") {
            continue;
        }
        const decltype(slices)::value_type* src_s = nullptr;
        for (const auto& a_s : actor.slices) {
            if (a_s.name == dst_s.name) {
                src_s = &a_s;
                break;
            }
        }
        if (src_s == nullptr) {
            continue;
        }
        if (dst_s.name == "stem.w" && dst_s.shape.size() == 2U && src_s->shape.size() == 2U &&
            dst_s.shape[0] == src_s->shape[0] && dst_s.shape[1] >= src_s->shape[1]) {
            ck(cudaMemsetAsync(master_f32 + dst_s.offset, 0, dst_s.numel * sizeof(float), stream),
               "v72 init_privq zero stem.w");
            ck(cudaMemcpy2DAsync(
                   master_f32 + dst_s.offset,
                   dst_s.shape[1] * sizeof(float),
                   actor.master_f32 + src_s->offset,
                   src_s->shape[1] * sizeof(float),
                   src_s->shape[1] * sizeof(float),
                   dst_s.shape[0],
                   cudaMemcpyDeviceToDevice,
                   stream
               ),
               "v72 init_privq copy stem.w");
        } else if (dst_s.numel == src_s->numel) {
            ck(cudaMemcpyAsync(
                   master_f32 + dst_s.offset,
                   actor.master_f32 + src_s->offset,
                   dst_s.numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   stream
               ),
               "v72 init_privq copy tensor");
        }
    }
    if (ema_f32 != nullptr) {
        ck(cudaMemcpyAsync(
               ema_f32,
               master_f32,
               total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "v72 init_privq sync ema");
    }
    refresh_hyperball_radii(stream);
    sync_bf16_from_f32(stream);
}

V72OptState::~V72OptState() {
    free_all();
}

void V72OptState::free_all() noexcept {
    if (muon_m_f32 != nullptr)
        (void)cudaFree(muon_m_f32);
    if (adam_m_f32 != nullptr)
        (void)cudaFree(adam_m_f32);
    if (adam_v_f32 != nullptr)
        (void)cudaFree(adam_v_f32);
    if (grad_norm_sq_dev != nullptr)
        (void)cudaFree(grad_norm_sq_dev);
    if (nonfinite_dev != nullptr)
        (void)cudaFree(nonfinite_dev);
    if (muon_scratch_f32 != nullptr)
        (void)cudaFree(muon_scratch_f32);
    muon_m_f32 = adam_m_f32 = adam_v_f32 = grad_norm_sq_dev = muon_scratch_f32 = nullptr;
    muon_scratch_floats = 0U;
    nonfinite_dev = nullptr;
}

void V72OptState::allocate(const V72ModelParams& params) {
    free_all();
    muon_numel = params.muon_numel;
    adamw_numel = params.adamw_numel;
    if (muon_numel > 0U) {
        ck(cudaMalloc(&muon_m_f32, muon_numel * sizeof(float)), "v72 opt muon_m");
        ck(cudaMemset(muon_m_f32, 0, muon_numel * sizeof(float)), "v72 opt zero muon_m");
    }
    if (adamw_numel > 0U) {
        ck(cudaMalloc(&adam_m_f32, adamw_numel * sizeof(float)), "v72 opt adam_m");
        ck(cudaMalloc(&adam_v_f32, adamw_numel * sizeof(float)), "v72 opt adam_v");
        ck(cudaMemset(adam_m_f32, 0, adamw_numel * sizeof(float)), "v72 opt zero adam_m");
        ck(cudaMemset(adam_v_f32, 0, adamw_numel * sizeof(float)), "v72 opt zero adam_v");
    }
    ck(cudaMalloc(&grad_norm_sq_dev, 8U * sizeof(float)), "v72 opt grad_norm");
    ck(cudaMemset(grad_norm_sq_dev, 0, 8U * sizeof(float)), "v72 opt zero grad_norm");
    ck(cudaMalloc(&nonfinite_dev, 2U * sizeof(std::uint32_t)), "v72 opt nonfinite");
    ck(cudaMemset(nonfinite_dev, 0, 2U * sizeof(std::uint32_t)), "v72 opt zero nonfinite");
    muon_scratch_floats = 0U;
    const int H = params.cfg.heads;
    // Cap cross-layer group scratch at 20M floats (~80 MiB: fits 100% of 14m/18m/21m shape groups
    // in a single batched launch while bounding VRAM on 54m+ models).
    constexpr Sz kMaxGroupedScratchFloats = std::size_t{20U} * 1024U * 1024U;

    struct ScratchGroupKey {
        int rows = 0;
        int cols = 0;
        int sl_per = 0;
        bool col_slices = false;
        bool is_row_sphere = false;

        bool operator==(const ScratchGroupKey& o) const noexcept {
            return rows == o.rows && cols == o.cols && sl_per == o.sl_per &&
                col_slices == o.col_slices && is_row_sphere == o.is_row_sphere;
        }
    };

    auto accum_mode_scratch = [&](bool per_head_mode) {
        std::vector<std::pair<ScratchGroupKey, int>> groups;
        for (const auto& sp : params.muon_specs) {
            const bool ph = per_head_mode && sp.is_attn_head && H > 0;
            const int sl_per = ph ? (sp.col_slices ? H : (4 * H)) : sp.num_slices;
            const int r = ph ? (sp.col_slices ? sp.rows : (sp.rows / sl_per)) : (sp.rows / sl_per);
            const int c = ph ? (sp.col_slices ? (sp.cols / sl_per) : sp.cols) : sp.cols;
            const bool cs = ph && sp.col_slices;
            muon_scratch_floats =
                std::max(muon_scratch_floats, v72_muon_scratch_floats(r, c, sl_per));
            const ScratchGroupKey gk{r, c, sl_per, cs, sp.is_row_sphere};
            bool found = false;
            for (auto& [k, cnt] : groups) {
                if (k == gk) {
                    ++cnt;
                    found = true;
                    break;
                }
            }
            if (!found) {
                groups.emplace_back(gk, 1);
            }
        }
        for (const auto& [gk, cnt] : groups) {
            const int batch_items = std::min(cnt, kV72MuonMaxGroupSpecs);
            const Sz need = v72_muon_scratch_floats(gk.rows, gk.cols, batch_items * gk.sl_per);
            const Sz single = v72_muon_scratch_floats(gk.rows, gk.cols, gk.sl_per);
            const Sz bounded = (need <= kMaxGroupedScratchFloats)
                ? need
                : std::max(single, kMaxGroupedScratchFloats);
            muon_scratch_floats = std::max(muon_scratch_floats, bounded);
        }
    };
    accum_mode_scratch(false);
    accum_mode_scratch(true);
    if (muon_scratch_floats > 0U) {
        ck(cudaMalloc(&muon_scratch_f32, muon_scratch_floats * sizeof(float)), "v72 muon scratch");
        ck(cudaMemset(muon_scratch_f32, 0, muon_scratch_floats * sizeof(float)),
           "v72 zero muon scratch");
    }
}

void V72OptState::reset_gen_stats(cudaStream_t stream) const {
    if (grad_norm_sq_dev != nullptr) {
        ck(cudaMemsetAsync(grad_norm_sq_dev + 4, 0, 4U * sizeof(float), stream),
           "v72 reset gn max");
    }
    if (nonfinite_dev != nullptr) {
        ck(cudaMemsetAsync(nonfinite_dev + 1, 0, sizeof(std::uint32_t), stream), "v72 reset nf");
    }
}

V72ModelWorkspace::~V72ModelWorkspace() {
    free_all();
}

void V72ModelWorkspace::free_all() noexcept {
    // Drain secondary stream_dw and destroy captured graphs BEFORE freeing arena/cublas_ws/cublas_lt.
    // Never synchronize borrowed active_stream here (owner may already have destroyed it).
    gh200_exec.reset();
    active_stream = nullptr;
    bwd_scalar_scratch = nullptr;
    if (arena != nullptr)
        (void)cudaFree(arena);
    arena = nullptr;
    arena_bytes = 0U;
    if (eg_ws_buf != nullptr)
        (void)cudaFree(eg_ws_buf);
    eg_ws_buf = nullptr;
    eg_ws_floats = 0U;
    if (cublas_ws != nullptr)
        (void)cudaFree(cublas_ws);
    cublas_ws = nullptr;
    cublas_ws_bytes = 0U;
    if (cublas_lt != nullptr) {
        (void)cublasLtDestroy(cublas_lt);
        cublas_lt = nullptr;
    }
    if (cublas != nullptr) {
        (void)cublasDestroy(cublas);
        cublas = nullptr;
    }
}

}  // namespace hydra3::v72
