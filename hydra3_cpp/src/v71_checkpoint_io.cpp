#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace {

[[nodiscard]] bool float_close(float a, float b) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return false;
    }
    const float tol = std::min(1.0e-6F, 1.0e-5F * std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= tol;
}

[[nodiscard]] bool configs_match(const V71ModelConfig& a, const V71ModelConfig& b) noexcept {
    return a.width == b.width && a.depth == b.depth && a.heads == b.heads && a.ff == b.ff &&
        a.token_width == b.token_width && a.num_actions == b.num_actions &&
        a.critic_classes == b.critic_classes && a.pma_seeds == b.pma_seeds &&
        a.hl_gauss_bins == b.hl_gauss_bins && a.belief_rank == b.belief_rank &&
        a.b3_outcome_classes == b.b3_outcome_classes && a.priv_feat_dim == b.priv_feat_dim &&
        float_close(a.logit_softcap, b.logit_softcap) && float_close(a.rms_eps, b.rms_eps) &&
        a.enable_belief_heads == b.enable_belief_heads && a.is_priv_critic == b.is_priv_critic;
}

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool armed = true;

    explicit StreamSyncGuard(cudaStream_t s) noexcept : stream(s) {}

    ~StreamSyncGuard() noexcept {
        if (armed) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    void disarm() noexcept {
        armed = false;
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;
};

void copy_d2h(void* dst, const void* src, std::size_t bytes, cudaStream_t s, const char* what) {
    if (bytes > 0U) {
        cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s), what);
    }
}

void copy_h2d(void* dst, const void* src, std::size_t bytes, cudaStream_t s, const char* what) {
    if (bytes > 0U) {
        cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s), what);
    }
}

void load_v71_optimizer_moments(
    const SafeTensorsFile& st,
    const std::filesystem::path& path,
    const V71PolicyParams& params,
    const V71CheckpointMeta& meta,
    V71OptimState& optim,
    cudaStream_t stream,
    bool require_optimizer
) {
    optim.reset_moments(stream);
    if (params.specs().empty()) {
        optim.set_step(meta.opt_step);
        return;
    }
    const std::string probe_key = "opt.m." + params.specs().front().name;
    if (!meta.has_optimizer || !st.has_tensor(probe_key)) {
        if (require_optimizer) {
            throw std::runtime_error(
                "v7.1 checkpoint has no saved optimizer state (pass --allow-cold-opt to resume "
                "with fresh moments): " +
                path.string()
            );
        }
        optim.set_step(meta.opt_step);
        return;
    }
    const std::size_t total = params.total_numel();
    std::vector<float> h_m(total, 0.0F);
    std::vector<float> h_v(total, 0.0F);
    for (const V71ParamSpec& spec : params.specs()) {
        const auto mv = st.view<float>("opt.m." + spec.name, StDtype::F32);
        const auto vv = st.view<float>("opt.v." + spec.name, StDtype::F32);
        if (mv.size() != spec.numel || vv.size() != spec.numel) {
            throw std::runtime_error("v7.1 optimizer moment size mismatch for " + spec.name);
        }
        std::memcpy(h_m.data() + spec.offset_elems, mv.data(), spec.numel * sizeof(float));
        std::memcpy(h_v.data() + spec.offset_elems, vv.data(), spec.numel * sizeof(float));
    }
    const std::size_t bytes = total * sizeof(float);
    StreamSyncGuard sync_guard(stream);
    copy_h2d(optim.m_base(), h_m.data(), bytes, stream, "v71 load opt.m H2D");
    copy_h2d(optim.v_base(), h_v.data(), bytes, stream, "v71 load opt.v H2D");
    optim.set_step(meta.opt_step);
    cuda_check(cudaStreamSynchronize(stream), "v71 load opt sync");
    sync_guard.disarm();
}

}  // namespace

void save_v71_checkpoint(
    const std::filesystem::path& path,
    const V71PolicyParams& params,
    const V71OptimState* optim,
    const V71CheckpointMeta& meta,
    cudaStream_t stream
) {
    const std::size_t total = params.total_numel();
    const std::size_t bytes = total * sizeof(float);
    const bool save_opt = (optim != nullptr);
    std::vector<float> h_w(total, 0.0F);
    std::vector<float> h_m;
    std::vector<float> h_v;
    if (save_opt) {
        h_m.resize(total, 0.0F);
        h_v.resize(total, 0.0F);
    }
    StreamSyncGuard sync_guard(stream);
    copy_d2h(h_w.data(), params.f32_base(), bytes, stream, "save_v71_checkpoint weights D2H");

    std::uint32_t step = meta.opt_step;
    if (save_opt) {
        copy_d2h(h_m.data(), optim->m_base(), bytes, stream, "save_v71_checkpoint opt.m D2H");
        copy_d2h(h_v.data(), optim->v_base(), bytes, stream, "save_v71_checkpoint opt.v D2H");
        step = optim->step();
    }
    cuda_check(cudaStreamSynchronize(stream), "save_v71_checkpoint sync");
    sync_guard.disarm();

    std::vector<StWriteTensor> items;
    items.reserve(params.specs().size() * (save_opt ? 3U : 1U));
    auto push = [&](std::string name, const V71ParamSpec& spec, const float* base) {
        items.push_back(
            StWriteTensor{
                std::move(name),
                StDtype::F32,
                spec.shape,
                std::as_bytes(std::span<const float>(base + spec.offset_elems, spec.numel))
            }
        );
    };
    for (const V71ParamSpec& spec : params.specs()) {
        push(spec.name, spec, h_w.data());
        if (save_opt) {
            push("opt.m." + spec.name, spec, h_m.data());
            push("opt.v." + spec.name, spec, h_v.data());
        }
    }
    const std::map<std::string, std::string> md =
        build_v71_checkpoint_metadata_map(params.config(), total, save_opt, step, meta);
    write_safetensors_atomic(path, items, md);
}

void load_v71_checkpoint(
    const std::filesystem::path& path,
    V71PolicyParams& params,
    V71OptimState* optim,
    V71CheckpointMeta* meta_out,
    cudaStream_t stream,
    bool require_optimizer
) {
    const SafeTensorsFile st(path);
    const V71CheckpointMeta meta = parse_v71_checkpoint_metadata_map(st.metadata(), path);
    if (!configs_match(meta.config, params.config())) {
        throw std::runtime_error(
            "v7.1 checkpoint V71ModelConfig does not match destination V71PolicyParams"
        );
    }

    std::vector<float> h_w(params.total_numel(), 0.0F);
    for (const V71ParamSpec& spec : params.specs()) {
        const StTensorInfo& info = st.info(spec.name);
        if (info.shape != spec.shape) {
            throw std::runtime_error("v7.1 checkpoint tensor shape mismatch for " + spec.name);
        }
        const auto view = st.view<float>(spec.name, StDtype::F32);
        if (view.size() != spec.numel) {
            throw std::runtime_error("v7.1 checkpoint tensor size mismatch for " + spec.name);
        }
        std::memcpy(h_w.data() + spec.offset_elems, view.data(), spec.numel * sizeof(float));
    }

    params.copy_f32_from_host(h_w, stream);
    if (optim != nullptr) {
        load_v71_optimizer_moments(st, path, params, meta, *optim, stream, require_optimizer);
    }
    cuda_check(cudaStreamSynchronize(stream), "load_v71_checkpoint sync");

    if (meta_out != nullptr) {
        *meta_out = meta;
    }
}

std::unique_ptr<V71PolicyParams> load_v71_checkpoint_new(
    const std::filesystem::path& path,
    PrecisionMode precision,
    V71CheckpointMeta* meta_out,
    cudaStream_t stream
) {
    const V71CheckpointMeta meta = read_v71_checkpoint_meta(path);
    auto params = std::make_unique<V71PolicyParams>(meta.config, precision);
    load_v71_checkpoint(path, *params, nullptr, meta_out, stream);
    return params;
}

void probe_v71_weight_canaries(
    const V71PolicyParams& params,
    cudaStream_t stream,
    V71BcEvalResult& res
) {
    std::vector<float> hw;
    params.copy_f32_to_host(hw, stream);
    double g_min = std::numeric_limits<double>::infinity();
    double g_max = -std::numeric_limits<double>::infinity();
    double aq_max = 0.0;
    double sq_all = 0.0;
    double sq_enc = 0.0;
    double sq_sc = 0.0;
    double sq_cr = 0.0;
    double sq_bel = 0.0;
    double max_rms = 0.0;
    std::size_t n_all = 0U;
    for (const auto& sp : params.specs()) {
        const bool is_ln =
            (sp.name.contains("norm") || sp.name.contains("ln")) && sp.name.ends_with(".weight");
        const bool is_aq =
            (sp.name == "encoder.attn_res.query" || sp.name.contains("attn_res.query"));
        if (!is_ln && !is_aq && !sp.apply_wd) {
            continue;
        }
        double sq_t = 0.0;
        for (std::size_t i = 0U; i < sp.numel; ++i) {
            const auto v = static_cast<double>(hw[sp.offset_elems + i]);
            if (is_ln) {
                g_min = std::min(g_min, v);
                g_max = std::max(g_max, v);
            } else if (is_aq) {
                aq_max = std::max(aq_max, std::fabs(v));
            }
            if (sp.apply_wd) {
                sq_t += v * v;
            }
        }
        if (sp.apply_wd && sp.numel > 0U) {
            sq_all += sq_t;
            n_all += sp.numel;
            if (sp.shape.size() == 2U && sp.shape[0] >= 32U && sp.shape[1] >= 32U) {
                max_rms = std::max(max_rms, std::sqrt(sq_t / static_cast<double>(sp.numel)));
            }
            if (sp.name.starts_with("belief.")) {
                sq_bel += sq_t;
            } else if (sp.lr_group == LrGroup::Encoder) {
                sq_enc += sq_t;
            } else if (sp.lr_group == LrGroup::Scorer) {
                sq_sc += sq_t;
            } else {
                sq_cr += sq_t;
            }
        }
    }
    if (std::isfinite(g_min)) {
        res.ln_gamma_min = g_min;
        res.ln_gamma_max = g_max;
    }
    res.attnres_q_max_abs = aq_max;
    if (n_all > 0U) {
        res.w2d_rms = std::sqrt(sq_all / static_cast<double>(n_all));
        res.w2d_max_rms = max_rms;
        res.w2d_enc_l2 = std::sqrt(sq_enc);
        res.w2d_scorer_l2 = std::sqrt(sq_sc);
        res.w2d_critic_l2 = std::sqrt(sq_cr);
        res.w2d_belief_l2 = std::sqrt(sq_bel);
    }
}

}  // namespace hydra3::v71
