#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71 {

namespace {

[[nodiscard]] bool configs_match(const V71ModelConfig& a, const V71ModelConfig& b) noexcept {
    return a.width == b.width && a.depth == b.depth && a.heads == b.heads && a.ff == b.ff &&
        a.token_width == b.token_width && a.num_actions == b.num_actions &&
        a.critic_classes == b.critic_classes && a.pma_seeds == b.pma_seeds &&
        a.hl_gauss_bins == b.hl_gauss_bins && a.belief_rank == b.belief_rank &&
        a.b3_outcome_classes == b.b3_outcome_classes && a.priv_feat_dim == b.priv_feat_dim &&
        a.enable_belief_heads == b.enable_belief_heads && a.is_priv_critic == b.is_priv_critic;
}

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
    copy_h2d(optim.m_base(), h_m.data(), bytes, stream, "v71 load opt.m H2D");
    copy_h2d(optim.v_base(), h_v.data(), bytes, stream, "v71 load opt.v H2D");
    optim.set_step(meta.opt_step);
    cuda_check(cudaStreamSynchronize(stream), "v71 load opt sync");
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
    std::vector<float> h_w(total, 0.0F);
    copy_d2h(h_w.data(), params.f32_base(), bytes, stream, "save_v71_checkpoint weights D2H");

    const bool save_opt = (optim != nullptr);
    std::vector<float> h_m;
    std::vector<float> h_v;
    std::uint32_t step = meta.opt_step;
    if (save_opt) {
        h_m.resize(total, 0.0F);
        h_v.resize(total, 0.0F);
        copy_d2h(h_m.data(), optim->m_base(), bytes, stream, "save_v71_checkpoint opt.m D2H");
        copy_d2h(h_v.data(), optim->v_base(), bytes, stream, "save_v71_checkpoint opt.v D2H");
        step = optim->step();
    }
    cuda_check(cudaStreamSynchronize(stream), "save_v71_checkpoint sync");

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

}  // namespace hydra3::v71
