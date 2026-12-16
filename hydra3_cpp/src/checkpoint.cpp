#include "hydra3/checkpoint.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "hydra3/io_safetensors.hpp"
#include "hydra3/seed.hpp"

namespace hydra3 {

namespace {

bool is_layernorm_param(std::string_view name) noexcept {
    return name.contains("norm_") || name.contains(".fuse.0.") || name.contains("score.net.0.") ||
        name.contains("critic.net.0.");
}

bool is_embedding_param(std::string_view name) noexcept {
    return name == "encoder.roles.suit.weight" || name == "encoder.roles.rank.weight" ||
        name == "encoder.roles.honor.weight" || name == "encoder.roles.seat.weight" ||
        name == "scorer.descriptor.kind.weight";
}

bool is_zero_param(std::string_view name) noexcept {
    return name == "encoder.roles.match" || name == "scorer.descriptor.null_seat" ||
        name == "scorer.descriptor.null_tile" || name == "encoder.attn_res.query";
}

void copy_d2h(void* dst, const void* src, std::size_t bytes, cudaStream_t s, const char* what) {
    cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s), what);
}

void copy_h2d(void* dst, const void* src, std::size_t bytes, cudaStream_t s, const char* what) {
    cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s), what);
}

void copy_opt_d2h_async(
    float* h_m,
    float* h_v,
    std::uint32_t* h_step,
    const PolicyOptimState& optim,
    std::size_t bytes,
    cudaStream_t s
) {
    copy_d2h(h_m, optim.m_base(), bytes, s, "ckpt opt.m D2H");
    copy_d2h(h_v, optim.v_base(), bytes, s, "ckpt opt.v D2H");
    copy_d2h(h_step, optim.d_step_t(), sizeof(std::uint32_t), s, "ckpt step D2H");
}

template <typename T>
void free_pinned(T*& ptr) noexcept {
    if (ptr != nullptr) {
        (void)cudaFreeHost(ptr);
        ptr = nullptr;
    }
}

template <typename T>
void alloc_pinned(T*& ptr, std::size_t count, const char* what) {
    free_pinned(ptr);
    cuda_check(
        cudaHostAlloc(reinterpret_cast<void**>(&ptr), count * sizeof(T), cudaHostAllocDefault),
        what
    );
}

struct HostCkptPayload {
    const std::vector<ParamSpec>* specs = nullptr;
    const ModelConfig* cfg = nullptr;
    std::size_t total_numel = 0U;
    const float* h_w = nullptr;
    const float* h_m = nullptr;
    const float* h_v = nullptr;
    std::uint32_t step = 0U;
    const CheckpointMeta* meta = nullptr;
};

void write_checkpoint_from_host(
    const std::filesystem::path& path,
    const HostCkptPayload& p,
    bool save_opt
) {
    std::vector<StWriteTensor> items;
    items.reserve(p.specs->size() * (save_opt ? 3U : 1U));
    auto push = [&](std::string name, const ParamSpec& spec, const float* base) {
        items.push_back(
            StWriteTensor{
                std::move(name),
                StDtype::F32,
                spec.shape,
                std::as_bytes(std::span<const float>(base + spec.offset_elems, spec.numel))
            }
        );
    };
    for (const ParamSpec& spec : *p.specs) {
        push(spec.name, spec, p.h_w);
        if (save_opt) {
            push("opt.m." + spec.name, spec, p.h_m);
            push("opt.v." + spec.name, spec, p.h_v);
        }
    }
    const std::map<std::string, std::string> md =
        build_checkpoint_metadata_map(*p.cfg, p.total_numel, save_opt, p.step, *p.meta);
    write_safetensors_atomic(path, items, md);
}

}  // namespace

void init_policy_seeded(PolicyParams& params, std::uint64_t seed, cudaStream_t stream) {
    const std::uint64_t init_seed = derive_seed(seed, "model/init", 0ULL);
    std::mt19937_64 rng(init_seed);
    std::normal_distribution<float> norm01(0.0F, 1.0F);

    std::vector<float> host_buf(params.padded_numel(), 0.0F);
    std::size_t last_linear_fan_in = 1U;

    auto fill_uniform = [&](float* dst, std::size_t n) {
        const float bound = 1.0F / std::sqrt(static_cast<float>(last_linear_fan_in));
        std::uniform_real_distribution<float> dist(-bound, bound);
        for (std::size_t i = 0U; i < n; ++i) {
            dst[i] = dist(rng);
        }
    };
    for (const ParamSpec& spec : params.specs()) {
        float* dst = host_buf.data() + spec.offset_elems;
        if (is_zero_param(spec.name)) {
            std::fill_n(dst, spec.numel, 0.0F);
        } else if (is_layernorm_param(spec.name)) {
            std::fill_n(dst, spec.numel, spec.name.ends_with(".weight") ? 1.0F : 0.0F);
        } else if (is_embedding_param(spec.name)) {
            for (std::size_t i = 0U; i < spec.numel; ++i) {
                dst[i] = norm01(rng);
            }
        } else if (spec.shape.size() == 2U && spec.name.ends_with(".weight")) {
            last_linear_fan_in = spec.shape[1];
            fill_uniform(dst, spec.numel);
        } else if (spec.name.ends_with(".attention_gate.bias")) {
            std::fill_n(dst, spec.numel, 1.0F);
        } else if (spec.shape.size() == 1U && spec.name.ends_with(".bias")) {
            fill_uniform(dst, spec.numel);
        } else {
            throw std::runtime_error("unrecognized parameter during init: " + spec.name);
        }
    }

    copy_h2d(
        params.fp32_base(),
        host_buf.data(),
        params.padded_numel() * sizeof(float),
        stream,
        "init_policy_seeded H2D"
    );
    params.sync_bf16_and_derived(stream);
    params.sync_fp32_derived(stream);
    cuda_check(cudaStreamSynchronize(stream), "init_policy_seeded sync");
}

void save_checkpoint_v2(
    const std::filesystem::path& path,
    const PolicyParams& params,
    const PolicyOptimState* optim,
    const CheckpointMeta& meta,
    cudaStream_t stream
) {
    const std::size_t padded = params.padded_numel();
    const std::size_t bytes = padded * sizeof(float);
    std::vector<float> h_weights(padded);
    copy_d2h(h_weights.data(), params.fp32_base(), bytes, stream, "save_checkpoint_v2 weights D2H");

    std::vector<float> h_m;
    std::vector<float> h_v;
    std::uint32_t step = meta.opt_step;
    const bool save_opt = (optim != nullptr);
    if (save_opt) {
        h_m.resize(padded);
        h_v.resize(padded);
        copy_opt_d2h_async(h_m.data(), h_v.data(), &step, *optim, bytes, stream);
    }
    cuda_check(cudaStreamSynchronize(stream), "save_checkpoint_v2 sync");
    const HostCkptPayload payload{
        &params.specs(),
        &params.config(),
        params.total_numel(),
        h_weights.data(),
        h_m.data(),
        h_v.data(),
        step,
        &meta
    };
    write_checkpoint_from_host(path, payload, save_opt);
}

void load_checkpoint_v2(
    const std::filesystem::path& path,
    PolicyParams& params,
    PolicyOptimState* optim,
    CheckpointMeta* meta_out,
    cudaStream_t stream
) {
    const SafeTensorsFile st(path);
    const CheckpointMeta meta = parse_checkpoint_metadata_map(st.metadata(), path);
    const ModelConfig& pc = params.config();
    if (meta.config.width != pc.width || meta.config.depth != pc.depth ||
        meta.config.heads != pc.heads || meta.config.ff != pc.ff ||
        meta.config.scorer != pc.scorer || meta.config.critic_classes != pc.critic_classes ||
        meta.config.gated_attn != pc.gated_attn || meta.config.attn_res != pc.attn_res) {
        throw std::runtime_error("checkpoint ModelConfig does not match destination PolicyParams");
    }

    params.load_safetensors(st, "", stream);

    if (optim != nullptr) {
        optim->reset_optimizer_async(stream);
        const std::string probe_key = "opt.m." + params.specs().front().name;
        if (meta.has_optimizer && st.has_tensor(probe_key)) {
            const std::size_t bytes = params.padded_numel() * sizeof(float);
            std::vector<float> h_m(params.padded_numel(), 0.0F);
            std::vector<float> h_v(params.padded_numel(), 0.0F);
            for (const ParamSpec& spec : params.specs()) {
                const auto mv = st.view<float>("opt.m." + spec.name, StDtype::F32);
                const auto vv = st.view<float>("opt.v." + spec.name, StDtype::F32);
                if (mv.size() != spec.numel || vv.size() != spec.numel) {
                    throw std::runtime_error("optimizer moment size mismatch for " + spec.name);
                }
                std::memcpy(h_m.data() + spec.offset_elems, mv.data(), spec.numel * sizeof(float));
                std::memcpy(h_v.data() + spec.offset_elems, vv.data(), spec.numel * sizeof(float));
            }
            copy_h2d(optim->m_base(), h_m.data(), bytes, stream, "load opt.m H2D");
            copy_h2d(optim->v_base(), h_v.data(), bytes, stream, "load opt.v H2D");
            const std::uint32_t step = meta.opt_step;
            copy_h2d(optim->d_step_t(), &step, sizeof(step), stream, "load opt step H2D");
            cuda_check(cudaStreamSynchronize(stream), "load_checkpoint_v2 opt sync");
        }
    }

    if (meta_out != nullptr) {
        *meta_out = meta;
    }
}

std::unique_ptr<PolicyParams> load_checkpoint_v2_new(
    const std::filesystem::path& path,
    CheckpointMeta* meta_out,
    cudaStream_t stream
) {
    const CheckpointMeta meta = read_checkpoint_meta(path);
    auto params = std::make_unique<PolicyParams>(meta.config);
    load_checkpoint_v2(path, *params, nullptr, meta_out, stream);
    return params;
}

struct AsyncCheckpointWriter::Impl {
    struct Job {
        std::filesystem::path out_path;
        std::filesystem::path snap_path;
        std::vector<ParamSpec> specs;
        ModelConfig cfg{};
        std::size_t total_numel = 0U;
        CheckpointMeta meta{};
        bool save_opt = false;
    };

    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ready_ev = nullptr;
    cudaEvent_t copy_done_ev = nullptr;
    bool has_copy_ev = false;

    float* h_w = nullptr;
    float* h_m = nullptr;
    float* h_v = nullptr;
    std::uint32_t* h_step = nullptr;
    std::size_t cap_w = 0U;
    std::size_t cap_opt = 0U;

    mutable std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    Job job{};
    bool pending = false;
    bool stop = false;
    std::exception_ptr err;
    std::thread worker;

    Impl()
        : worker([this] {
              run_loop();
          }) {}

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    ~Impl() {
        {
            std::scoped_lock lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
        free_pinned(h_w);
        free_pinned(h_m);
        free_pinned(h_v);
        free_pinned(h_step);
        if (ready_ev != nullptr) {
            (void)cudaEventDestroy(ready_ev);
        }
        if (copy_done_ev != nullptr) {
            (void)cudaEventDestroy(copy_done_ev);
        }
        if (copy_stream != nullptr) {
            (void)cudaStreamDestroy(copy_stream);
        }
    }

    void ensure_resources(std::size_t padded, bool need_opt) {
        if (copy_stream == nullptr) {
            cudaStream_t st = nullptr;
            cudaEvent_t ev_r = nullptr;
            cudaEvent_t ev_d = nullptr;
            try {
                cuda_check(
                    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking),
                    "async ckpt stream"
                );
                cuda_check(
                    cudaEventCreateWithFlags(&ev_r, cudaEventDisableTiming),
                    "async ckpt ready ev"
                );
                cuda_check(
                    cudaEventCreateWithFlags(&ev_d, cudaEventDisableTiming),
                    "async ckpt done ev"
                );
            } catch (...) {
                if (ev_d != nullptr) {
                    (void)cudaEventDestroy(ev_d);
                }
                if (ev_r != nullptr) {
                    (void)cudaEventDestroy(ev_r);
                }
                if (st != nullptr) {
                    (void)cudaStreamDestroy(st);
                }
                throw;
            }
            copy_stream = st;
            ready_ev = ev_r;
            copy_done_ev = ev_d;
        }
        if (padded > cap_w) {
            cap_w = 0U;
            alloc_pinned(h_w, padded, "async ckpt h_w");
            cap_w = padded;
        }
        if (need_opt && padded > cap_opt) {
            cap_opt = 0U;
            alloc_pinned(h_m, padded, "async ckpt h_m");
            alloc_pinned(h_v, padded, "async ckpt h_v");
            cap_opt = padded;
        }
        if (need_opt && h_step == nullptr) {
            alloc_pinned(h_step, 1U, "async ckpt h_step");
        }
    }

    void run_loop() {
        for (;;) {
            Job cur{};
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [this] {
                    return pending || stop;
                });
                if (stop && !pending) {
                    return;
                }
                cur = std::move(job);
            }
            std::exception_ptr local_err;
            try {
                cuda_check(cudaEventSynchronize(copy_done_ev), "async ckpt copy sync");
                const std::uint32_t step = cur.save_opt ? *h_step : cur.meta.opt_step;
                const HostCkptPayload
                    payload{&cur.specs, &cur.cfg, cur.total_numel, h_w, h_m, h_v, step, &cur.meta};
                if (!cur.out_path.empty()) {
                    write_checkpoint_from_host(cur.out_path, payload, cur.save_opt);
                }
                if (!cur.snap_path.empty()) {
                    write_checkpoint_from_host(cur.snap_path, payload, false);
                }
            } catch (...) {
                local_err = std::current_exception();
            }
            {
                std::scoped_lock lk(mu);
                if (local_err != nullptr) {
                    err = local_err;
                }
                pending = false;
            }
            cv_done.notify_all();
        }
    }
};

AsyncCheckpointWriter::AsyncCheckpointWriter() : impl_(std::make_unique<Impl>()) {}

AsyncCheckpointWriter::~AsyncCheckpointWriter() = default;

void AsyncCheckpointWriter::enqueue_save(
    const std::filesystem::path& out_path,
    const std::filesystem::path& snap_path,
    const PolicyParams& params,
    const PolicyOptimState* optim,
    const CheckpointMeta& meta,
    cudaStream_t src_stream
) {
    wait();
    if (out_path.empty() && snap_path.empty()) {
        return;
    }
    const std::size_t padded = params.padded_numel();
    const bool save_opt = (optim != nullptr) && !out_path.empty();
    impl_->ensure_resources(padded, save_opt);

    cuda_check(cudaEventRecord(impl_->ready_ev, src_stream), "async ckpt record ready");
    cuda_check(
        cudaStreamWaitEvent(impl_->copy_stream, impl_->ready_ev, 0U),
        "async ckpt wait ready"
    );
    const std::size_t bytes = padded * sizeof(float);
    copy_d2h(impl_->h_w, params.fp32_base(), bytes, impl_->copy_stream, "async ckpt weights D2H");
    if (save_opt) {
        copy_opt_d2h_async(
            impl_->h_m,
            impl_->h_v,
            impl_->h_step,
            *optim,
            bytes,
            impl_->copy_stream
        );
    }
    cuda_check(cudaEventRecord(impl_->copy_done_ev, impl_->copy_stream), "async ckpt record done");
    impl_->has_copy_ev = true;

    Impl::Job j{
        out_path,
        snap_path,
        params.specs(),
        params.config(),
        params.total_numel(),
        meta,
        save_opt
    };
    {
        std::scoped_lock lk(impl_->mu);
        impl_->job = std::move(j);
        impl_->pending = true;
    }
    impl_->cv_work.notify_one();
}

void AsyncCheckpointWriter::wait_for_copy(cudaStream_t dst_stream) const {
    if (impl_->has_copy_ev && impl_->copy_done_ev != nullptr) {
        cuda_check(cudaStreamWaitEvent(dst_stream, impl_->copy_done_ev, 0U), "async ckpt wait D2H");
    }
}

bool AsyncCheckpointWriter::is_idle() const noexcept {
    std::scoped_lock lk(impl_->mu);
    return !impl_->pending;
}

void AsyncCheckpointWriter::wait() {
    std::exception_ptr rethrow_err;
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->cv_done.wait(lk, [this] {
            return !impl_->pending;
        });
        rethrow_err = impl_->err;
        impl_->err = nullptr;
    }
    if (rethrow_err != nullptr) {
        std::rethrow_exception(rethrow_err);
    }
}

}  // namespace hydra3
