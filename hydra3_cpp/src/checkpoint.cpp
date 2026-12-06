#include "hydra3/checkpoint.hpp"

#include <cuda_runtime.h>

#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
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

// Minimal strict JSON object reader for checkpoint metadata JSON strings (`config`, `opt`, `rng`).
class MetaJsonReader {
public:
    explicit MetaJsonReader(std::string_view s) : s_(s) {}

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    [[nodiscard]] char peek() {
        skip_ws();
        if (pos_ >= s_.size()) {
            throw std::runtime_error("unexpected end of checkpoint metadata JSON");
        }
        return s_[pos_];
    }

    void expect(char ch) {
        if (peek() != ch) {
            throw std::runtime_error(
                std::string("checkpoint metadata JSON: expected '") + ch + "'"
            );
        }
        ++pos_;
    }

    [[nodiscard]] bool consume_literal(std::string_view lit) noexcept {
        skip_ws();
        if (s_.substr(pos_, lit.size()) == lit) {
            pos_ += lit.size();
            return true;
        }
        return false;
    }

    [[nodiscard]] std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    throw std::runtime_error("truncated escape in metadata JSON");
                }
                const char e = s_[pos_++];
                out.push_back((e == 'n') ? '\n' : ((e == 'r') ? '\r' : ((e == 't') ? '\t' : e)));
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated string in metadata JSON");
    }

    [[nodiscard]] double parse_number() {
        skip_ws();
        const std::size_t start = pos_;
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' ||
                c == 'E') {
                ++pos_;
            } else {
                break;
            }
        }
        if (pos_ == start) {
            throw std::runtime_error("expected number in metadata JSON");
        }
        const std::string token(s_.substr(start, pos_ - start));
        char* end = nullptr;
        const double val = std::strtod(token.c_str(), &end);
        if (end == token.c_str() || !std::isfinite(val)) {
            throw std::runtime_error("invalid number in metadata JSON: " + token);
        }
        return val;
    }

    [[nodiscard]] std::uint64_t parse_u64() {
        skip_ws();
        const std::size_t start = pos_;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            ++pos_;
        }
        std::uint64_t val = 0U;
        const auto [ptr, ec] = std::from_chars(s_.data() + start, s_.data() + pos_, val);
        if (ec != std::errc{} || ptr != s_.data() + pos_) {
            throw std::runtime_error("expected uint64 in metadata JSON");
        }
        return val;
    }

    [[nodiscard]] bool parse_bool() {
        if (consume_literal("true")) {
            return true;
        }
        if (consume_literal("false")) {
            return false;
        }
        throw std::runtime_error("expected boolean in metadata JSON");
    }

    void skip_value() {
        const char first = peek();
        if (first != '{' && first != '[') {
            if (first == '"') {
                (void)parse_string();
            } else if (
                !consume_literal("true") && !consume_literal("false") && !consume_literal("null")
            ) {
                (void)parse_number();
            }
            return;
        }
        std::vector<char> stack;
        stack.push_back(first == '{' ? '}' : ']');
        ++pos_;
        while (!stack.empty()) {
            const char c = peek();
            if (c == '"') {
                (void)parse_string();
            } else if (c == '{' || c == '[') {
                stack.push_back(c == '{' ? '}' : ']');
                ++pos_;
            } else if (c == '}' || c == ']') {
                expect(stack.back());
                stack.pop_back();
            } else if (c == ':' || c == ',') {
                ++pos_;
            } else if (
                !consume_literal("true") && !consume_literal("false") && !consume_literal("null")
            ) {
                (void)parse_number();
            }
        }
    }

    template <typename Fn>
    void for_each_field(const Fn& on_field) {
        expect('{');
        if (peek() == '}') {
            expect('}');
            return;
        }
        for (;;) {
            const std::string key = parse_string();
            expect(':');
            on_field(key);
            if (peek() == '}') {
                expect('}');
                return;
            }
            expect(',');
        }
    }

private:
    std::string_view s_;
    std::size_t pos_ = 0U;
};

ModelConfig parse_model_config_json(std::string_view json) {
    MetaJsonReader r(json);
    ModelConfig cfg{};
    r.for_each_field([&](const std::string& key) {
        if (key == "width") {
            cfg.width = static_cast<int>(r.parse_u64());
        } else if (key == "depth") {
            cfg.depth = static_cast<int>(r.parse_u64());
        } else if (key == "heads") {
            cfg.heads = static_cast<int>(r.parse_u64());
        } else if (key == "ff") {
            cfg.ff = static_cast<int>(r.parse_u64());
        } else if (key == "critic_classes") {
            cfg.critic_classes = static_cast<int>(r.parse_u64());
        } else if (key == "gated_attn") {
            cfg.gated_attn = r.parse_bool();
        } else if (key == "attn_res") {
            cfg.attn_res = r.parse_bool();
        } else if (key == "scorer") {
            const std::string sc = r.parse_string();
            if (sc == "edit") {
                cfg.scorer = ScorerKind::Edit;
            } else if (sc == "plain") {
                cfg.scorer = ScorerKind::Plain;
            } else {
                throw std::runtime_error("unknown scorer in checkpoint config: " + sc);
            }
        } else {
            r.skip_value();
        }
    });
    cfg.validate();
    return cfg;
}

void parse_opt_json(std::string_view json, CheckpointMeta& meta) {
    MetaJsonReader r(json);
    if (r.consume_literal("null")) {
        meta.has_optimizer = false;
        return;
    }
    meta.has_optimizer = true;
    r.for_each_field([&](const std::string& key) {
        if (key == "lr") {
            meta.opt_cfg.lr = static_cast<float>(r.parse_number());
        } else if (key == "eps") {
            meta.opt_cfg.eps = static_cast<float>(r.parse_number());
        } else if (key == "weight_decay") {
            meta.opt_cfg.weight_decay = static_cast<float>(r.parse_number());
        } else if (key == "step") {
            meta.opt_step = static_cast<std::uint32_t>(r.parse_u64());
        } else if (key == "betas") {
            r.expect('[');
            meta.opt_cfg.beta1 = static_cast<float>(r.parse_number());
            r.expect(',');
            meta.opt_cfg.beta2 = static_cast<float>(r.parse_number());
            r.expect(']');
        } else {
            r.skip_value();
        }
    });
}

void parse_rng_json(std::string_view json, CheckpointMeta& meta) {
    MetaJsonReader r(json);
    if (r.consume_literal("null")) {
        meta.has_rng = false;
        return;
    }
    meta.has_rng = true;
    r.for_each_field([&](const std::string& key) {
        if (key == "seed") {
            meta.rng_seed = r.parse_u64();
        } else {
            r.skip_value();
        }
    });
}

CheckpointMeta parse_checkpoint_meta_from_file(const SafeTensorsFile& st) {
    const auto& md = st.metadata();
    auto req = [&](const char* k) -> const std::string& {
        const auto it = md.find(k);
        if (it == md.end()) {
            throw std::runtime_error(std::string("checkpoint missing metadata key: ") + k);
        }
        return it->second;
    };
    auto parse_u64 = [](std::string_view s, const char* k) {
        std::uint64_t v = 0U;
        const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        if (ec != std::errc{} || p != s.data() + s.size()) {
            throw std::runtime_error(
                std::string("invalid checkpoint ") + k + " metadata: " + std::string(s)
            );
        }
        return v;
    };
    auto parse_opt_d = [&](const char* k, bool pos, bool& has_o, double& o) {
        const auto it = md.find(k);
        if (it == md.end() || it->second.empty() || it->second == "null") {
            return;
        }
        char* end = nullptr;
        const double v = std::strtod(it->second.c_str(), &end);
        if (end == it->second.c_str() || *end != '\0' || !std::isfinite(v) || (pos && v <= 0.0)) {
            throw std::runtime_error(
                std::string("invalid checkpoint ") + k + " metadata: " + it->second
            );
        }
        has_o = true;
        o = v;
    };

    if (req("format") != kCheckpointFormatV2) {
        throw std::runtime_error("unsupported checkpoint format: " + req("format"));
    }
    if (req("wire") != std::to_string(kWireVersion)) {
        throw std::runtime_error("incompatible checkpoint wire version: " + req("wire"));
    }
    if (req("utility") != kCheckpointUtilityV1) {
        throw std::runtime_error("incompatible checkpoint utility contract: " + req("utility"));
    }

    CheckpointMeta meta{};
    meta.config = parse_model_config_json(req("config"));
    meta.updates = parse_u64(req("updates"), "updates");
    if (const auto it = md.find("param_count");
        it != md.end() && parse_u64(it->second, "param_count") != meta.config.parameter_count()) {
        throw std::runtime_error("checkpoint param_count mismatch vs config");
    }
    if (const auto it = md.find("opt"); it != md.end()) {
        parse_opt_json(it->second, meta);
    }
    if (const auto it = md.find("rng"); it != md.end()) {
        parse_rng_json(it->second, meta);
    }
    if (const auto it = md.find("bc_state"); it != md.end() && it->second != "null") {
        meta.bc_state_json = it->second;
    }
    double ppo_lam = 0.0;
    parse_opt_d("ppo_lambda", true, meta.has_ppo_lambda, ppo_lam);
    if (meta.has_ppo_lambda) {
        meta.ppo_lambda = static_cast<float>(ppo_lam);
    }
    parse_opt_d("ppo_best_eval_pt10", false, meta.has_ppo_best_eval_pt10, meta.ppo_best_eval_pt10);
    return meta;
}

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

std::string format_config_json(const ModelConfig& cfg) {
    return std::format(
        R"({{"attn_res":{},"critic_classes":{},"depth":{},"ff":{},"gated_attn":{},"heads":{},"scorer":"{}","width":{}}})",
        cfg.attn_res ? "true" : "false",
        cfg.critic_classes,
        cfg.depth,
        cfg.ff,
        cfg.gated_attn ? "true" : "false",
        cfg.heads,
        cfg.scorer_name(),
        cfg.width
    );
}

std::string format_opt_json(const OptimizerConfig& opt, std::uint32_t step) {
    return std::format(
        R"({{"betas":[{:.9g},{:.9g}],"decoupled_weight_decay":true,"eps":{:.9g},"lr":{:.9g},"step":{},"weight_decay":{:.9g}}})",
        static_cast<double>(opt.beta1),
        static_cast<double>(opt.beta2),
        static_cast<double>(opt.eps),
        static_cast<double>(opt.lr),
        step,
        static_cast<double>(opt.weight_decay)
    );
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
    std::map<std::string, std::string> md;
    md["format"] = std::string(kCheckpointFormatV2);
    md["wire"] = std::to_string(kWireVersion);
    md["utility"] = std::string(kCheckpointUtilityV1);
    md["config"] = format_config_json(*p.cfg);
    md["updates"] = std::to_string(p.meta->updates);
    md["dtype"] = "fp32";
    md["param_count"] = std::to_string(p.total_numel);
    md["tensor_schema"] = "hydra3.nn.v1:" + std::string(p.cfg->scorer_name());
    md["opt"] = save_opt ? format_opt_json(p.meta->opt_cfg, p.step) : "null";
    md["rng"] = p.meta->has_rng ? ("{\"seed\":" + std::to_string(p.meta->rng_seed) + "}") : "null";
    if (p.meta->has_ppo_lambda) {
        md["ppo_lambda"] = std::format("{:.9g}", static_cast<double>(p.meta->ppo_lambda));
    }
    if (p.meta->has_ppo_best_eval_pt10 && std::isfinite(p.meta->ppo_best_eval_pt10)) {
        md["ppo_best_eval_pt10"] = std::format("{:.12g}", p.meta->ppo_best_eval_pt10);
    }
    if (!p.meta->bc_state_json.empty()) {
        md["bc_state"] = p.meta->bc_state_json;
    }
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

CheckpointMeta read_checkpoint_meta(const std::filesystem::path& path) {
    const SafeTensorsFile st(path);
    return parse_checkpoint_meta_from_file(st);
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
    const CheckpointMeta meta = parse_checkpoint_meta_from_file(st);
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

BcStateJson parse_bc_state_json(std::string_view json) {
    BcStateJson out{};
    if (json.empty()) {
        return out;
    }
    MetaJsonReader r(json);
    if (r.consume_literal("null")) {
        return out;
    }
    r.for_each_field([&](const std::string& key) {
        if (key == "next_game_cursor") {
            out.next_game_cursor = static_cast<std::size_t>(r.parse_u64());
        } else if (key == "next_decision_offset") {
            out.next_decision_offset = static_cast<std::size_t>(r.parse_u64());
        } else if (key == "chunks_done") {
            out.chunks_done = static_cast<std::size_t>(r.parse_u64());
        } else if (key == "best_val_ce") {
            const double val = r.parse_number();
            if (std::isfinite(val) && val > 0.0) {
                out.best_val_ce = val;
                out.has_best_val_ce = true;
            }
        } else {
            r.skip_value();
        }
    });
    return out;
}

std::string format_bc_state_json(const BcStateJson& state) {
    const std::string best =
        (state.has_best_val_ce && std::isfinite(state.best_val_ce) && state.best_val_ce > 0.0)
        ? std::format(R"(,"best_val_ce":{:.8f})", state.best_val_ce)
        : std::string{};
    return std::format(
        R"({{"next_game_cursor":{},"next_decision_offset":{}{},"chunks_done":{}}})",
        state.next_game_cursor,
        state.next_decision_offset,
        best,
        state.chunks_done
    );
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
            cuda_check(
                cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking),
                "async ckpt stream"
            );
            cuda_check(
                cudaEventCreateWithFlags(&ready_ev, cudaEventDisableTiming),
                "async ckpt ready ev"
            );
            cuda_check(
                cudaEventCreateWithFlags(&copy_done_ev, cudaEventDisableTiming),
                "async ckpt done ev"
            );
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
