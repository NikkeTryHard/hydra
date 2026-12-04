#include "hydra3/checkpoint.hpp"

#include <cuda_runtime.h>

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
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
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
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
                switch (e) {
                    case '"':
                    case '\\':
                    case '/':
                        out.push_back(e);
                        break;
                    case 'n':
                        out.push_back('\n');
                        break;
                    case 'r':
                        out.push_back('\r');
                        break;
                    case 't':
                        out.push_back('\t');
                        break;
                    default:
                        out.push_back(e);
                        break;
                }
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
        std::vector<char> stack;
        for (;;) {
            const char c = peek();
            if (c == '"') {
                (void)parse_string();
            } else if (c == '{') {
                expect('{');
                if (peek() == '}') {
                    ++pos_;
                } else {
                    stack.push_back('}');
                    (void)parse_string();
                    expect(':');
                    continue;
                }
            } else if (c == '[') {
                expect('[');
                if (peek() == ']') {
                    ++pos_;
                } else {
                    stack.push_back(']');
                    continue;
                }
            } else if (
                !consume_literal("true") && !consume_literal("false") && !consume_literal("null")
            ) {
                (void)parse_number();
            }
            while (!stack.empty()) {
                const char close = stack.back();
                if (peek() == close) {
                    ++pos_;
                    stack.pop_back();
                    continue;
                }
                expect(',');
                if (close == '}') {
                    (void)parse_string();
                    expect(':');
                }
                break;
            }
            if (stack.empty()) {
                return;
            }
        }
    }

private:
    std::string_view s_;
    std::size_t pos_ = 0U;
};

ModelConfig parse_model_config_json(std::string_view json) {
    MetaJsonReader r(json);
    ModelConfig cfg{};
    r.expect('{');
    if (r.peek() != '}') {
        for (;;) {
            const std::string key = r.parse_string();
            r.expect(':');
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
            if (r.peek() == '}') {
                r.expect('}');
                break;
            }
            r.expect(',');
        }
    } else {
        r.expect('}');
    }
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
    r.expect('{');
    if (r.peek() != '}') {
        for (;;) {
            const std::string key = r.parse_string();
            r.expect(':');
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
            if (r.peek() == '}') {
                r.expect('}');
                break;
            }
            r.expect(',');
        }
    } else {
        r.expect('}');
    }
}

void parse_rng_json(std::string_view json, CheckpointMeta& meta) {
    MetaJsonReader r(json);
    if (r.consume_literal("null")) {
        meta.has_rng = false;
        return;
    }
    meta.has_rng = true;
    r.expect('{');
    if (r.peek() != '}') {
        for (;;) {
            const std::string key = r.parse_string();
            r.expect(':');
            if (key == "seed") {
                meta.rng_seed = r.parse_u64();
            } else {
                r.skip_value();
            }
            if (r.peek() == '}') {
                r.expect('}');
                break;
            }
            r.expect(',');
        }
    } else {
        r.expect('}');
    }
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
    {
        const std::string& up = req("updates");
        std::uint64_t val = 0U;
        const auto [ptr, ec] = std::from_chars(up.data(), up.data() + up.size(), val);
        if (ec != std::errc{} || ptr != up.data() + up.size()) {
            throw std::runtime_error("invalid checkpoint updates metadata: " + up);
        }
        meta.updates = val;
    }
    if (const auto it = md.find("param_count"); it != md.end()) {
        std::uint64_t pc = 0U;
        const auto [ptr, ec] =
            std::from_chars(it->second.data(), it->second.data() + it->second.size(), pc);
        if (ec != std::errc{} || ptr != it->second.data() + it->second.size() ||
            pc != meta.config.parameter_count()) {
            throw std::runtime_error("checkpoint param_count mismatch vs config");
        }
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

}  // namespace

void init_policy_seeded(PolicyParams& params, std::uint64_t seed, cudaStream_t stream) {
    const std::uint64_t init_seed = derive_seed(seed, "model/init", 0ULL);
    std::mt19937_64 rng(init_seed);
    std::normal_distribution<float> norm01(0.0F, 1.0F);

    std::vector<float> host_buf(params.padded_numel(), 0.0F);
    std::size_t last_linear_fan_in = 1U;

    for (const ParamSpec& spec : params.specs()) {
        float* dst = host_buf.data() + spec.offset_elems;
        if (is_zero_param(spec.name)) {
            std::fill_n(dst, spec.numel, 0.0F);
        } else if (is_layernorm_param(spec.name)) {
            const float v = spec.name.ends_with(".weight") ? 1.0F : 0.0F;
            std::fill_n(dst, spec.numel, v);
        } else if (is_embedding_param(spec.name)) {
            for (std::size_t i = 0U; i < spec.numel; ++i) {
                dst[i] = norm01(rng);
            }
        } else if (spec.shape.size() == 2U && spec.name.ends_with(".weight")) {
            last_linear_fan_in = spec.shape[1];
            const float bound = 1.0F / std::sqrt(static_cast<float>(last_linear_fan_in));
            std::uniform_real_distribution<float> dist(-bound, bound);
            for (std::size_t i = 0U; i < spec.numel; ++i) {
                dst[i] = dist(rng);
            }
        } else if (spec.name.ends_with(".attention_gate.bias")) {
            std::fill_n(dst, spec.numel, 1.0F);
        } else if (spec.shape.size() == 1U && spec.name.ends_with(".bias")) {
            const float bound = 1.0F / std::sqrt(static_cast<float>(last_linear_fan_in));
            std::uniform_real_distribution<float> dist(-bound, bound);
            for (std::size_t i = 0U; i < spec.numel; ++i) {
                dst[i] = dist(rng);
            }
        } else {
            throw std::runtime_error("unrecognized parameter during init: " + spec.name);
        }
    }

    cuda_check(
        cudaMemcpyAsync(
            params.fp32_base(),
            host_buf.data(),
            params.padded_numel() * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        ),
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
    std::vector<float> h_weights(padded);
    cuda_check(
        cudaMemcpyAsync(
            h_weights.data(),
            params.fp32_base(),
            padded * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "save_checkpoint_v2 weights D2H"
    );

    std::vector<float> h_m;
    std::vector<float> h_v;
    std::uint32_t step = meta.opt_step;
    const bool save_opt = (optim != nullptr);
    if (save_opt) {
        h_m.resize(padded);
        h_v.resize(padded);
        cuda_check(
            cudaMemcpyAsync(
                h_m.data(),
                optim->m_base(),
                padded * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "save_checkpoint_v2 opt.m D2H"
        );
        cuda_check(
            cudaMemcpyAsync(
                h_v.data(),
                optim->v_base(),
                padded * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "save_checkpoint_v2 opt.v D2H"
        );
        cuda_check(
            cudaMemcpyAsync(&step, optim->d_step_t(), sizeof(step), cudaMemcpyDeviceToHost, stream),
            "save_checkpoint_v2 opt step D2H"
        );
    }
    cuda_check(cudaStreamSynchronize(stream), "save_checkpoint_v2 sync");

    std::vector<StWriteTensor> items;
    items.reserve(params.specs().size() * (save_opt ? 3U : 1U));
    for (const ParamSpec& spec : params.specs()) {
        items.push_back(
            StWriteTensor{
                spec.name,
                StDtype::F32,
                spec.shape,
                std::as_bytes(
                    std::span<const float>(h_weights.data() + spec.offset_elems, spec.numel)
                ),
            }
        );
        if (save_opt) {
            items.push_back(
                StWriteTensor{
                    "opt.m." + spec.name,
                    StDtype::F32,
                    spec.shape,
                    std::as_bytes(
                        std::span<const float>(h_m.data() + spec.offset_elems, spec.numel)
                    ),
                }
            );
            items.push_back(
                StWriteTensor{
                    "opt.v." + spec.name,
                    StDtype::F32,
                    spec.shape,
                    std::as_bytes(
                        std::span<const float>(h_v.data() + spec.offset_elems, spec.numel)
                    ),
                }
            );
        }
    }

    std::map<std::string, std::string> md;
    md["format"] = std::string(kCheckpointFormatV2);
    md["wire"] = std::to_string(kWireVersion);
    md["utility"] = std::string(kCheckpointUtilityV1);
    md["config"] = format_config_json(params.config());
    md["updates"] = std::to_string(meta.updates);
    md["dtype"] = "fp32";
    md["param_count"] = std::to_string(params.total_numel());
    md["tensor_schema"] = "hydra3.nn.v1:" + std::string(params.config().scorer_name());
    md["opt"] = save_opt ? format_opt_json(meta.opt_cfg, step) : "null";
    md["rng"] = meta.has_rng ? ("{\"seed\":" + std::to_string(meta.rng_seed) + "}") : "null";
    if (!meta.bc_state_json.empty()) {
        md["bc_state"] = meta.bc_state_json;
    }

    write_safetensors_atomic(path, items, md);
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
            cuda_check(
                cudaMemcpyAsync(
                    optim->m_base(),
                    h_m.data(),
                    params.padded_numel() * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "load_checkpoint_v2 opt.m H2D"
            );
            cuda_check(
                cudaMemcpyAsync(
                    optim->v_base(),
                    h_v.data(),
                    params.padded_numel() * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "load_checkpoint_v2 opt.v H2D"
            );
            const std::uint32_t step = meta.opt_step;
            cuda_check(
                cudaMemcpyAsync(
                    optim->d_step_t(),
                    &step,
                    sizeof(step),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "load_checkpoint_v2 opt step H2D"
            );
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

}  // namespace hydra3
