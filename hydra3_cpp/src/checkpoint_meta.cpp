#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "hydra3/build_info.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/io_safetensors.hpp"

namespace hydra3 {

namespace {

constexpr std::string_view kWs = " \t\n\r";

// Minimal strict JSON object reader for checkpoint metadata strings (`config`, `opt`, `rng`).
class MetaJsonReader {
public:
    explicit MetaJsonReader(std::string_view s) : s_(s) {}

    void skip_ws() noexcept {
        pos_ = std::min(s_.size(), s_.find_first_not_of(kWs, pos_));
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

    [[nodiscard]] bool consume(std::string_view lit) noexcept {
        skip_ws();
        if (s_.substr(pos_, lit.size()) != lit) {
            return false;
        }
        pos_ += lit.size();
        return true;
    }

    [[nodiscard]] std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) {
                throw std::runtime_error("truncated escape in metadata JSON");
            }
            const char e = s_[pos_++];
            out.push_back((e == 'n') ? '\n' : ((e == 'r') ? '\r' : ((e == 't') ? '\t' : e)));
        }
        throw std::runtime_error("unterminated string in metadata JSON");
    }

    [[nodiscard]] double parse_number() {
        skip_ws();
        const std::size_t start = pos_;
        pos_ = std::min(s_.size(), s_.find_first_not_of("0123456789-+.eE", pos_));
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
        pos_ = std::min(s_.size(), s_.find_first_not_of("0123456789", pos_));
        std::uint64_t val = 0U;
        const auto [ptr, ec] = std::from_chars(s_.data() + start, s_.data() + pos_, val);
        if (ec != std::errc{} || ptr != s_.data() + pos_) {
            throw std::runtime_error("expected uint64 in metadata JSON");
        }
        return val;
    }

    [[nodiscard]] bool parse_bool() {
        const bool is_true = consume("true");
        if (is_true || consume("false")) {
            return is_true;
        }
        throw std::runtime_error("expected boolean in metadata JSON");
    }

    void skip_value() {
        std::vector<char> stack;
        do {
            const char c = peek();
            if (c == '"') {
                (void)parse_string();
            } else if (c == '{' || c == '[') {
                stack.push_back(c == '{' ? '}' : ']');
                ++pos_;
            } else if (!stack.empty() && (c == '}' || c == ']')) {
                expect(stack.back());
                stack.pop_back();
            } else if (!stack.empty() && (c == ':' || c == ',')) {
                ++pos_;
            } else if (!consume("true") && !consume("false") && !consume("null")) {
                (void)parse_number();
            }
        } while (!stack.empty());
    }

    template <typename Fn>
    void for_each_field(const Fn& on_field) {
        expect('{');
        if (consume("}")) {
            return;
        }
        do {
            const std::string key = parse_string();
            expect(':');
            on_field(key);
        } while (consume(","));
        expect('}');
    }

private:
    std::string_view s_;
    std::size_t pos_ = 0U;
};

[[nodiscard]] ModelConfig parse_model_config_json(std::string_view json) {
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
            if (sc != "edit" && sc != "plain") {
                throw std::runtime_error("unknown scorer in checkpoint config: " + sc);
            }
            cfg.scorer = (sc == "edit") ? ScorerKind::Edit : ScorerKind::Plain;
        } else {
            r.skip_value();
        }
    });
    cfg.validate();
    return cfg;
}

void parse_opt_json(std::string_view json, CheckpointMeta& meta) {
    MetaJsonReader r(json);
    if (r.consume("null")) {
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

[[nodiscard]] std::uint64_t parse_u64_strict(
    std::string_view s,
    const char* key,
    const std::string& suffix
) {
    std::uint64_t val = 0U;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (ec != std::errc{} || ptr != s.data() + s.size()) {
        throw std::runtime_error(
            std::string("invalid checkpoint ") + key + " metadata: " + std::string(s) + suffix
        );
    }
    return val;
}

[[nodiscard]] std::optional<double> parse_opt_double(
    const std::map<std::string, std::string>& md,
    const char* key,
    bool pos_only,
    const std::string& suffix
) {
    const auto it = md.find(key);
    if (it == md.end() || it->second.empty() || it->second == "null") {
        return std::nullopt;
    }
    char* end = nullptr;
    const double v = std::strtod(it->second.c_str(), &end);
    if (end == it->second.c_str() || *end != '\0' || !std::isfinite(v) || (pos_only && v <= 0.0)) {
        throw std::runtime_error(
            std::string("invalid checkpoint ") + key + " metadata: " + it->second + suffix
        );
    }
    return v;
}

[[nodiscard]] std::string json_quote_sv(std::string_view s) {
    static constexpr std::string_view kEsc = "\"\\\b\f\n\r\t";
    static constexpr std::string_view kCode = "\"\\bfnrt";
    std::string out;
    out.reserve(s.size() + 2U);
    out.push_back('"');
    for (const char ch : s) {
        if (const std::size_t pos = kEsc.find(ch); pos != std::string_view::npos) {
            out.push_back('\\');
            out.push_back(kCode[pos]);
        } else if (const auto uc = static_cast<unsigned char>(ch); uc < 0x20U) {
            out += std::format("\\u{:04x}", static_cast<unsigned>(uc));
        } else {
            out.push_back(ch);
        }
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] std::string_view trim_ws(std::string_view s) noexcept {
    const std::size_t first = s.find_first_not_of(kWs);
    return (first == std::string_view::npos)
        ? std::string_view{}
        : s.substr(first, s.find_last_not_of(kWs) - first + 1U);
}

}  // namespace

std::map<std::string, std::string> build_checkpoint_metadata_map(
    const ModelConfig& cfg,
    std::size_t total_numel,
    bool save_opt,
    std::uint32_t step,
    const CheckpointMeta& meta
) {
    auto nonnull = [](const char* p, const char* fb) {
        return (p != nullptr) ? p : fb;
    };
    const BuildInfo& bi = get_build_info();
    std::map<std::string, std::string> md{
        {"format", std::string(kCheckpointFormatV2)},
        {"wire", std::to_string(kWireVersion)},
        {"utility", std::string(kCheckpointUtilityV1)},
        {"config",
         std::format(
             R"({{"attn_res":{},"critic_classes":{},"depth":{},"ff":{},"gated_attn":{},"heads":{},"scorer":"{}","width":{}}})",
             cfg.attn_res ? "true" : "false",
             cfg.critic_classes,
             cfg.depth,
             cfg.ff,
             cfg.gated_attn ? "true" : "false",
             cfg.heads,
             cfg.scorer_name(),
             cfg.width
         )},
        {"updates", std::to_string(meta.updates)},
        {"dtype", "fp32"},
        {"param_count", std::to_string(total_numel)},
        {"tensor_schema", "hydra3.nn.v1:" + std::string(cfg.scorer_name())},
        {"opt",
         save_opt
             ? std::format(
                   R"({{"betas":[{:.9g},{:.9g}],"decoupled_weight_decay":true,"eps":{:.9g},"lr":{:.9g},"step":{},"weight_decay":{:.9g}}})",
                   static_cast<double>(meta.opt_cfg.beta1),
                   static_cast<double>(meta.opt_cfg.beta2),
                   static_cast<double>(meta.opt_cfg.eps),
                   static_cast<double>(meta.opt_cfg.lr),
                   step,
                   static_cast<double>(meta.opt_cfg.weight_decay)
               )
             : "null"},
        {"rng", meta.has_rng ? ("{\"seed\":" + std::to_string(meta.rng_seed) + "}") : "null"},
        {"git_sha", nonnull(bi.git_sha, "unknown")},
        {"git_branch", nonnull(bi.git_branch, "unknown")},
        {"git_dirty", bi.git_dirty ? "true" : "false"},
        {"git_diff_sha256", nonnull(bi.git_diff_sha256, "")},
        {"binary_sha256", compute_self_binary_sha256()},
        {"build_type", nonnull(bi.build_type, "")},
        {"cuda_archs", nonnull(bi.cuda_archs, "")},
        {"arch_version", meta.arch_version.empty() ? std::string("v7") : meta.arch_version},
        {"wire_version", std::to_string(kWireVersion)},
        {"precision", meta.precision.empty() ? std::string("fp32") : meta.precision},
    };
    if (meta.has_ppo_lambda) {
        md["ppo_lambda"] = std::format("{:.9g}", static_cast<double>(meta.ppo_lambda));
    }
    if (meta.has_ppo_best_eval_pt10 && std::isfinite(meta.ppo_best_eval_pt10)) {
        md["ppo_best_eval_pt10"] = std::format("{:.12g}", meta.ppo_best_eval_pt10);
    }
    if (meta.phase_idx > 0U || !meta.run_id.empty() || !meta.lineage_json.empty()) {
        md["phase_idx"] = std::to_string(meta.phase_idx);
    }
    const std::array<std::pair<const char*, std::string_view>, 8U> opt_fields = {{
        {"bc_state", meta.bc_state_json},
        {"run_id", meta.run_id},
        {"parent_ckpt_path", meta.parent_ckpt_path},
        {"parent_ckpt_sha256", meta.parent_ckpt_sha256},
        {"anchor_ckpt_sha256", meta.anchor_ckpt_sha256},
        {"cli_argv_json", meta.cli_argv_json},
        {"provenance_json", meta.provenance_json},
        {"resume_lineage_json", meta.lineage_json},
    }};
    for (const auto& [key, val] : opt_fields) {
        if (!val.empty()) {
            md[key] = std::string(val);
        }
    }
    return md;
}

CheckpointMeta parse_checkpoint_metadata_map(
    const std::map<std::string, std::string>& md,
    const std::filesystem::path& path_for_err
) {
    const std::string suffix =
        path_for_err.empty() ? std::string{} : (" (" + path_for_err.string() + ")");
    auto req = [&](const char* k) -> const std::string& {
        const auto it = md.find(k);
        if (it == md.end()) {
            throw std::runtime_error(std::string("checkpoint missing metadata key: ") + k + suffix);
        }
        return it->second;
    };
    auto opt = [&](const char* k) -> std::string_view {
        const auto it = md.find(k);
        return (it != md.end() && it->second != "null") ? std::string_view(it->second)
                                                        : std::string_view{};
    };
    if (req("format") != kCheckpointFormatV2) {
        throw std::runtime_error("unsupported checkpoint format: " + req("format") + suffix);
    }
    if (req("wire") != std::to_string(kWireVersion)) {
        throw std::runtime_error("incompatible checkpoint wire version: " + req("wire") + suffix);
    }
    if (req("utility") != kCheckpointUtilityV1) {
        throw std::runtime_error(
            "incompatible checkpoint utility contract: " + req("utility") + suffix
        );
    }
    CheckpointMeta meta{};
    meta.config = parse_model_config_json(req("config"));
    meta.updates = parse_u64_strict(req("updates"), "updates", suffix);
    if (const auto it = md.find("param_count"); it != md.end() &&
        parse_u64_strict(it->second, "param_count", suffix) != meta.config.parameter_count()) {
        throw std::runtime_error("checkpoint param_count mismatch vs config" + suffix);
    }
    if (const auto it = md.find("opt"); it != md.end()) {
        parse_opt_json(it->second, meta);
    }
    if (const auto rng = opt("rng"); !rng.empty()) {
        MetaJsonReader r(rng);
        meta.has_rng = true;
        r.for_each_field([&](const std::string& key) {
            if (key == "seed") {
                meta.rng_seed = r.parse_u64();
            } else {
                r.skip_value();
            }
        });
    }
    if (const auto lam = parse_opt_double(md, "ppo_lambda", true, suffix)) {
        meta.has_ppo_lambda = true;
        meta.ppo_lambda = static_cast<float>(*lam);
    }
    if (const auto best = parse_opt_double(md, "ppo_best_eval_pt10", false, suffix)) {
        meta.has_ppo_best_eval_pt10 = true;
        meta.ppo_best_eval_pt10 = *best;
    }
    const std::array<std::pair<const char*, std::string*>, 11U> str_fields = {{
        {"bc_state", &meta.bc_state_json},
        {"provenance_json", &meta.provenance_json},
        {"run_id", &meta.run_id},
        {"parent_ckpt_path", &meta.parent_ckpt_path},
        {"parent_ckpt_sha256", &meta.parent_ckpt_sha256},
        {"anchor_ckpt_sha256", &meta.anchor_ckpt_sha256},
        {"cli_argv_json", &meta.cli_argv_json},
        {"lineage_json", &meta.lineage_json},
        {"resume_lineage_json", &meta.lineage_json},
        {"arch_version", &meta.arch_version},
        {"precision", &meta.precision},
    }};
    for (const auto& [key, dst] : str_fields) {
        if (const auto s = opt(key); !s.empty()) {
            *dst = std::string(s);
        }
    }
    if (const auto s = opt("phase_idx"); !s.empty()) {
        const std::uint64_t raw = parse_u64_strict(s, "phase_idx", suffix);
        if (raw > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("checkpoint phase_idx overflow: " + std::string(s) + suffix);
        }
        meta.phase_idx = static_cast<std::uint32_t>(raw);
    }
    return meta;
}

std::string append_resume_lineage_json(
    std::string_view prev_lineage_json,
    std::uint32_t phase_idx,
    std::uint64_t updates,
    std::string_view parent_sha256
) {
    const BuildInfo& bi = get_build_info();
    const std::string entry = std::format(
        R"({{"phase_idx":{},"updates":{},"git_sha":{},"git_dirty":{},"git_diff_sha256":{},"parent_sha256":{}}})",
        phase_idx,
        updates,
        json_quote_sv((bi.git_sha != nullptr) ? bi.git_sha : "unknown"),
        bi.git_dirty ? "true" : "false",
        json_quote_sv((bi.git_diff_sha256 != nullptr) ? bi.git_diff_sha256 : ""),
        json_quote_sv(parent_sha256)
    );
    const std::string_view trimmed = trim_ws(prev_lineage_json);
    if (trimmed.empty() || trimmed == "null" || trimmed == "[]") {
        return "[" + entry + "]";
    }
    if (trimmed.size() >= 2U && trimmed.front() == '[' && trimmed.back() == ']') {
        const std::string_view inner = trim_ws(trimmed.substr(1U, trimmed.size() - 2U));
        return inner.empty() ? ("[" + entry + "]") : ("[" + std::string(inner) + "," + entry + "]");
    }
    if (trimmed.size() >= 2U && trimmed.front() == '{' && trimmed.back() == '}') {
        return "[" + std::string(trimmed) + "," + entry + "]";
    }
    return "[" + entry + "]";
}

CheckpointMeta read_checkpoint_meta(const std::filesystem::path& path) {
    const SafeTensorsFile st(path);
    return parse_checkpoint_metadata_map(st.metadata(), path);
}

BcStateJson parse_bc_state_json(std::string_view json) {
    BcStateJson out{};
    if (json.empty()) {
        return out;
    }
    MetaJsonReader r(json);
    if (r.consume("null")) {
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

}  // namespace hydra3
