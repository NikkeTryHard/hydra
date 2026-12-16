#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "hydra3/build_info.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/checkpoint.hpp"

namespace hydra3::v71 {

namespace {

constexpr std::string_view kWs = " \t\n\r";

class V71JsonReader {
public:
    explicit V71JsonReader(std::string_view s) noexcept : s_(s) {}

    void ws() noexcept {
        pos_ = std::min(s_.size(), s_.find_first_not_of(kWs, pos_));
    }

    [[nodiscard]] char peek() {
        ws();
        if (pos_ >= s_.size()) {
            throw std::runtime_error("unexpected end of v7.1 metadata JSON");
        }
        return s_[pos_];
    }

    void expect(char ch) {
        if (peek() != ch) {
            throw std::runtime_error(std::string("v7.1 metadata JSON: expected '") + ch + "'");
        }
        ++pos_;
    }

    [[nodiscard]] bool consume(std::string_view lit) noexcept {
        ws();
        const bool ok = (s_.substr(pos_, lit.size()) == lit);
        pos_ += ok ? lit.size() : 0U;
        return ok;
    }

    [[nodiscard]] std::string str() {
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
                throw std::runtime_error("truncated escape in v7.1 JSON");
            }
            const char e = s_[pos_++];
            out.push_back((e == 'n') ? '\n' : ((e == 'r') ? '\r' : ((e == 't') ? '\t' : e)));
        }
        throw std::runtime_error("unterminated string in v7.1 JSON");
    }

    template <typename T>
    [[nodiscard]] T parse_val(std::string_view chars, const char* what) {
        ws();
        const std::size_t st = pos_;
        pos_ = std::min(s_.size(), s_.find_first_not_of(chars, pos_));
        T v{};
        const auto [p, ec] = std::from_chars(s_.data() + st, s_.data() + pos_, v);
        if (pos_ == st || ec != std::errc{} || p != s_.data() + pos_) {
            throw std::runtime_error(std::string("invalid ") + what + " in v7.1 JSON");
        }
        return v;
    }

    [[nodiscard]] double num() {
        const auto v = parse_val<double>("0123456789-+.eE", "number");
        if (!std::isfinite(v)) {
            throw std::runtime_error("non-finite number in v7.1 JSON");
        }
        return v;
    }

    [[nodiscard]] std::uint64_t u64() {
        return parse_val<std::uint64_t>("0123456789", "uint64");
    }

    [[nodiscard]] bool boolean() {
        const bool t = consume("true");
        if (t || consume("false")) {
            return t;
        }
        throw std::runtime_error("expected boolean in v7.1 JSON");
    }

    void skip() {
        std::vector<char> stk;
        do {
            const char c = peek();
            if (c == '"') {
                (void)str();
            } else if (c == '{' || c == '[') {
                stk.push_back((c == '{') ? '}' : ']');
                ++pos_;
            } else if (!stk.empty() && (c == '}' || c == ']')) {
                expect(stk.back());
                stk.pop_back();
            } else if (!stk.empty() && (c == ':' || c == ',')) {
                ++pos_;
            } else if (!consume("true") && !consume("false") && !consume("null")) {
                (void)num();
            }
        } while (!stk.empty());
    }

    template <typename Fn>
    void each(const Fn& fn) {
        expect('{');
        if (consume("}")) {
            return;
        }
        do {
            const std::string k = str();
            expect(':');
            fn(k);
        } while (consume(","));
        expect('}');
    }

private:
    std::string_view s_;
    std::size_t pos_ = 0U;
};

template <typename T>
[[nodiscard]] T parse_uint(std::string_view s, const char* k, const std::string& suf) {
    T v{};
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || p != s.data() + s.size()) {
        throw std::runtime_error(std::string("invalid v7.1 ") + k + ": " + std::string(s) + suf);
    }
    return v;
}

[[nodiscard]] V71ModelConfig parse_v71_config(std::string_view json) {
    V71JsonReader r(json);
    V71ModelConfig c{};
    const std::array<std::pair<std::string_view, int*>, 12U> ints = {{
        {"width", &c.width},
        {"depth", &c.depth},
        {"heads", &c.heads},
        {"ff", &c.ff},
        {"token_width", &c.token_width},
        {"num_actions", &c.num_actions},
        {"critic_classes", &c.critic_classes},
        {"pma_seeds", &c.pma_seeds},
        {"hl_gauss_bins", &c.hl_gauss_bins},
        {"belief_rank", &c.belief_rank},
        {"b3_outcome_classes", &c.b3_outcome_classes},
        {"priv_feat_dim", &c.priv_feat_dim},
    }};
    r.each([&](const std::string& k) {
        for (const auto& [name, dst] : ints) {
            if (k == name) {
                *dst = static_cast<int>(r.u64());
                return;
            }
        }
        if (k == "logit_softcap") {
            c.logit_softcap = static_cast<float>(r.num());
        } else if (k == "rms_eps") {
            c.rms_eps = static_cast<float>(r.num());
        } else if (k == "enable_belief_heads") {
            c.enable_belief_heads = r.boolean();
        } else if (k == "is_priv_critic") {
            c.is_priv_critic = r.boolean();
        } else {
            r.skip();
        }
    });
    c.validate();
    return c;
}

[[nodiscard]] std::string format_v71_config(const V71ModelConfig& c) {
    const auto b = [](bool v) {
        return v ? "true" : "false";
    };
    return std::format(
        R"({{"b3_outcome_classes":{},"belief_rank":{},"critic_classes":{},"depth":{},"enable_belief_heads":{},"ff":{},"heads":{},"hl_gauss_bins":{},"is_priv_critic":{},"logit_softcap":{:.9g},"num_actions":{},"pma_seeds":{},"priv_feat_dim":{},"rms_eps":{:.9g},"token_width":{},"width":{}}})",
        c.b3_outcome_classes,
        c.belief_rank,
        c.critic_classes,
        c.depth,
        b(c.enable_belief_heads),
        c.ff,
        c.heads,
        c.hl_gauss_bins,
        b(c.is_priv_critic),
        static_cast<double>(c.logit_softcap),
        c.num_actions,
        c.pma_seeds,
        c.priv_feat_dim,
        static_cast<double>(c.rms_eps),
        c.token_width,
        c.width
    );
}

}  // namespace

V71BcStateJson parse_v71_bc_state_json(std::string_view json) {
    V71BcStateJson out{};
    if (json.empty()) {
        return out;
    }
    V71JsonReader r(json);
    if (r.consume("null")) {
        return out;
    }
    const std::array<std::pair<std::string_view, std::size_t*>, 4U> szf = {{
        {"epoch", &out.epoch},
        {"chunk_idx", &out.chunk_idx},
        {"next_game_cursor", &out.next_game_cursor},
        {"next_decision_offset", &out.next_decision_offset},
    }};
    r.each([&](const std::string& k) {
        for (const auto& [name, dst] : szf) {
            if (k == name) {
                *dst = static_cast<std::size_t>(r.u64());
                return;
            }
        }
        if (k == "decisions_seen") {
            out.decisions_seen = r.u64();
        } else if (k == "best_val_ce") {
            const double v = r.num();
            if (std::isfinite(v) && v > 0.0) {
                out.best_val_ce = v;
                out.has_best_val_ce = true;
            }
        } else {
            r.skip();
        }
    });
    return out;
}

std::string format_v71_bc_state_json(const V71BcStateJson& st) {
    const std::string best =
        (st.has_best_val_ce && std::isfinite(st.best_val_ce) && st.best_val_ce > 0.0)
        ? std::format(R"(,"best_val_ce":{:.8f})", st.best_val_ce)
        : std::string{};
    return std::format(
        R"({{"epoch":{},"chunk_idx":{},"next_game_cursor":{},"next_decision_offset":{},"decisions_seen":{}{}}})",
        st.epoch,
        st.chunk_idx,
        st.next_game_cursor,
        st.next_decision_offset,
        st.decisions_seen,
        best
    );
}

std::map<std::string, std::string> build_v71_checkpoint_metadata_map(
    const V71ModelConfig& cfg,
    std::size_t total_numel,
    bool save_opt,
    std::uint32_t step,
    const V71CheckpointMeta& meta
) {
    const std::string wire = std::to_string(kWireVersionV71);
    auto nn = [](const char* p, const char* fb) {
        return (p != nullptr) ? p : fb;
    };
    const BuildInfo& bi = get_build_info();
    std::map<std::string, std::string> md{
        {"format", std::string(kCheckpointFormatV71)},
        {"arch_version",
         meta.arch_version.empty() ? std::string(kArchVersionV71) : meta.arch_version},
        {"wire", wire},
        {"wire_version", wire},
        {"config", format_v71_config(cfg)},
        {"dtype", "fp32"},
        {"param_count", std::to_string(total_numel)},
        {"updates", std::to_string(meta.updates)},
        {"opt_step", std::to_string(step)},
        {"has_optimizer", save_opt ? "true" : "false"},
        {"rng", meta.has_rng ? ("{\"seed\":" + std::to_string(meta.rng_seed) + "}") : "null"},
        {"git_sha", nn(bi.git_sha, "unknown")},
        {"git_branch", nn(bi.git_branch, "unknown")},
        {"git_dirty", bi.git_dirty ? "true" : "false"},
        {"git_diff_sha256", nn(bi.git_diff_sha256, "")},
        {"binary_sha256", compute_self_binary_sha256()},
        {"build_type", nn(bi.build_type, "")},
        {"cuda_archs", nn(bi.cuda_archs, "")},
        {"precision", meta.precision.empty() ? std::string("fp32") : meta.precision},
    };
    if (meta.has_rng) {
        md["rng_seed"] = std::to_string(meta.rng_seed);
    }
    if (meta.phase_idx > 0U || !meta.run_id.empty() || !meta.lineage_json.empty()) {
        md["phase_idx"] = std::to_string(meta.phase_idx);
    }
    const std::array<std::pair<const char*, std::string_view>, 9U> opt_f = {{
        {"bc_state_json", meta.bc_state_json},
        {"provenance_json", meta.provenance_json},
        {"lineage_json", meta.lineage_json},
        {"run_id", meta.run_id},
        {"parent_ckpt_path", meta.parent_ckpt_path},
        {"parent_ckpt_sha256", meta.parent_ckpt_sha256},
        {"anchor_ckpt_sha256", meta.anchor_ckpt_sha256},
        {"cli_argv_json", meta.cli_argv_json},
        {"soup_sources_json", meta.soup_sources_json},
    }};
    for (const auto& [k, v] : opt_f) {
        if (!v.empty()) {
            md[k] = std::string(v);
        }
    }
    return md;
}

V71CheckpointMeta parse_v71_checkpoint_metadata_map(
    const std::map<std::string, std::string>& md,
    const std::filesystem::path& path_for_err
) {
    const std::string suf =
        path_for_err.empty() ? std::string{} : (" (" + path_for_err.string() + ")");
    auto req = [&](const char* k) -> const std::string& {
        const auto it = md.find(k);
        if (it == md.end()) {
            throw std::runtime_error(std::string("v7.1 checkpoint missing key: ") + k + suf);
        }
        return it->second;
    };
    auto opt = [&](const char* k) -> std::string_view {
        const auto it = md.find(k);
        return (it != md.end() && it->second != "null") ? std::string_view(it->second)
                                                        : std::string_view{};
    };
    if (req("format") != kCheckpointFormatV71) {
        throw std::runtime_error("unsupported v7.1 format: " + req("format") + suf);
    }
    const std::string_view wire = !opt("wire_version").empty() ? opt("wire_version") : opt("wire");
    if (wire != std::to_string(kWireVersionV71)) {
        throw std::runtime_error("incompatible v7.1 wire_version: " + std::string(wire) + suf);
    }
    V71CheckpointMeta meta{};
    meta.config = parse_v71_config(req("config"));
    if (const auto s = opt("param_count"); !s.empty() &&
        parse_uint<std::uint64_t>(s, "param_count", suf) != meta.config.parameter_count()) {
        throw std::runtime_error("v7.1 param_count mismatch vs config" + suf);
    }
    if (const auto s = opt("updates"); !s.empty()) {
        meta.updates = parse_uint<std::uint64_t>(s, "updates", suf);
    }
    if (const auto s = opt("opt_step"); !s.empty()) {
        meta.opt_step = parse_uint<std::uint32_t>(s, "opt_step", suf);
    }
    if (const auto s = opt("has_optimizer"); !s.empty()) {
        meta.has_optimizer = (s == "true" || s == "1");
    }
    if (const auto s = opt("phase_idx"); !s.empty()) {
        meta.phase_idx = parse_uint<std::uint32_t>(s, "phase_idx", suf);
    }
    if (const auto s = opt("rng_seed"); !s.empty()) {
        meta.has_rng = true;
        meta.rng_seed = parse_uint<std::uint64_t>(s, "rng_seed", suf);
    } else if (const auto rng = opt("rng"); !rng.empty()) {
        V71JsonReader r(rng);
        meta.has_rng = true;
        r.each([&](const std::string& k) {
            if (k == "seed") {
                meta.rng_seed = r.u64();
            } else {
                r.skip();
            }
        });
    }
    const std::array<std::pair<const char*, std::string*>, 13U> sf = {{
        {"bc_state", &meta.bc_state_json},
        {"bc_state_json", &meta.bc_state_json},
        {"provenance_json", &meta.provenance_json},
        {"resume_lineage_json", &meta.lineage_json},
        {"lineage_json", &meta.lineage_json},
        {"run_id", &meta.run_id},
        {"parent_ckpt_path", &meta.parent_ckpt_path},
        {"parent_ckpt_sha256", &meta.parent_ckpt_sha256},
        {"anchor_ckpt_sha256", &meta.anchor_ckpt_sha256},
        {"cli_argv_json", &meta.cli_argv_json},
        {"arch_version", &meta.arch_version},
        {"precision", &meta.precision},
        {"soup_sources_json", &meta.soup_sources_json},
    }};
    for (const auto& [k, dst] : sf) {
        if (const auto s = opt(k); !s.empty()) {
            *dst = std::string(s);
        }
    }
    return meta;
}

bool is_v71_checkpoint(const std::filesystem::path& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec)) {
        return false;
    }
    try {
        const SafeTensorsFile st(path);
        const auto& md = st.metadata();
        const auto itf = md.find("format");
        const auto ita = md.find("arch_version");
        return (itf != md.end() && itf->second == kCheckpointFormatV71) ||
            (ita != md.end() && ita->second == kArchVersionV71);
    } catch (...) {
        return false;
    }
}

namespace {

[[nodiscard]] bool v71_float_close(float a, float b) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return false;
    }
    const float tol = std::max(1.0e-6F, 1.0e-5F * std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= tol;
}

}  // namespace

bool v71_model_configs_match(const V71ModelConfig& a, const V71ModelConfig& b) noexcept {
    return a.width == b.width && a.depth == b.depth && a.heads == b.heads && a.ff == b.ff &&
        a.token_width == b.token_width && a.num_actions == b.num_actions &&
        a.critic_classes == b.critic_classes && a.pma_seeds == b.pma_seeds &&
        a.hl_gauss_bins == b.hl_gauss_bins && a.belief_rank == b.belief_rank &&
        a.b3_outcome_classes == b.b3_outcome_classes && a.priv_feat_dim == b.priv_feat_dim &&
        v71_float_close(a.logit_softcap, b.logit_softcap) &&
        v71_float_close(a.rms_eps, b.rms_eps) && a.enable_belief_heads == b.enable_belief_heads &&
        a.is_priv_critic == b.is_priv_critic;
}

V71CheckpointMeta read_v71_checkpoint_meta(const std::filesystem::path& path) {
    const SafeTensorsFile st(path);
    return parse_v71_checkpoint_metadata_map(st.metadata(), path);
}

}  // namespace hydra3::v71
