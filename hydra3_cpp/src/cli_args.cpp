#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/seed.hpp"

namespace hydra3::cli {

namespace {

// Fast deterministic shuffle built from SplitMix64 and the Lemire unbiased range method.
struct FastRng {
    std::uint64_t state = 0U;

    explicit FastRng(std::uint64_t seed) noexcept : state(seed ^ 0xA0761D6478BD642FULL) {}

    [[nodiscard]] std::uint64_t next() noexcept {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

    [[nodiscard]] std::uint32_t uniform(std::uint32_t upper) noexcept {
        std::uint64_t m = static_cast<std::uint64_t>(static_cast<std::uint32_t>(next())) * upper;
        auto l = static_cast<std::uint32_t>(m);
        if (l < upper) {
            const std::uint32_t t = (0U - upper) % upper;
            while (l < t) {
                m = static_cast<std::uint64_t>(static_cast<std::uint32_t>(next())) * upper;
                l = static_cast<std::uint32_t>(m);
            }
        }
        return static_cast<std::uint32_t>(m >> 32U);
    }
};

constexpr std::array<std::pair<const char*, CliPrecision>, 5U> kPrecisionTable = {{
    {"fp32", CliPrecision::Fp32},
    {"tf32", CliPrecision::Tf32},
    {"bf16_sr", CliPrecision::Bf16Sr},
    {"bf16", CliPrecision::Bf16},
    {"fp8", CliPrecision::Fp8},
}};

constexpr std::array<std::pair<const char*, hydra3::AnchorKlMode>, 3U> kKlModeTable = {{
    {"reverse", hydra3::AnchorKlMode::Reverse},
    {"forward", hydra3::AnchorKlMode::Forward},
    {"symmetric", hydra3::AnchorKlMode::Symmetric},
}};

[[nodiscard]] float parse_float_checked(std::string_view val, const char* flag, bool allow_zero) {
    const std::string s(val);
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(v) ||
        (allow_zero ? (v < 0.0F) : (v <= 0.0F))) {
        throw std::invalid_argument(
            std::string(flag) +
            (allow_zero ? " must be non-negative and finite" : " must be positive and finite")
        );
    }
    return v;
}

}  // namespace

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::int64_t unix_epoch_seconds() noexcept {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::seconds>(now).count();
}

void fast_shuffle_u32(std::uint32_t* data, std::size_t n, std::uint64_t seed) noexcept {
    if (n <= 1U) {
        return;
    }
    FastRng rng(seed);
    for (std::size_t i = n - 1U; i > 0U; --i) {
        std::swap(data[i], data[rng.uniform(static_cast<std::uint32_t>(i + 1U))]);
    }
}

std::string json_escape(std::string_view s) {
    static constexpr std::string_view kEsc = "\"\\\b\f\n\r\t";
    static constexpr std::string_view kCode = "\"\\bfnrt";
    std::string out;
    out.reserve(s.size() + 2U);
    out.push_back('"');
    for (const char c : s) {
        if (const std::size_t pos = kEsc.find(c); pos != std::string_view::npos) {
            out.push_back('\\');
            out.push_back(kCode[pos]);
        } else if (const auto uc = static_cast<unsigned char>(c); uc < 0x20U) {
            out += std::format("\\u{:04x}", static_cast<unsigned>(uc));
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

std::vector<std::string> expand_args(std::span<char*> raw_args) {
    std::vector<std::pair<std::string, int>> stack;
    for (std::size_t i = raw_args.size(); i > 1U; --i) {
        stack.emplace_back(std::string(raw_args[i - 1U]), 0);
    }
    std::vector<std::string> out;
    while (!stack.empty()) {
        auto [arg, depth] = std::move(stack.back());
        stack.pop_back();
        if (arg.size() <= 1U || arg[0] != '@') {
            out.push_back(std::move(arg));
            continue;
        }
        if (depth >= 8) {
            throw std::invalid_argument("@argsfile nesting depth exceeded");
        }
        const std::filesystem::path p(arg.substr(1U));
        std::ifstream in(p);
        if (!in) {
            throw std::runtime_error("failed to open @args file: " + p.string());
        }
        std::vector<std::string> toks;
        for (std::string line; std::getline(in, line);) {
            const std::size_t first = line.find_first_not_of(" \t\r\n");
            if (first != std::string::npos && line[first] != '#') {
                const std::size_t last = line.find_last_not_of(" \t\r\n");
                toks.push_back(line.substr(first, last - first + 1U));
            }
        }
        for (std::size_t k = toks.size(); k > 0U; --k) {
            stack.emplace_back(std::move(toks[k - 1U]), depth + 1);
        }
    }
    return out;
}

std::string_view require_arg(
    const std::vector<std::string>& args,
    std::size_t& idx,
    const char* flag
) {
    if (idx + 1U >= args.size()) {
        throw std::invalid_argument(std::string("missing value for ") + flag);
    }
    return args[++idx];
}

int parse_pos_int(std::string_view val, const char* flag) {
    int n = 0;
    const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), n);
    if (ec != std::errc{} || ptr != val.data() + val.size() || n < 1) {
        throw std::invalid_argument(std::string(flag) + " must be a positive integer");
    }
    return n;
}

std::uint64_t parse_u64(std::string_view val, const char* flag) {
    std::uint64_t n = 0U;
    const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), n);
    if (ec != std::errc{} || ptr != val.data() + val.size()) {
        throw std::invalid_argument(std::string(flag) + " must be an unsigned 64-bit integer");
    }
    return n;
}

float parse_pos_float(std::string_view val, const char* flag) {
    return parse_float_checked(val, flag, false);
}

float parse_nonneg_float(std::string_view val, const char* flag) {
    return parse_float_checked(val, flag, true);
}

CliPrecision parse_precision_mode(std::string_view val) {
    for (const auto& [name, mode] : kPrecisionTable) {
        if (val == name) {
            return mode;
        }
    }
    throw std::invalid_argument("invalid --precision: must be fp32, tf32, bf16_sr, bf16, or fp8");
}

const char* cli_precision_name(CliPrecision p) noexcept {
    for (const auto& [name, mode] : kPrecisionTable) {
        if (p == mode) {
            return name;
        }
    }
    return "bf16";
}

bool parse_precision_fp8(std::string_view val) {
    if (val == "bf16" || val == "fp8") {
        return val == "fp8";
    }
    throw std::invalid_argument("invalid --precision: must be bf16 or fp8");
}

hydra3::AnchorKlMode parse_kl_loss_mode(std::string_view val) {
    for (const auto& [name, mode] : kKlModeTable) {
        if (val == name) {
            return mode;
        }
    }
    throw std::invalid_argument("invalid --kl-loss-mode: must be reverse, forward, or symmetric");
}

const char* anchor_kl_mode_name(hydra3::AnchorKlMode mode) noexcept {
    for (const auto& [name, m] : kKlModeTable) {
        if (mode == m) {
            return name;
        }
    }
    return "reverse";
}

std::filesystem::path generation_record_path(
    const std::filesystem::path& base,
    std::uint64_t generation,
    int total_generations
) {
    if (total_generations == 1) {
        return base;
    }
    return base.parent_path() /
        (base.stem().string() + ".generation-" + std::to_string(generation) +
         base.extension().string());
}

float cosine_decay_scalar(
    float hi,
    float lo,
    std::uint64_t gen,
    std::uint64_t total_gens
) noexcept {
    if (total_gens <= 1U || gen == 0U) {
        return hi;
    }
    if (gen >= total_gens - 1U) {
        return lo;
    }
    const double prog = static_cast<double>(gen) / static_cast<double>(total_gens - 1U);
    return lo + (hi - lo) * static_cast<float>(0.5 * (1.0 + std::cos(std::numbers::pi * prog)));
}

void fill_generation_seeds(
    std::vector<std::uint64_t>& lane_seeds,
    std::uint64_t gen_seed,
    const char* tag,
    int crn_group
) {
    const std::size_t group = (crn_group > 1) ? static_cast<std::size_t>(crn_group) : 1U;
    for (std::size_t g = 0U; g < lane_seeds.size(); ++g) {
        const std::uint64_t key_idx = (group > 1U) ? (g / group) : g;
        lane_seeds[g] = hydra3::derive_seed(gen_seed, tag, key_idx);
    }
}

}  // namespace hydra3::cli
