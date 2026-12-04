#include "cli_common.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"

namespace hydra3::cli {

namespace {

// Fast deterministic shuffle built from SplitMix64 and the Lemire unbiased range
// method. It takes about 4 ms for one million u32 values.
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

}  // namespace

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void fast_shuffle_u32(std::uint32_t* data, std::size_t n, std::uint64_t seed) noexcept {
    if (n <= 1U) {
        return;
    }
    FastRng rng(seed);
    for (std::size_t i = n - 1U; i > 0U; --i) {
        const std::size_t j = rng.uniform(static_cast<std::uint32_t>(i + 1U));
        std::swap(data[i], data[j]);
    }
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2U);
    out.push_back('"');
    for (const char c : s) {
        if (c == '"') {
            out += "\\\"";
        } else if (c == '\\') {
            out += "\\\\";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

std::vector<std::string> expand_args(std::span<char*> raw_args) {
    struct WorkItem {
        std::string arg;
        int depth = 0;
    };

    std::vector<WorkItem> stack;
    if (raw_args.size() > 1U) {
        stack.reserve(raw_args.size() - 1U);
        for (std::size_t i = raw_args.size(); i > 1U; --i) {
            stack.push_back(WorkItem{std::string(raw_args[i - 1U]), 0});
        }
    }

    std::vector<std::string> out;
    while (!stack.empty()) {
        WorkItem item = std::move(stack.back());
        stack.pop_back();
        if (item.arg.size() > 1U && item.arg[0] == '@') {
            if (item.depth >= 8) {
                throw std::invalid_argument("@argsfile nesting depth exceeded");
            }
            const std::filesystem::path p(item.arg.substr(1U));
            std::ifstream in(p);
            if (!in) {
                throw std::runtime_error("failed to open @args file: " + p.string());
            }
            std::vector<std::string> toks;
            std::string line;
            while (std::getline(in, line)) {
                const std::size_t first = line.find_first_not_of(" \t\r\n");
                if (first == std::string::npos || line[first] == '#') {
                    continue;
                }
                const std::size_t last = line.find_last_not_of(" \t\r\n");
                toks.push_back(line.substr(first, last - first + 1U));
            }
            for (std::size_t k = toks.size(); k > 0U; --k) {
                stack.push_back(WorkItem{std::move(toks[k - 1U]), item.depth + 1});
            }
        } else {
            out.push_back(std::move(item.arg));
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
    const std::string s(val);
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(v) || v <= 0.0F) {
        throw std::invalid_argument(std::string(flag) + " must be positive and finite");
    }
    return v;
}

bool parse_precision_fp8(std::string_view val) {
    if (val == "bf16") {
        return false;
    }
    if (val == "fp8") {
        return true;
    }
    throw std::invalid_argument("invalid --precision: must be bf16 or fp8");
}

std::filesystem::path generation_record_path(
    const std::filesystem::path& base,
    std::uint64_t generation,
    int total_generations
) {
    if (total_generations == 1) {
        return base;
    }
    const std::string stem = base.stem().string();
    const std::string ext = base.extension().string();
    return base.parent_path() / (stem + ".generation-" + std::to_string(generation) + ext);
}

mahcu::TableSet load_mahcu_tables(const std::string& tables_dir) {
    mahcu::TableSet set{};
    std::string err;
    if (!mahcu::load_tables(tables_dir, set, err)) {
        throw std::runtime_error("failed to load MahCu tables from " + tables_dir + ": " + err);
    }
    return set;
}

void print_usage() {
    std::print(
        stderr,
        "Usage: hydra3 <command> [options] [@profile.args]\n"
        "Commands:\n"
        "  init  <out.safetensors> [--scorer edit|plain] [--width 128] [--depth 4]\n"
        "        [--heads 4] [--ff 384] [--seed 1]\n"
        "  ppo   <init.safetensors> <out.safetensors> [--games 1024] [--generations 1]\n"
        "        [--epochs 1] [--minibatch 1024] [--lr 3e-4] [--precision bf16|fp8]\n"
        "        [--seed 1] [--tables mahcu/assets] [--record out.h3corp] [--telemetry] [-v]\n"
        "  bc    <source.h3corp|mjai_dir> <init.safetensors> <out.safetensors>\n"
        "        [--epochs 1] [--minibatch 1024] [--lr 3e-4] [--precision bf16|fp8]\n"
        "        [--seed 1] [--chunk-decisions 65536] [--workers 0] [--start-game 0]\n"
        "        [--start-decision 0] [--val-games 0] [--manifest path] [--telemetry] [-v]\n"
        "  eval  <cand.safetensors> <opp.safetensors> [--blocks 4] [--cohort 64]\n"
        "        [--seed 1] [--tables mahcu/assets]\n"
        "  bench [--games 1024] [--generations 2] [--epochs 1] [--minibatch 1024]\n"
        "        [--scorer edit|plain] [--precision bf16|fp8] [--seed 1] [--tables mahcu/assets]\n"
    );
}

RolloutArchiveBuffers::RolloutArchiveBuffers(
    int games,
    std::uint32_t cap_dec_in,
    std::uint32_t cap_act_in,
    bool pack_tokens
)
    : cap_dec(cap_dec_in), cap_act(cap_act_in) {
    const auto cap_dec_sz = static_cast<std::size_t>(cap_dec);
    const auto cap_act_sz = static_cast<std::size_t>(cap_act);
    const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
        static_cast<std::size_t>(hydra3::kTokenWidth);
    hydra3::ArenaPlanner p;
    const std::size_t o_tok = pack_tokens
        ? p.reserve<std::uint8_t>(cap_dec_sz * hydra3::kernels::kPackedTokenBytes)
        : p.reserve<std::uint16_t>(cap_dec_sz * tok_elems);
    const std::size_t o_desc =
        p.reserve<std::int8_t>(cap_act_sz * static_cast<std::size_t>(hydra3::kActionWidth));
    const std::size_t o_off = p.reserve<std::uint32_t>(cap_dec_sz);
    const std::size_t o_lc = p.reserve<std::uint8_t>(cap_dec_sz);
    const std::size_t o_slot = p.reserve<std::uint16_t>(cap_dec_sz);
    const std::size_t o_seat = p.reserve<std::uint8_t>(cap_dec_sz);
    const std::size_t o_rid = p.reserve<std::uint8_t>(cap_dec_sz);
    const std::size_t o_sf = p.reserve<std::uint8_t>(cap_dec_sz);
    const std::size_t o_mr = p.reserve<std::uint8_t>(cap_dec_sz);
    const std::size_t o_ch = p.reserve<std::uint8_t>(cap_dec_sz);
    const std::size_t o_olp = p.reserve<float>(cap_dec_sz);
    const std::size_t o_oval = p.reserve<float>(cap_dec_sz);
    const std::size_t o_tgt = p.reserve<float>(cap_dec_sz);
    const std::size_t o_sc = p.reserve<std::int32_t>(static_cast<std::size_t>(games) * 4U);
    const std::size_t o_rk = p.reserve<std::uint8_t>(static_cast<std::size_t>(games) * 4U);
    const std::size_t o_cur = p.reserve<std::uint32_t>(4U);

    arena.allocate(p.total_bytes(256U));
    arena.zero_async(nullptr);

    if (pack_tokens) {
        ep.tokens = nullptr;
        ep.tokens_packed = arena.at<std::uint8_t>(o_tok);
    } else {
        ep.tokens = arena.at<std::uint16_t>(o_tok);
        ep.tokens_packed = nullptr;
    }
    ep.desc_i8 = arena.at<std::int8_t>(o_desc);
    ep.offsets = arena.at<std::uint32_t>(o_off);
    ep.legal_count = arena.at<std::uint8_t>(o_lc);
    ep.slot = arena.at<std::uint16_t>(o_slot);
    ep.seat = arena.at<std::uint8_t>(o_seat);
    ep.round_id = arena.at<std::uint8_t>(o_rid);
    ep.step_flags = arena.at<std::uint8_t>(o_sf);
    ep.max_readout = arena.at<std::uint8_t>(o_mr);
    ep.chosen_idx = arena.at<std::uint8_t>(o_ch);
    ep.old_logp = arena.at<float>(o_olp);
    ep.old_value = arena.at<float>(o_oval);
    d_cursors = arena.at<std::uint32_t>(o_cur);
    ep.d_dec_cursor = d_cursors + 0;
    ep.d_act_cursor = d_cursors + 1;
    ep.d_scratch_bases = d_cursors + 2;
    ep.cap_dec = cap_dec;
    ep.cap_act = cap_act;

    d_target = arena.at<float>(o_tgt);
    d_scores4 = arena.at<std::int32_t>(o_sc);
    d_ranks4 = arena.at<std::uint8_t>(o_rk);

    gather.tokens = ep.tokens;
    gather.tokens_packed = ep.tokens_packed;
    gather.desc_i8 = ep.desc_i8;
    gather.offsets = ep.offsets;
    gather.legal_count = ep.legal_count;
    gather.chosen_idx = ep.chosen_idx;
    gather.target = d_target;
    gather.old_logp = ep.old_logp;
    gather.old_value = ep.old_value;

    corp.tokens = ep.tokens;
    corp.desc_i8 = ep.desc_i8;
    corp.offsets = ep.offsets;
    corp.legal_count = ep.legal_count;
    corp.chosen_idx = ep.chosen_idx;
    corp.seat = ep.seat;
    corp.slot = ep.slot;
    corp.target = d_target;
}

void RolloutArchiveBuffers::reset_cursors_async(cudaStream_t stream) const {
    hydra3::cuda_check(
        cudaMemsetAsync(d_cursors, 0, 4U * sizeof(std::uint32_t), stream),
        "reset archive cursors"
    );
}

int cmd_init(const std::vector<std::string>& args) {
    hydra3::ModelConfig cfg{};
    std::uint64_t seed = 1ULL;
    std::filesystem::path output;

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--scorer") {
            const auto sc = require_arg(args, i, "--scorer");
            if (sc == "edit") {
                cfg.scorer = hydra3::ScorerKind::Edit;
            } else if (sc == "plain") {
                cfg.scorer = hydra3::ScorerKind::Plain;
            } else {
                throw std::invalid_argument("invalid --scorer: must be edit or plain");
            }
        } else if (a == "--width") {
            cfg.width = parse_pos_int(require_arg(args, i, "--width"), "--width");
        } else if (a == "--depth") {
            cfg.depth = parse_pos_int(require_arg(args, i, "--depth"), "--depth");
        } else if (a == "--heads") {
            cfg.heads = parse_pos_int(require_arg(args, i, "--heads"), "--heads");
        } else if (a == "--ff") {
            cfg.ff = parse_pos_int(require_arg(args, i, "--ff"), "--ff");
        } else if (a == "--seed") {
            seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a.starts_with('-')) {
            throw std::invalid_argument("unknown init option: " + std::string(a));
        } else if (output.empty()) {
            output = a;
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    if (output.empty()) {
        throw std::invalid_argument("init requires <out.safetensors>");
    }

    cfg.validate();
    hydra3::PolicyParams params(cfg);
    hydra3::init_policy_seeded(params, seed);
    hydra3::CheckpointMeta meta{};
    meta.config = cfg;
    meta.updates = 0U;
    meta.has_rng = true;
    meta.rng_seed = seed;
    hydra3::save_checkpoint_v2(output, params, nullptr, meta);

    std::println(
        R"({{"checkpoint":{},"trainable_parameters":{},"trained":false}})",
        json_escape(output.string()),
        params.total_numel()
    );
    return 0;
}

int cmd_eval(const std::vector<std::string>& args) {
    std::filesystem::path cand_path;
    std::filesystem::path opp_path;
    std::string tables_dir = "mahcu/assets";
    int blocks = 4;
    int cohort = 64;
    std::uint64_t seed = 1ULL;

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--blocks") {
            blocks = parse_pos_int(require_arg(args, i, "--blocks"), "--blocks");
        } else if (a == "--cohort") {
            cohort = parse_pos_int(require_arg(args, i, "--cohort"), "--cohort");
        } else if (a == "--seed") {
            seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a == "--tables") {
            tables_dir = std::string(require_arg(args, i, "--tables"));
        } else if (a.starts_with('-')) {
            throw std::invalid_argument("unknown eval option: " + std::string(a));
        } else if (cand_path.empty()) {
            cand_path = a;
        } else if (opp_path.empty()) {
            opp_path = a;
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    if (cand_path.empty() || opp_path.empty()) {
        throw std::invalid_argument("eval requires <cand.safetensors> <opp.safetensors>");
    }

    const mahcu::TableSet tables = load_mahcu_tables(tables_dir);
    auto cand = hydra3::load_checkpoint_v2_new(cand_path);
    auto opp = hydra3::load_checkpoint_v2_new(opp_path);
    hydra3::PolicyRunner runner;
    const hydra3::EvalResult res =
        hydra3::evaluate_paired_gpu(tables.view, *cand, *opp, runner, blocks, seed, cohort);

    std::print(
        R"({{"wall_blocks":{},"completed_hanchan":{},"candidate_mean_rank":{:.6f},"rank_by_focal_seat":[{:.6f},{:.6f},{:.6f},{:.6f}],"placements_first_to_fourth":[{},{},{},{}],"rank_delta":{:.6f},"ci_95":)",
        res.wall_blocks,
        res.completed_hanchan,
        res.candidate_mean_rank,
        res.rank_by_focal_seat[0],
        res.rank_by_focal_seat[1],
        res.rank_by_focal_seat[2],
        res.rank_by_focal_seat[3],
        res.placements_first_to_fourth[0],
        res.placements_first_to_fourth[1],
        res.placements_first_to_fourth[2],
        res.placements_first_to_fourth[3],
        res.rank_delta
    );
    if (res.has_ci) {
        std::print("[{:.6f},{:.6f}]", res.ci_low, res.ci_high);
    } else {
        std::print("null");
    }
    std::println(R"(,"elapsed_ms":{:.2f}}})", res.elapsed_ms);
    return 0;
}

}  // namespace hydra3::cli
