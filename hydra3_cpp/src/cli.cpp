#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/io_corpus.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/trainer.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <print>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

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
        "        [--epochs 1] [--minibatch 1024] [--lr 3e-4] [--seed 1]\n"
        "        [--tables mahcu/assets] [--record out.h3corp] [--telemetry] [-v]\n"
        "  bc    <source.h3corp|mjai_dir> <init.safetensors> <out.safetensors>\n"
        "        [--epochs 1] [--minibatch 1024] [--lr 3e-4] [--seed 1]\n"
        "        [--chunk-decisions 65536] [--workers 0] [--start-game 0]\n"
        "        [--start-decision 0] [--val-games 0] [--manifest path] [--telemetry] [-v]\n"
        "  eval  <cand.safetensors> <opp.safetensors> [--blocks 4] [--cohort 64]\n"
        "        [--seed 1] [--tables mahcu/assets]\n"
        "  bench [--games 1024] [--generations 2] [--epochs 1] [--minibatch 1024]\n"
        "        [--scorer edit|plain] [--seed 1] [--tables mahcu/assets]\n"
    );
}

struct RolloutArchiveBuffers {
    hydra3::GpuArena arena;
    hydra3::kernels::EpisodeAppendViews ep{};
    hydra3::kernels::ArchiveGatherSrc gather{};
    hydra3::H3CorpGpuViews corp{};
    float* d_target = nullptr;
    std::int32_t* d_scores4 = nullptr;
    std::uint8_t* d_ranks4 = nullptr;
    std::uint32_t* d_cursors = nullptr;
    std::uint32_t cap_dec = 0U;
    std::uint32_t cap_act = 0U;

    RolloutArchiveBuffers(int games, std::uint32_t cap_dec_in, std::uint32_t cap_act_in)
        : cap_dec(cap_dec_in), cap_act(cap_act_in) {
        const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
            static_cast<std::size_t>(hydra3::kTokenWidth);
        hydra3::ArenaPlanner p;
        const std::size_t o_tok = p.reserve<std::uint16_t>(cap_dec * tok_elems);
        const std::size_t o_desc =
            p.reserve<std::int8_t>(cap_act * static_cast<std::size_t>(hydra3::kActionWidth));
        const std::size_t o_off = p.reserve<std::uint32_t>(cap_dec);
        const std::size_t o_lc = p.reserve<std::uint8_t>(cap_dec);
        const std::size_t o_slot = p.reserve<std::uint16_t>(cap_dec);
        const std::size_t o_seat = p.reserve<std::uint8_t>(cap_dec);
        const std::size_t o_rid = p.reserve<std::uint8_t>(cap_dec);
        const std::size_t o_sf = p.reserve<std::uint8_t>(cap_dec);
        const std::size_t o_mr = p.reserve<std::uint8_t>(cap_dec);
        const std::size_t o_ch = p.reserve<std::uint8_t>(cap_dec);
        const std::size_t o_olp = p.reserve<float>(cap_dec);
        const std::size_t o_oval = p.reserve<float>(cap_dec);
        const std::size_t o_tgt = p.reserve<float>(cap_dec);
        const std::size_t o_sc = p.reserve<std::int32_t>(static_cast<std::size_t>(games) * 4U);
        const std::size_t o_rk = p.reserve<std::uint8_t>(static_cast<std::size_t>(games) * 4U);
        const std::size_t o_cur = p.reserve<std::uint32_t>(4U);

        arena.allocate(p.total_bytes(256U));
        arena.zero_async(nullptr);

        ep.tokens = arena.at<std::uint16_t>(o_tok);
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

    void reset_cursors_async(cudaStream_t stream) const {
        hydra3::cuda_check(
            cudaMemsetAsync(d_cursors, 0, 4U * sizeof(std::uint32_t), stream),
            "reset archive cursors"
        );
    }
};

template <typename T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(std::size_t count) : count_(count) {
        if (count_ > 0U) {
            hydra3::cuda_check(
                cudaHostAlloc(
                    reinterpret_cast<void**>(&ptr_),
                    count_ * sizeof(T),
                    cudaHostAllocDefault
                ),
                "PinnedBuffer cudaHostAlloc"
            );
        }
    }

    ~PinnedBuffer() {
        if (ptr_ != nullptr) {
            (void)cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
    }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&&) = delete;
    PinnedBuffer& operator=(PinnedBuffer&&) = delete;

    [[nodiscard]] T* data() const noexcept {
        return ptr_;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return count_;
    }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0U;
};

int cmd_init(const std::vector<std::string>& args) {
    hydra3::ModelConfig cfg{};
    std::uint64_t seed = 1ULL;
    std::filesystem::path output;

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        auto need = [&](const char* flag) -> std::string_view {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument(std::string("missing value for ") + flag);
            }
            return args[++i];
        };
        if (a == "--scorer") {
            const auto sc = need("--scorer");
            if (sc == "edit") {
                cfg.scorer = hydra3::ScorerKind::Edit;
            } else if (sc == "plain") {
                cfg.scorer = hydra3::ScorerKind::Plain;
            } else {
                throw std::invalid_argument("invalid --scorer: must be edit or plain");
            }
        } else if (a == "--width") {
            cfg.width = parse_pos_int(need("--width"), "--width");
        } else if (a == "--depth") {
            cfg.depth = parse_pos_int(need("--depth"), "--depth");
        } else if (a == "--heads") {
            cfg.heads = parse_pos_int(need("--heads"), "--heads");
        } else if (a == "--ff") {
            cfg.ff = parse_pos_int(need("--ff"), "--ff");
        } else if (a == "--seed") {
            seed = parse_u64(need("--seed"), "--seed");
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
        auto need = [&](const char* flag) -> std::string_view {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument(std::string("missing value for ") + flag);
            }
            return args[++i];
        };
        if (a == "--blocks") {
            blocks = parse_pos_int(need("--blocks"), "--blocks");
        } else if (a == "--cohort") {
            cohort = parse_pos_int(need("--cohort"), "--cohort");
        } else if (a == "--seed") {
            seed = parse_u64(need("--seed"), "--seed");
        } else if (a == "--tables") {
            tables_dir = std::string(need("--tables"));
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

int cmd_ppo(const std::vector<std::string>& args) {
    std::filesystem::path init_path;
    std::filesystem::path out_path;
    std::filesystem::path record_path;
    std::string tables_dir = "mahcu/assets";
    int games = 1024;
    int generations = 1;
    int epochs = 1;
    int minibatch = 1024;
    float lr = 3e-4F;
    std::uint64_t seed = 1ULL;
    bool telemetry = false;
    bool verbose = false;

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        auto need = [&](const char* flag) -> std::string_view {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument(std::string("missing value for ") + flag);
            }
            return args[++i];
        };
        if (a == "--games") {
            games = parse_pos_int(need("--games"), "--games");
        } else if (a == "--generations") {
            generations = parse_pos_int(need("--generations"), "--generations");
        } else if (a == "--epochs") {
            epochs = parse_pos_int(need("--epochs"), "--epochs");
        } else if (a == "--minibatch") {
            minibatch = parse_pos_int(need("--minibatch"), "--minibatch");
        } else if (a == "--lr") {
            lr = parse_pos_float(need("--lr"), "--lr");
        } else if (a == "--seed") {
            seed = parse_u64(need("--seed"), "--seed");
        } else if (a == "--tables") {
            tables_dir = std::string(need("--tables"));
        } else if (a == "--record") {
            record_path = need("--record");
        } else if (a == "--telemetry") {
            telemetry = true;
        } else if (a == "-v" || a == "--verbose") {
            verbose = true;
            telemetry = true;
        } else if (a.starts_with('-')) {
            throw std::invalid_argument("unknown ppo option: " + std::string(a));
        } else if (init_path.empty()) {
            init_path = a;
        } else if (out_path.empty()) {
            out_path = a;
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    if (init_path.empty() || out_path.empty()) {
        throw std::invalid_argument("ppo requires <init.safetensors> <out.safetensors>");
    }

    const mahcu::TableSet tables = load_mahcu_tables(tables_dir);
    const hydra3::CheckpointMeta init_meta = hydra3::read_checkpoint_meta(init_path);
    hydra3::PolicyParams params(init_meta.config);
    hydra3::PolicyOptimState optim(params);
    hydra3::CheckpointMeta loaded_meta{};
    hydra3::load_checkpoint_v2(init_path, params, &optim, &loaded_meta);

    hydra3::OptimizerConfig opt_cfg =
        loaded_meta.has_optimizer ? loaded_meta.opt_cfg : hydra3::OptimizerConfig{};
    opt_cfg.lr = lr;
    hydra3::PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = false;

    const std::uint32_t cap_dec = static_cast<std::uint32_t>(std::max(games * 1450, 262144));
    const std::uint32_t cap_act = cap_dec * 10U;
    RolloutArchiveBuffers arch(games, cap_dec, cap_act);

    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(tables.view, ecfg, games, seed);
    hydra3::PolicyRunner runner(32U * 1024U * 1024U, /*allow_inplace_reduction=*/true);
    hydra3::GraphedRolloutCollector collector(init_meta.config, games, 16);
    hydra3::PolicyTrainer trainer;
    const int cand_cap = std::max(minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer mb_trainer(init_meta.config, minibatch, cand_cap);

    cudaStream_t train_stream = nullptr;
    hydra3::cuda_check(
        cudaStreamCreateWithFlags(&train_stream, cudaStreamNonBlocking),
        "ppo train stream"
    );
    auto stream_cleanup = [&] noexcept {
        if (train_stream != nullptr) {
            (void)cudaStreamDestroy(train_stream);
            train_stream = nullptr;
        }
    };

    try {
        PinnedBuffer<std::uint8_t> h_legal_count(cap_dec);
        PinnedBuffer<std::uint32_t> h_perm(cap_dec);
        std::vector<std::uint64_t> lane_seeds(static_cast<std::size_t>(games));

        const std::uint64_t start_gen = loaded_meta.updates;
        for (int gi = 0; gi < generations; ++gi) {
            const std::uint64_t generation = start_gen + static_cast<std::uint64_t>(gi);
            const std::uint64_t gen_seed = hydra3::derive_seed(seed, "ppo/generation", generation);

            hydra3::HardwareSampler hw_sampler(generation, verbose);
            const auto t_gen0 = Clock::now();

            for (int g = 0; g < games; ++g) {
                lane_seeds[static_cast<std::size_t>(g)] =
                    hydra3::derive_seed(gen_seed, "rollout/game", static_cast<std::uint64_t>(g));
            }
            arch.reset_cursors_async(static_cast<cudaStream_t>(batch.device_views().stream));
            batch.reset_with_host_seeds(lane_seeds.data());

            const std::uint64_t policy_seed = hydra3::derive_seed(gen_seed, "rollout/policy", 0ULL);
            const auto roll =
                collector.collect_cohort(batch, params, runner, policy_seed, false, &arch.ep);
            const int n_dec = static_cast<int>(roll.total_decisions);

            cudaStream_t bstream = static_cast<cudaStream_t>(batch.device_views().stream);
            batch.extract_outcomes_async(arch.d_scores4, arch.d_ranks4, bstream);
            hydra3::kernels::launch_fill_terminal_targets_f32(
                arch.ep.slot,
                arch.ep.seat,
                arch.d_ranks4,
                arch.d_target,
                n_dec,
                bstream
            );
            hydra3::cuda_check(
                cudaMemcpyAsync(
                    h_legal_count.data(),
                    arch.ep.legal_count,
                    static_cast<std::size_t>(n_dec),
                    cudaMemcpyDeviceToHost,
                    bstream
                ),
                "ppo D2H legal_count"
            );
            hydra3::cuda_check(cudaStreamSynchronize(bstream), "ppo post-rollout sync");
            const auto t_roll1 = Clock::now();

            if (!record_path.empty()) {
                std::vector<std::int32_t> h_sc(static_cast<std::size_t>(games) * 4U);
                std::vector<std::uint8_t> h_rk(static_cast<std::size_t>(games) * 4U);
                batch.download_outcomes(h_sc.data(), h_rk.data());
                std::vector<hydra3::H3CorpGameRecord> recs(static_cast<std::size_t>(games));
                for (int g = 0; g < games; ++g) {
                    const auto gu = static_cast<std::size_t>(g);
                    recs[gu].seed = lane_seeds[gu];
                    for (int s = 0; s < 4; ++s) {
                        recs[gu].scores[s] = h_sc[gu * 4U + static_cast<std::size_t>(s)];
                        recs[gu].ranks[s] = h_rk[gu * 4U + static_cast<std::size_t>(s)];
                    }
                }
                const auto rec_dst = generation_record_path(record_path, generation, generations);
                hydra3::write_h3corp_from_gpu(
                    rec_dst,
                    arch.corp,
                    roll.total_decisions,
                    roll.total_candidates,
                    recs,
                    train_stream
                );
            }

            const auto t_learn0 = Clock::now();
            std::iota(h_perm.data(), h_perm.data() + static_cast<std::size_t>(n_dec), 0U);

            double sum_pol = 0.0;
            double sum_ent = 0.0;
            double sum_kl = 0.0;
            double sum_clip = 0.0;
            double sum_val = 0.0;
            std::uint64_t total_actor_rows = 0U;
            std::uint64_t total_val_rows = 0U;
            int total_updates = 0;
            std::uint32_t total_skips = 0U;

            for (int ep = 0; ep < epochs; ++ep) {
                const std::uint64_t shuf_seed = hydra3::derive_seed(
                    gen_seed,
                    "train/minibatch",
                    static_cast<std::uint64_t>(ep)
                );
                fast_shuffle_u32(h_perm.data(), static_cast<std::size_t>(n_dec), shuf_seed);
                const auto st = mb_trainer.run_epoch_bf16(
                    params,
                    optim,
                    trainer,
                    arch.gather,
                    h_perm.data(),
                    n_dec,
                    ppo_cfg,
                    opt_cfg,
                    train_stream,
                    h_legal_count.data(),
                    /*include_tail=*/true
                );
                sum_pol += st.policy_loss * static_cast<double>(st.trainable_decisions);
                sum_ent += st.entropy * static_cast<double>(st.trainable_decisions);
                sum_kl += st.approx_kl * static_cast<double>(st.trainable_decisions);
                sum_clip += st.clip_fraction * static_cast<double>(st.trainable_decisions);
                sum_val += st.value_loss * static_cast<double>(st.decisions_processed);
                total_actor_rows += st.trainable_decisions;
                total_val_rows += st.decisions_processed;
                total_updates += st.minibatches;
                total_skips += st.nonfinite_skips;
            }
            const auto t_learn1 = Clock::now();

            const auto t_save0 = Clock::now();
            hydra3::CheckpointMeta save_meta{};
            save_meta.config = init_meta.config;
            save_meta.updates = generation + 1U;
            save_meta.has_optimizer = true;
            save_meta.opt_cfg = opt_cfg;
            save_meta.has_rng = true;
            save_meta.rng_seed = gen_seed;
            hydra3::save_checkpoint_v2(out_path, params, &optim, save_meta, train_stream);
            const auto t_save1 = Clock::now();
            hw_sampler.stop();

            const double pol_loss =
                (total_actor_rows > 0U) ? (sum_pol / static_cast<double>(total_actor_rows)) : 0.0;
            const double ent =
                (total_actor_rows > 0U) ? (sum_ent / static_cast<double>(total_actor_rows)) : 0.0;
            const double kl =
                (total_actor_rows > 0U) ? (sum_kl / static_cast<double>(total_actor_rows)) : 0.0;
            const double clip_frac =
                (total_actor_rows > 0U) ? (sum_clip / static_cast<double>(total_actor_rows)) : 0.0;
            const double val_loss =
                (total_val_rows > 0U) ? (sum_val / static_cast<double>(total_val_rows)) : 0.0;
            const std::uint64_t trainable_one_epoch =
                (epochs > 0) ? (total_actor_rows / static_cast<std::uint64_t>(epochs)) : 0U;

            std::print(
                R"({{"generation":{},"checkpoint":{},"games":{},"decisions":{},"trainable_decisions":{},"updates":{},"policy_loss":{:.6f},"value_loss":{:.6f},"entropy":{:.6f},"approx_kl":{:.6f},"clip_fraction":{:.6f},"nonfinite_skips":{})",
                generation,
                json_escape(out_path.string()),
                games,
                n_dec,
                trainable_one_epoch,
                total_updates,
                pol_loss,
                val_loss,
                ent,
                kl,
                clip_frac,
                total_skips
            );
            if (telemetry) {
                const double roll_ms = elapsed_ms(t_gen0, t_roll1);
                const double learn_ms = elapsed_ms(t_learn0, t_learn1);
                const double save_ms = elapsed_ms(t_save0, t_save1);
                const double total_ms = elapsed_ms(t_gen0, t_save1);
                const double roll_dps = static_cast<double>(n_dec) / (roll_ms * 1e-3);
                const double learn_dps = static_cast<double>(total_val_rows) / (learn_ms * 1e-3);
                const double e2e_dps = static_cast<double>(n_dec) / ((roll_ms + learn_ms) * 1e-3);
                std::print(
                    R"(,"telemetry":{{"rollout_ms":{:.2f},"learner_ms":{:.2f},"checkpoint_ms":{:.2f},"total_ms":{:.2f},"rollout_dec_per_s":{:.0f},"learner_dec_per_s":{:.0f},"e2e_dec_per_s":{:.0f}}})",
                    roll_ms,
                    learn_ms,
                    save_ms,
                    total_ms,
                    roll_dps,
                    learn_dps,
                    e2e_dps
                );
            }
            std::println("}}");
            (void)std::fflush(stdout);
        }
    } catch (...) {
        stream_cleanup();
        throw;
    }
    stream_cleanup();
    return 0;
}

int cmd_bc(const std::vector<std::string>& args) {
    std::filesystem::path source_path;
    std::filesystem::path init_path;
    std::filesystem::path out_path;
    std::filesystem::path manifest_path;
    int epochs = 1;
    int minibatch = 1024;
    float lr = 3e-4F;
    std::uint64_t seed = 1ULL;
    std::size_t chunk_decisions = 65536U;
    std::size_t num_workers = 0U;
    std::size_t start_game = 0U;
    std::size_t start_decision = 0U;
    std::size_t val_games = 0U;
    bool telemetry = false;
    bool verbose = false;

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        auto need = [&](const char* flag) -> std::string_view {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument(std::string("missing value for ") + flag);
            }
            return args[++i];
        };
        if (a == "--epochs") {
            epochs = parse_pos_int(need("--epochs"), "--epochs");
        } else if (a == "--minibatch") {
            minibatch = parse_pos_int(need("--minibatch"), "--minibatch");
        } else if (a == "--lr") {
            lr = parse_pos_float(need("--lr"), "--lr");
        } else if (a == "--seed") {
            seed = parse_u64(need("--seed"), "--seed");
        } else if (a == "--chunk-decisions") {
            chunk_decisions = static_cast<std::size_t>(
                parse_pos_int(need("--chunk-decisions"), "--chunk-decisions")
            );
        } else if (a == "--workers") {
            num_workers = static_cast<std::size_t>(parse_u64(need("--workers"), "--workers"));
        } else if (a == "--start-game") {
            start_game = static_cast<std::size_t>(parse_u64(need("--start-game"), "--start-game"));
        } else if (a == "--start-decision") {
            start_decision =
                static_cast<std::size_t>(parse_u64(need("--start-decision"), "--start-decision"));
        } else if (a == "--val-games") {
            val_games = static_cast<std::size_t>(parse_u64(need("--val-games"), "--val-games"));
        } else if (a == "--manifest") {
            manifest_path = need("--manifest");
        } else if (a == "--telemetry") {
            telemetry = true;
        } else if (a == "-v" || a == "--verbose") {
            verbose = true;
            telemetry = true;
        } else if (a.starts_with('-')) {
            throw std::invalid_argument("unknown bc option: " + std::string(a));
        } else if (source_path.empty()) {
            source_path = a;
        } else if (init_path.empty()) {
            init_path = a;
        } else if (out_path.empty()) {
            out_path = a;
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    if (source_path.empty() || init_path.empty() || out_path.empty()) {
        throw std::invalid_argument("bc requires <source> <init.safetensors> <out.safetensors>");
    }

    const hydra3::CheckpointMeta init_meta = hydra3::read_checkpoint_meta(init_path);
    hydra3::PolicyParams params(init_meta.config);
    hydra3::PolicyOptimState optim(params);
    hydra3::CheckpointMeta loaded_meta{};
    hydra3::load_checkpoint_v2(init_path, params, &optim, &loaded_meta);

    hydra3::OptimizerConfig opt_cfg =
        loaded_meta.has_optimizer ? loaded_meta.opt_cfg : hydra3::OptimizerConfig{};
    opt_cfg.lr = lr;
    hydra3::PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = true;

    hydra3::PolicyTrainer trainer;
    const int cand_cap = std::max(minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer mb_trainer(init_meta.config, minibatch, cand_cap);

    cudaStream_t stream = nullptr;
    hydra3::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "bc stream");
    auto cleanup_stream = [&] noexcept {
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    };

    try {
        hydra3::HardwareSampler hw_sampler(loaded_meta.updates, verbose);
        const auto t0 = Clock::now();
        double sum_ce = 0.0;
        double sum_ent = 0.0;
        std::uint64_t total_decisions = 0U;
        std::uint64_t total_trainable = 0U;
        int total_updates = 0;
        std::uint32_t total_skips = 0U;
        std::string bc_state_json;

        if (std::filesystem::is_regular_file(source_path)) {
            hydra3::GpuArena corp_arena;
            hydra3::H3CorpGpuViews corp_views{};
            std::vector<std::uint8_t> h_lc;
            hydra3::H3CorpHeader hdr{};
            hydra3::read_h3corp_to_gpu(
                source_path,
                corp_arena,
                corp_views,
                &h_lc,
                nullptr,
                &hdr,
                stream,
                true
            );
            const int n_dec = static_cast<int>(hdr.num_decisions);
            hydra3::kernels::ArchiveGatherSrc gather{};
            gather.tokens = corp_views.tokens;
            gather.desc_i8 = corp_views.desc_i8;
            gather.offsets = corp_views.offsets;
            gather.legal_count = corp_views.legal_count;
            gather.chosen_idx = corp_views.chosen_idx;
            gather.target = corp_views.target;
            gather.old_logp = nullptr;
            gather.old_value = nullptr;

            std::vector<std::uint32_t> h_perm(static_cast<std::size_t>(n_dec));
            std::ranges::iota(h_perm, 0U);
            for (int ep = 0; ep < epochs; ++ep) {
                const std::uint64_t shuf_seed =
                    hydra3::derive_seed(seed, "bc/minibatch", static_cast<std::uint64_t>(ep));
                fast_shuffle_u32(h_perm.data(), h_perm.size(), shuf_seed);
                const auto st = mb_trainer.run_epoch_bf16(
                    params,
                    optim,
                    trainer,
                    gather,
                    h_perm.data(),
                    n_dec,
                    ppo_cfg,
                    opt_cfg,
                    stream,
                    h_lc.data(),
                    /*include_tail=*/true
                );
                sum_ce += st.policy_loss * static_cast<double>(st.trainable_decisions);
                sum_ent += st.entropy * static_cast<double>(st.trainable_decisions);
                total_decisions += st.decisions_processed;
                total_trainable += st.trainable_decisions;
                total_updates += st.minibatches;
                total_skips += st.nonfinite_skips;
            }
        } else if (std::filesystem::is_directory(source_path)) {
#ifdef HYDRA3_HAS_BC_RUST
            const std::size_t max_act_rows = chunk_decisions * 12U;
            const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
                static_cast<std::size_t>(hydra3::kTokenWidth);
            H3BcManifestSummary msum{};
            const std::string root_str = source_path.string();
            const std::string man_str = manifest_path.string();
            H3BcManifest* manifest = h3_bc_index_corpus(
                root_str.c_str(),
                seed,
                val_games,
                manifest_path.empty() ? nullptr : man_str.c_str(),
                &msum
            );
            if (manifest == nullptr) {
                throw std::runtime_error(
                    std::string("h3_bc_index_corpus failed: ") + h3_bc_last_error()
                );
            }

            struct ManifestGuard {
                H3BcManifest* m = nullptr;

                explicit ManifestGuard(H3BcManifest* ptr) noexcept : m(ptr) {}

                ~ManifestGuard() {
                    h3_bc_manifest_free(m);
                }

                ManifestGuard(const ManifestGuard&) = delete;
                ManifestGuard& operator=(const ManifestGuard&) = delete;
                ManifestGuard(ManifestGuard&&) = delete;
                ManifestGuard& operator=(ManifestGuard&&) = delete;
            } mguard{manifest};

            // Double-buffered pinned host staging slots filled by background prefetch thread.
            struct PinnedChunkSlot {
                PinnedBuffer<std::uint16_t> tokens;
                PinnedBuffer<std::int8_t> actions;
                PinnedBuffer<std::uint32_t> offsets;
                PinnedBuffer<std::uint8_t> legal;
                PinnedBuffer<std::uint8_t> chosen;
                PinnedBuffer<float> targets;
                PinnedBuffer<std::uint8_t> forced;
                H3BcChunkMeta meta{};
                bool ready = false;
                bool eof = false;
                std::string error;

                PinnedChunkSlot(std::size_t decs, std::size_t acts, std::size_t tok_e)
                    : tokens(decs * tok_e),
                      actions(acts * hydra3::kActionWidth),
                      offsets(decs),
                      legal(decs),
                      chosen(decs),
                      targets(decs),
                      forced(decs) {}

                [[nodiscard]] H3BcChunkDst dst() const noexcept {
                    return H3BcChunkDst{
                        tokens.data(),
                        tokens.size(),
                        actions.data(),
                        actions.size(),
                        offsets.data(),
                        offsets.size(),
                        legal.data(),
                        legal.size(),
                        chosen.data(),
                        chosen.size(),
                        targets.data(),
                        targets.size(),
                        forced.data(),
                        forced.size(),
                    };
                }
            };

            std::array<std::unique_ptr<PinnedChunkSlot>, 2> slots{
                std::make_unique<PinnedChunkSlot>(chunk_decisions, max_act_rows, tok_elems),
                std::make_unique<PinnedChunkSlot>(chunk_decisions, max_act_rows, tok_elems),
            };

            // Single GPU staging arena for one streamed chunk.
            hydra3::GpuArena chunk_gpu;
            hydra3::ArenaPlanner p;
            const std::size_t o_tok = p.reserve<std::uint16_t>(chunk_decisions * tok_elems);
            const std::size_t o_desc = p.reserve<std::int8_t>(max_act_rows * hydra3::kActionWidth);
            const std::size_t o_off = p.reserve<std::uint32_t>(chunk_decisions);
            const std::size_t o_lc = p.reserve<std::uint8_t>(chunk_decisions);
            const std::size_t o_ch = p.reserve<std::uint8_t>(chunk_decisions);
            const std::size_t o_tgt = p.reserve<float>(chunk_decisions);
            chunk_gpu.allocate(p.total_bytes(256U));

            hydra3::kernels::ArchiveGatherSrc gather{};
            gather.tokens = chunk_gpu.at<std::uint16_t>(o_tok);
            gather.desc_i8 = chunk_gpu.at<std::int8_t>(o_desc);
            gather.offsets = chunk_gpu.at<std::uint32_t>(o_off);
            gather.legal_count = chunk_gpu.at<std::uint8_t>(o_lc);
            gather.chosen_idx = chunk_gpu.at<std::uint8_t>(o_ch);
            gather.target = chunk_gpu.at<float>(o_tgt);

            std::vector<std::uint32_t> h_perm;
            std::size_t last_next_game = start_game;
            std::size_t last_next_dec = start_decision;

            for (int ep = 0; ep < epochs; ++ep) {
                const std::size_t ep_start_game = (ep == 0) ? start_game : 0U;
                const std::size_t ep_start_dec = (ep == 0) ? start_decision : 0U;
                const std::uint64_t shuf_seed =
                    hydra3::derive_seed(seed, "bc/epoch_order", static_cast<std::uint64_t>(ep));
                H3BcStream* bc_stream = h3_bc_stream_open(
                    manifest,
                    0,
                    chunk_decisions,
                    max_act_rows,
                    num_workers,
                    ep_start_game,
                    ep_start_dec,
                    1,
                    shuf_seed
                );
                if (bc_stream == nullptr) {
                    throw std::runtime_error(
                        std::string("h3_bc_stream_open failed: ") + h3_bc_last_error()
                    );
                }

                std::mutex mu;
                std::condition_variable cv;
                bool abort_prefetch = false;
                for (auto& sl : slots) {
                    sl->ready = false;
                    sl->eof = false;
                    sl->error.clear();
                }

                std::thread prefetch([&] {
                    std::size_t sidx = 0U;
                    for (;;) {
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [&] {
                                return abort_prefetch || !slots[sidx]->ready;
                            });
                            if (abort_prefetch) {
                                return;
                            }
                        }
                        const H3BcChunkDst d = slots[sidx]->dst();
                        H3BcChunkMeta cm{};
                        const int rc = h3_bc_stream_next(bc_stream, &d, &cm);
                        {
                            std::scoped_lock lk(mu);
                            slots[sidx]->meta = cm;
                            if (rc < 0) {
                                slots[sidx]->error = h3_bc_last_error();
                                slots[sidx]->ready = true;
                                cv.notify_all();
                                return;
                            }
                            if (rc == 0) {
                                slots[sidx]->eof = true;
                                slots[sidx]->ready = true;
                                cv.notify_all();
                                return;
                            }
                            slots[sidx]->ready = true;
                        }
                        cv.notify_all();
                        sidx ^= 1U;
                    }
                });

                try {
                    std::size_t sidx = 0U;
                    std::uint64_t chunk_idx = 0U;
                    for (;;) {
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [&] {
                                return slots[sidx]->ready;
                            });
                        }
                        if (!slots[sidx]->error.empty()) {
                            throw std::runtime_error(
                                "h3_bc_stream_next failed: " + slots[sidx]->error
                            );
                        }
                        if (slots[sidx]->eof) {
                            break;
                        }
                        const H3BcChunkMeta cm = slots[sidx]->meta;
                        const int n_dec = static_cast<int>(cm.decisions);
                        const std::size_t n_act = cm.action_rows;

                        hydra3::cuda_check(
                            cudaMemcpyAsync(
                                chunk_gpu.at<std::uint16_t>(o_tok),
                                slots[sidx]->tokens.data(),
                                cm.decisions * tok_elems * sizeof(std::uint16_t),
                                cudaMemcpyHostToDevice,
                                stream
                            ),
                            "bc tokens H2D"
                        );
                        hydra3::cuda_check(
                            cudaMemcpyAsync(
                                chunk_gpu.at<std::int8_t>(o_desc),
                                slots[sidx]->actions.data(),
                                n_act * hydra3::kActionWidth,
                                cudaMemcpyHostToDevice,
                                stream
                            ),
                            "bc actions H2D"
                        );
                        hydra3::cuda_check(
                            cudaMemcpyAsync(
                                chunk_gpu.at<std::uint32_t>(o_off),
                                slots[sidx]->offsets.data(),
                                cm.decisions * sizeof(std::uint32_t),
                                cudaMemcpyHostToDevice,
                                stream
                            ),
                            "bc offsets H2D"
                        );
                        hydra3::cuda_check(
                            cudaMemcpyAsync(
                                chunk_gpu.at<std::uint8_t>(o_lc),
                                slots[sidx]->legal.data(),
                                cm.decisions,
                                cudaMemcpyHostToDevice,
                                stream
                            ),
                            "bc legal H2D"
                        );
                        hydra3::cuda_check(
                            cudaMemcpyAsync(
                                chunk_gpu.at<std::uint8_t>(o_ch),
                                slots[sidx]->chosen.data(),
                                cm.decisions,
                                cudaMemcpyHostToDevice,
                                stream
                            ),
                            "bc chosen H2D"
                        );
                        hydra3::cuda_check(
                            cudaMemcpyAsync(
                                chunk_gpu.at<float>(o_tgt),
                                slots[sidx]->targets.data(),
                                cm.decisions * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream
                            ),
                            "bc targets H2D"
                        );

                        h_perm.resize(cm.decisions);
                        std::ranges::iota(h_perm, 0U);
                        const std::uint64_t mb_seed =
                            hydra3::derive_seed(shuf_seed, "bc/chunk_shuffle", chunk_idx++);
                        fast_shuffle_u32(h_perm.data(), h_perm.size(), mb_seed);

                        const auto st = mb_trainer.run_epoch_bf16(
                            params,
                            optim,
                            trainer,
                            gather,
                            h_perm.data(),
                            n_dec,
                            ppo_cfg,
                            opt_cfg,
                            stream,
                            slots[sidx]->legal.data(),
                            /*include_tail=*/true
                        );

                        sum_ce += st.policy_loss * static_cast<double>(st.trainable_decisions);
                        sum_ent += st.entropy * static_cast<double>(st.trainable_decisions);
                        total_decisions += st.decisions_processed;
                        total_trainable += st.trainable_decisions;
                        total_updates += st.minibatches;
                        total_skips += st.nonfinite_skips;
                        last_next_game = cm.next_game_cursor;
                        last_next_dec = cm.next_decision_offset;

                        {
                            std::scoped_lock lk(mu);
                            slots[sidx]->ready = false;
                        }
                        cv.notify_all();
                        sidx ^= 1U;
                    }
                    {
                        std::scoped_lock lk(mu);
                        abort_prefetch = true;
                    }
                    cv.notify_all();
                    h3_bc_stream_cancel(bc_stream);
                    prefetch.join();
                    h3_bc_stream_close(bc_stream);
                } catch (...) {
                    {
                        std::scoped_lock lk(mu);
                        abort_prefetch = true;
                    }
                    cv.notify_all();
                    h3_bc_stream_cancel(bc_stream);
                    if (prefetch.joinable()) {
                        prefetch.join();
                    }
                    h3_bc_stream_close(bc_stream);
                    throw;
                }
            }
            bc_state_json = std::format(
                R"({{"next_game_cursor":{},"next_decision_offset":{}}})",
                last_next_game,
                last_next_dec
            );
#else
            throw std::runtime_error(
                "Directory MJAI BC requires HYDRA3_ENABLE_BC_RUST=ON (libhydra3_bc.a)"
            );
#endif
        } else {
            throw std::runtime_error("BC source not found: " + source_path.string());
        }

        const auto t1 = Clock::now();
        hydra3::CheckpointMeta save_meta{};
        save_meta.config = init_meta.config;
        save_meta.updates = loaded_meta.updates + 1U;
        save_meta.has_optimizer = true;
        save_meta.opt_cfg = opt_cfg;
        save_meta.has_rng = true;
        save_meta.rng_seed = seed;
        save_meta.bc_state_json = bc_state_json;
        hydra3::save_checkpoint_v2(out_path, params, &optim, save_meta, stream);
        hw_sampler.stop();

        const double ce =
            (total_trainable > 0U) ? (sum_ce / static_cast<double>(total_trainable)) : 0.0;
        const double ent =
            (total_trainable > 0U) ? (sum_ent / static_cast<double>(total_trainable)) : 0.0;
        const double ms = elapsed_ms(t0, t1);
        std::print(
            R"({{"checkpoint":{},"decisions":{},"trainable_decisions":{},"updates":{},"ce_loss":{:.6f},"entropy":{:.6f},"nonfinite_skips":{})",
            json_escape(out_path.string()),
            total_decisions,
            total_trainable,
            total_updates,
            ce,
            ent,
            total_skips
        );
        if (telemetry) {
            std::print(
                R"(,"telemetry":{{"elapsed_ms":{:.2f},"dec_per_s":{:.0f}}})",
                ms,
                static_cast<double>(total_decisions) / (ms * 1e-3)
            );
        }
        std::println("}}");
    } catch (...) {
        cleanup_stream();
        throw;
    }
    cleanup_stream();
    return 0;
}

int cmd_bench(const std::vector<std::string>& args) {
    hydra3::ModelConfig cfg{};
    std::string tables_dir = "mahcu/assets";
    int games = 1024;
    int generations = 2;
    int epochs = 1;
    int minibatch = 1024;
    std::uint64_t seed = 1ULL;

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        auto need = [&](const char* flag) -> std::string_view {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument(std::string("missing value for ") + flag);
            }
            return args[++i];
        };
        if (a == "--games") {
            games = parse_pos_int(need("--games"), "--games");
        } else if (a == "--generations") {
            generations = parse_pos_int(need("--generations"), "--generations");
        } else if (a == "--epochs") {
            epochs = parse_pos_int(need("--epochs"), "--epochs");
        } else if (a == "--minibatch") {
            minibatch = parse_pos_int(need("--minibatch"), "--minibatch");
        } else if (a == "--seed") {
            seed = parse_u64(need("--seed"), "--seed");
        } else if (a == "--tables") {
            tables_dir = std::string(need("--tables"));
        } else if (a == "--scorer") {
            const auto sc = need("--scorer");
            cfg.scorer = (sc == "plain") ? hydra3::ScorerKind::Plain : hydra3::ScorerKind::Edit;
        } else {
            throw std::invalid_argument("unknown bench option: " + std::string(a));
        }
    }

    const mahcu::TableSet tables = load_mahcu_tables(tables_dir);
    hydra3::PolicyParams params(cfg);
    hydra3::init_policy_seeded(params, seed);
    hydra3::PolicyOptimState optim(params);
    hydra3::OptimizerConfig opt_cfg{};
    hydra3::PpoConfig ppo_cfg{};

    const std::uint32_t cap_dec = static_cast<std::uint32_t>(std::max(games * 1450, 262144));
    const std::uint32_t cap_act = cap_dec * 10U;
    RolloutArchiveBuffers arch(games, cap_dec, cap_act);

    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(tables.view, ecfg, games, seed);
    hydra3::PolicyRunner runner(32U * 1024U * 1024U, /*allow_inplace_reduction=*/true);
    hydra3::GraphedRolloutCollector collector(cfg, games, 16);
    hydra3::PolicyTrainer trainer;
    const int cand_cap = std::max(minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer mb_trainer(cfg, minibatch, cand_cap);

    cudaStream_t train_stream = nullptr;
    hydra3::cuda_check(
        cudaStreamCreateWithFlags(&train_stream, cudaStreamNonBlocking),
        "bench stream"
    );

    PinnedBuffer<std::uint8_t> h_legal_count(cap_dec);
    PinnedBuffer<std::uint32_t> h_perm(cap_dec);
    std::vector<std::uint64_t> lane_seeds(static_cast<std::size_t>(games));

    auto run_one = [&](std::uint64_t gen_idx,
                       double& roll_ms_out,
                       double& learn_ms_out,
                       std::uint64_t& dec_out,
                       std::uint32_t& skips_out) {
        const std::uint64_t gen_seed = hydra3::derive_seed(seed, "bench/generation", gen_idx);
        const auto t0 = Clock::now();
        for (int g = 0; g < games; ++g) {
            lane_seeds[static_cast<std::size_t>(g)] =
                hydra3::derive_seed(gen_seed, "rollout/game", static_cast<std::uint64_t>(g));
        }
        cudaStream_t bstream = static_cast<cudaStream_t>(batch.device_views().stream);
        arch.reset_cursors_async(bstream);
        batch.reset_with_host_seeds(lane_seeds.data());
        const auto roll = collector.collect_cohort(
            batch,
            params,
            runner,
            hydra3::derive_seed(gen_seed, "rollout/policy", 0ULL),
            false,
            &arch.ep
        );
        const int n_dec = static_cast<int>(roll.total_decisions);
        batch.extract_outcomes_async(arch.d_scores4, arch.d_ranks4, bstream);
        hydra3::kernels::launch_fill_terminal_targets_f32(
            arch.ep.slot,
            arch.ep.seat,
            arch.d_ranks4,
            arch.d_target,
            n_dec,
            bstream
        );
        hydra3::cuda_check(
            cudaMemcpyAsync(
                h_legal_count.data(),
                arch.ep.legal_count,
                static_cast<std::size_t>(n_dec),
                cudaMemcpyDeviceToHost,
                bstream
            ),
            "bench D2H legal"
        );
        hydra3::cuda_check(cudaStreamSynchronize(bstream), "bench rollout sync");
        const auto t1 = Clock::now();

        std::iota(h_perm.data(), h_perm.data() + static_cast<std::size_t>(n_dec), 0U);
        std::uint32_t skips = 0U;
        for (int ep = 0; ep < epochs; ++ep) {
            fast_shuffle_u32(
                h_perm.data(),
                static_cast<std::size_t>(n_dec),
                hydra3::derive_seed(gen_seed, "train/minibatch", static_cast<std::uint64_t>(ep))
            );
            const auto st = mb_trainer.run_epoch_bf16(
                params,
                optim,
                trainer,
                arch.gather,
                h_perm.data(),
                n_dec,
                ppo_cfg,
                opt_cfg,
                train_stream,
                h_legal_count.data(),
                /*include_tail=*/true
            );
            skips += st.nonfinite_skips;
        }
        const auto t2 = Clock::now();
        roll_ms_out = elapsed_ms(t0, t1);
        learn_ms_out = elapsed_ms(t1, t2);
        dec_out = roll.total_decisions;
        skips_out = skips;
    };

    // Warmup generation, which captures the rollout and three-tier training graphs
    // and probes the cuBLASLt plans.
    double w_rm = 0.0;
    double w_lm = 0.0;
    std::uint64_t w_dec = 0U;
    std::uint32_t w_sk = 0U;
    run_one(0ULL, w_rm, w_lm, w_dec, w_sk);

    double total_roll_ms = 0.0;
    double total_learn_ms = 0.0;
    std::uint64_t total_dec = 0U;
    std::uint32_t total_skips = 0U;
    for (int g = 0; g < generations; ++g) {
        double rm = 0.0;
        double lm = 0.0;
        std::uint64_t dec = 0U;
        std::uint32_t sk = 0U;
        run_one(static_cast<std::uint64_t>(g) + 1ULL, rm, lm, dec, sk);
        total_roll_ms += rm;
        total_learn_ms += lm;
        total_dec += dec;
        total_skips += sk;
    }
    (void)cudaStreamDestroy(train_stream);

    const double roll_dps = static_cast<double>(total_dec) / (total_roll_ms * 1e-3);
    const double learn_dps = static_cast<double>(total_dec * static_cast<std::uint64_t>(epochs)) /
        (total_learn_ms * 1e-3);
    const double e2e_dps =
        static_cast<double>(total_dec) / ((total_roll_ms + total_learn_ms) * 1e-3);
    const double ws_mib = static_cast<double>(mb_trainer.workspace_bytes()) / (1024.0 * 1024.0);

    std::println(
        R"({{"games":{},"generations":{},"epochs":{},"minibatch":{},"decisions":{},"nonfinite_skips":{},"rollout_ms":{:.2f},"learner_ms":{:.2f},"total_ms":{:.2f},"rollout_dec_per_s":{:.0f},"learner_dec_per_s":{:.0f},"e2e_dec_per_s":{:.0f},"train_ws_mib":{:.2f}}})",
        games,
        generations,
        epochs,
        minibatch,
        total_dec,
        total_skips,
        total_roll_ms,
        total_learn_ms,
        total_roll_ms + total_learn_ms,
        roll_dps,
        learn_dps,
        e2e_dps,
        ws_mib
    );
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::size_t n_args = (argc > 0) ? static_cast<std::size_t>(argc) : 0U;
        const auto args = expand_args(std::span<char*>(argv, n_args));
        if (args.empty() || args[0] == "-h" || args[0] == "--help") {
            print_usage();
            return args.empty() ? 2 : 0;
        }
        const std::string_view cmd = args[0];
        if (cmd == "init") {
            return cmd_init(args);
        }
        if (cmd == "eval") {
            return cmd_eval(args);
        }
        if (cmd == "ppo") {
            return cmd_ppo(args);
        }
        if (cmd == "bc") {
            return cmd_bc(args);
        }
        if (cmd == "bench") {
            return cmd_bench(args);
        }
        std::println(stderr, "Unknown command: {}", args[0]);
        print_usage();
        return 2;
    } catch (const std::exception& ex) {
        (void)std::fputs("error: ", stderr);
        (void)std::fputs(ex.what(), stderr);
        (void)std::fputc('\n', stderr);
        return 1;
    } catch (...) {
        (void)std::fputs("error: unknown exception\n", stderr);
        return 1;
    }
}
