#include "cli_common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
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
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"
#include "mahcu/cuda_batch.hpp"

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

std::int64_t unix_epoch_seconds() noexcept {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch()
    )
        .count();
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

float parse_nonneg_float(std::string_view val, const char* flag) {
    const std::string s(val);
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(v) || v < 0.0F) {
        throw std::invalid_argument(std::string(flag) + " must be non-negative and finite");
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

hydra3::AnchorKlMode parse_kl_loss_mode(std::string_view val) {
    if (val == "reverse") {
        return hydra3::AnchorKlMode::Reverse;
    }
    if (val == "forward") {
        return hydra3::AnchorKlMode::Forward;
    }
    if (val == "symmetric") {
        return hydra3::AnchorKlMode::Symmetric;
    }
    throw std::invalid_argument("invalid --kl-loss-mode: must be reverse, forward, or symmetric");
}

const char* anchor_kl_mode_name(hydra3::AnchorKlMode mode) noexcept {
    if (mode == hydra3::AnchorKlMode::Forward) {
        return "forward";
    }
    if (mode == hydra3::AnchorKlMode::Symmetric) {
        return "symmetric";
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
        "        [--heads 4] [--ff 384] [--critic-classes 1|4] [--gated-attn] [--attn-res]\n"
        "        [--v7] [--seed 1]\n"
        "  ppo   <init.safetensors> <out.safetensors> [--games 1024] [--generations 1]\n"
        "        [--epochs 1] [--minibatch 1024] [--grad-accum 1] [--lr 3e-4] [--min-lr 0]\n"
        "        [--warmup-steps 0] [--total-steps 0] [--beta2 0.999] [--weight-decay 1e-2]\n"
        "        [--enc-lr-scale 1.0] [--anchor-wd 0] [--critic-detach-enc]\n"
        "        [--max-grad-norm 1.0] [--ppo-clip 0.2] [--value-coef 0.5] [--entropy-coef 0.01]\n"
        "        [--lambda 12.0] [--crn-group 1|4] [--gae-lambda 1.0] [--gamma 1.0]\n"
        "        [--adv-norm] [--easyppo-norm] [--actor-keep-frac 1.0]\n"
        "        [--critic-warmup-gens 0] [--critic-warmup-lr 0] [--anchor-ckpt p]\n"
        "        [--kl-coef 0] [--kl-min-coef 0] [--kl-loss-coef 0] [--kl-loss-min-coef 0]\n"
        "        [--kl-loss-mode reverse|forward|symmetric]\n"
        "        [--league-dir d] [--league-frac 0] [--league-anchor-prob 0.30]\n"
        "        [--snapshot-every 0] [--league-rotate-every 1] [--opp-greedy] [--league-opp-fp8]\n"
        "        [--dinkelbach-adaptive] [--lambda-min 9] [--lambda-max 14] [--lambda-ema 0.1]\n"
        "        [--chord-bc-dir d] [--chord-manifest path] [--chord-dirs csv]\n"
        "        [--chord-tenhou-00a9-only] [--chord-workers 4] [--chord-coef 0]\n"
        "        [--chord-min-coef 0] [--chord-value-coef 0.5] [--chord-decisions 8192]\n"
        "        [--chord-no-parabolic]\n"
        "        [--save-every 1] [--reset-opt] [--best-out p] [--eval-every 0] [--eval-blocks "
        "64]\n"
        "        [--eval-cohort 64] [--eval-at-start] [--val-bc-dir d]\n"
        "        [--val-bc-manifest path] [--val-bc-dirs csv] [--val-bc-tenhou-00a9-only]\n"
        "        [--val-bc-every 0] [--val-bc-decisions 65536] [--val-bc-workers 8]\n"
        "        [--precision bf16|fp8] [--seed 1] [--tables mahcu/assets]\n"
        "        [--record out.h3corp] [--telemetry] [-v]\n"
        "  bc    <source.h3corp|mjai_dir> <init.safetensors> <out.safetensors>\n"
        "        [--epochs 1] [--minibatch 1024] [--grad-accum 1] [--lr 3e-4] [--min-lr 0]\n"
        "        [--warmup-steps 0] [--total-steps 0] [--precision bf16|fp8] [--seed 1]\n"
        "        [--chunk-decisions 65536] [--workers 0] [--start-game 0] [--start-decision 0]\n"
        "        [--resume] [--reset-best] [--eval-at-start] [--val-games 0]\n"
        "        [--val-decisions 0] [--eval-every-chunks 0] [--save-every-chunks 0]\n"
        "        [--snapshot-dir d] [--snapshot-every-chunks 0] [--max-chunks 0] [--best-out p]\n"
        "        [--manifest path] [--dirs csv] [--val-dirs csv] [--tenhou-00a9-only]\n"
        "        [--value-coef 0.5] [--telemetry] [-v]\n"
        "  eval  <cand.safetensors> <opp.safetensors> [--blocks 4] [--cohort 64]\n"
        "        [--seed 1] [--tables mahcu/assets]\n"
        "  bench [--games 1024] [--generations 2] [--epochs 1] [--minibatch 1024]\n"
        "        [--scorer edit|plain] [--width 128] [--depth 4] [--heads 4] [--ff 384]\n"
        "        [--critic-classes 1|4] [--gated-attn] [--attn-res] [--v7]\n"
        "        [--precision bf16|fp8] [--seed 1] [--tables mahcu/assets]\n"
    );
}

RolloutArchiveBuffers::RolloutArchiveBuffers(
    int games,
    std::uint32_t cap_dec_in,
    std::uint32_t cap_act_in,
    bool pack_tokens
)
    : cap_dec(cap_dec_in), cap_act(cap_act_in), num_games(games) {
    const auto cap_dec_sz = static_cast<std::size_t>(cap_dec);
    const auto cap_act_sz = static_cast<std::size_t>(cap_act);
    const auto games_4_sz = static_cast<std::size_t>(games) * 4U;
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
    const std::size_t o_sc = p.reserve<std::int32_t>(games_4_sz);
    const std::size_t o_rk = p.reserve<std::uint8_t>(games_4_sz);
    const std::size_t o_cur = p.reserve<std::uint32_t>(4U);
    const std::size_t o_prev = p.reserve<std::int32_t>(cap_dec_sz);
    const std::size_t o_thead = p.reserve<std::int32_t>(games_4_sz);
    const std::size_t o_adv = p.reserve<float>(cap_dec_sz);
    const std::size_t o_aw = p.reserve<float>(cap_dec_sz);
    const std::size_t o_cw = p.reserve<float>(cap_dec_sz);
    const std::size_t o_anc = p.reserve<float>(cap_dec_sz);
    const std::size_t o_ancc = p.reserve<__half>(cap_act_sz);
    const std::size_t o_tcw = p.reserve<float>(games_4_sz);
    const std::size_t o_ast = p.reserve<double>(hydra3::kernels::kAdvScratchDoubles);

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
    d_prev_dec = arena.at<std::int32_t>(o_prev);
    d_traj_head = arena.at<std::int32_t>(o_thead);
    d_adv = arena.at<float>(o_adv);
    d_actor_weight = arena.at<float>(o_aw);
    d_critic_weight = arena.at<float>(o_cw);
    d_anchor_logp = arena.at<float>(o_anc);
    d_anchor_cand_logp = arena.at<__half>(o_ancc);
    d_traj_critic_w = arena.at<float>(o_tcw);
    d_adv_stats = arena.at<double>(o_ast);

    ep.prev_dec = d_prev_dec;
    ep.d_traj_head = d_traj_head;
    ep.slot_offset = 0U;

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
    if (d_traj_head != nullptr && num_games > 0) {
        hydra3::cuda_check(
            cudaMemsetAsync(
                d_traj_head,
                0xFF,
                static_cast<std::size_t>(num_games) * 4U * sizeof(std::int32_t),
                stream
            ),
            "reset archive traj_head"
        );
    }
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
        } else if (a == "--critic-classes") {
            cfg.critic_classes =
                parse_pos_int(require_arg(args, i, "--critic-classes"), "--critic-classes");
        } else if (a == "--gated-attn") {
            cfg.gated_attn = true;
        } else if (a == "--attn-res") {
            cfg.attn_res = true;
        } else if (a == "--v7") {
            cfg.critic_classes = 4;
            cfg.gated_attn = true;
            cfg.attn_res = true;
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
    std::print(R"(,"d_star_phoenix":)");
    if (res.has_d_star) {
        std::print("{:.6f}", res.d_star_phoenix);
    } else {
        std::print("null");
    }
    std::print(R"(,"d_star_ci_95":)");
    if (res.has_d_star_ci) {
        std::print("[{:.6f},{:.6f}]", res.d_star_ci_low, res.d_star_ci_high);
    } else {
        std::print("null");
    }
    std::print(
        R"(,"p4_zero_replicates":{},"delta_pt_7d":{:.6f},"delta_pt_9d":{:.6f},"delta_pt_10d":{:.6f},"pt10_ci_95":)",
        res.p4_zero_replicates,
        res.delta_pt_7d,
        res.delta_pt_9d,
        res.delta_pt_10d
    );
    if (res.has_pt10_ci) {
        std::print("[{:.6f},{:.6f}]", res.pt10_ci_low, res.pt10_ci_high);
    } else {
        std::print("null");
    }
    std::println(R"(,"elapsed_ms":{:.2f}}})", res.elapsed_ms);
    return 0;
}

namespace {

struct BenchOptions {
    hydra3::ModelConfig cfg{};
    std::string tables_dir = "mahcu/assets";
    std::uint64_t seed = 1ULL;
    int games = 1024;
    int generations = 2;
    int epochs = 1;
    int minibatch = 1024;
    bool use_fp8 = false;
};

BenchOptions parse_bench_options(const std::vector<std::string>& args) {
    BenchOptions bopt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--games") {
            bopt.games = parse_pos_int(require_arg(args, i, "--games"), "--games");
        } else if (a == "--generations") {
            bopt.generations =
                parse_pos_int(require_arg(args, i, "--generations"), "--generations");
        } else if (a == "--epochs") {
            bopt.epochs = parse_pos_int(require_arg(args, i, "--epochs"), "--epochs");
        } else if (a == "--minibatch") {
            bopt.minibatch = parse_pos_int(require_arg(args, i, "--minibatch"), "--minibatch");
        } else if (a == "--seed") {
            bopt.seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a == "--tables") {
            bopt.tables_dir = std::string(require_arg(args, i, "--tables"));
        } else if (a == "--scorer") {
            const auto sc = require_arg(args, i, "--scorer");
            bopt.cfg.scorer =
                (sc == "plain") ? hydra3::ScorerKind::Plain : hydra3::ScorerKind::Edit;
        } else if (a == "--width") {
            bopt.cfg.width = parse_pos_int(require_arg(args, i, "--width"), "--width");
        } else if (a == "--depth") {
            bopt.cfg.depth = parse_pos_int(require_arg(args, i, "--depth"), "--depth");
        } else if (a == "--heads") {
            bopt.cfg.heads = parse_pos_int(require_arg(args, i, "--heads"), "--heads");
        } else if (a == "--ff") {
            bopt.cfg.ff = parse_pos_int(require_arg(args, i, "--ff"), "--ff");
        } else if (a == "--critic-classes") {
            bopt.cfg.critic_classes =
                parse_pos_int(require_arg(args, i, "--critic-classes"), "--critic-classes");
        } else if (a == "--gated-attn") {
            bopt.cfg.gated_attn = true;
        } else if (a == "--attn-res") {
            bopt.cfg.attn_res = true;
        } else if (a == "--v7") {
            bopt.cfg.critic_classes = 4;
            bopt.cfg.gated_attn = true;
            bopt.cfg.attn_res = true;
        } else if (a == "--precision") {
            bopt.use_fp8 = parse_precision_fp8(require_arg(args, i, "--precision"));
        } else {
            throw std::invalid_argument("unknown bench option: " + std::string(a));
        }
    }
    bopt.cfg.validate();
    return bopt;
}

}  // namespace

int cmd_bench(const std::vector<std::string>& args) {
    const BenchOptions bopt = parse_bench_options(args);
    const hydra3::ModelConfig& cfg = bopt.cfg;
    const std::string& tables_dir = bopt.tables_dir;
    const int games = bopt.games;
    const int generations = bopt.generations;
    const int epochs = bopt.epochs;
    const int minibatch = bopt.minibatch;
    const std::uint64_t seed = bopt.seed;
    const bool use_fp8 = bopt.use_fp8;

    const mahcu::TableSet tables = load_mahcu_tables(tables_dir);
    hydra3::PolicyParams params(cfg);
    hydra3::init_policy_seeded(params, seed);
    hydra3::PolicyOptimState optim(params);

    const std::uint32_t cap_dec = static_cast<std::uint32_t>(std::max(games * 1450, 262144));
    const std::uint32_t cap_act = cap_dec * 10U;
    RolloutArchiveBuffers arch(games, cap_dec, cap_act);

    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(tables.view, ecfg, games, seed);
    const std::size_t cublas_ws = hydra3::query_device_profile().cublas_ws_bytes;
    hydra3::PolicyRunner runner(cublas_ws, /*allow_inplace_reduction=*/true, use_fp8);
    hydra3::GraphedRolloutCollector collector(cfg, games, 16);
    hydra3::PolicyTrainer trainer(cublas_ws, use_fp8);
    const int cand_cap = std::max(minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer mb_trainer(cfg, minibatch, cand_cap, use_fp8);

    cudaStream_t train_stream = nullptr;
    int least_pri = 0;
    int greatest_pri = 0;
    hydra3::cuda_check(
        cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri),
        "bench stream priority range"
    );
    const int train_pri = hydra3::main_train_stream_priority(least_pri, greatest_pri);
    hydra3::cuda_check(
        cudaStreamCreateWithPriority(&train_stream, cudaStreamNonBlocking, train_pri),
        "bench stream"
    );
    auto stream_cleanup = [&] noexcept {
        if (train_stream != nullptr) {
            (void)cudaStreamDestroy(train_stream);
            train_stream = nullptr;
        }
    };

    double total_roll_ms = 0.0;
    double total_learn_ms = 0.0;
    std::uint64_t total_dec = 0U;
    std::uint32_t total_skips = 0U;

    try {
        const hydra3::OptimizerConfig opt_cfg{};
        const hydra3::PpoConfig ppo_cfg{};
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
    } catch (...) {
        stream_cleanup();
        throw;
    }
    stream_cleanup();

    const double roll_dps = static_cast<double>(total_dec) / (total_roll_ms * 1e-3);
    const double learn_dps = static_cast<double>(total_dec * static_cast<std::uint64_t>(epochs)) /
        (total_learn_ms * 1e-3);
    const double e2e_dps =
        static_cast<double>(total_dec) / ((total_roll_ms + total_learn_ms) * 1e-3);
    const double ws_mib = static_cast<double>(mb_trainer.workspace_bytes()) / (1024.0 * 1024.0);

    std::println(
        R"({{"precision":"{}","games":{},"generations":{},"epochs":{},"minibatch":{},"decisions":{},"nonfinite_skips":{},"rollout_ms":{:.2f},"learner_ms":{:.2f},"total_ms":{:.2f},"rollout_dec_per_s":{:.0f},"learner_dec_per_s":{:.0f},"e2e_dec_per_s":{:.0f},"train_ws_mib":{:.2f}}})",
        use_fp8 ? "fp8" : "bf16",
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

}  // namespace hydra3::cli
