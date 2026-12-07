#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71 {

namespace {

[[nodiscard]] std::string_view need_val(
    const std::vector<std::string>& args,
    std::size_t& idx,
    std::string_view flag
) {
    if (idx + 1U >= args.size()) {
        throw std::invalid_argument("missing value for " + std::string(flag));
    }
    return args[++idx];
}

template <typename T>
[[nodiscard]] T parse_uint_opt(std::string_view val, std::string_view flag) {
    T out{};
    const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), out);
    if (val.empty() || ec != std::errc{} || ptr != val.data() + val.size()) {
        throw std::invalid_argument(std::string(flag) + " must be an unsigned integer");
    }
    return out;
}

[[nodiscard]] int parse_pos_int_opt(std::string_view val, std::string_view flag) {
    int out = 0;
    const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), out);
    if (val.empty() || ec != std::errc{} || ptr != val.data() + val.size() || out < 1) {
        throw std::invalid_argument(std::string(flag) + " must be a positive integer");
    }
    return out;
}

[[nodiscard]] float parse_float_opt(std::string_view val, std::string_view flag, bool allow_zero) {
    double out = 0.0;
    const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), out);
    const bool bad_sign = allow_zero ? (out < 0.0) : (out <= 0.0);
    if (val.empty() || ec != std::errc{} || ptr != val.data() + val.size() || !std::isfinite(out) ||
        bad_sign) {
        throw std::invalid_argument(
            std::string(flag) + (allow_zero ? " must be non-negative" : " must be positive")
        );
    }
    return static_cast<float>(out);
}

[[nodiscard]] PrecisionMode parse_v71_precision(std::string_view val, std::string_view flag) {
    if (val == "fp32") {
        return PrecisionMode::Fp32;
    }
    if (val == "tf32") {
        return PrecisionMode::Tf32;
    }
    if (val == "bf16_sr") {
        return PrecisionMode::Bf16Sr;
    }
    throw std::invalid_argument(std::string(flag) + " must be fp32, tf32, or bf16_sr");
}

[[nodiscard]] OptimizerKind parse_v71_optimizer(std::string_view val) {
    if (val == "adamw" || val == "cautious_adamw") {
        return OptimizerKind::CautiousAdamW;
    }
    if (val == "muon" || val == "muon_clip" || val == "muon_pion") {
        return OptimizerKind::MuonClipPion;
    }
    throw std::invalid_argument("--optimizer must be adamw or muon");
}

[[nodiscard]] LrScheduleKind parse_v71_lr_schedule(std::string_view val) {
    if (val == "wsd") {
        return LrScheduleKind::Wsd;
    }
    if (val == "cosine") {
        return LrScheduleKind::Cosine;
    }
    throw std::invalid_argument("--lr-schedule must be wsd or cosine");
}

[[nodiscard]] int parse_augment_mode(std::string_view val) {
    if (val == "0") {
        return 0;
    }
    if (val == "1") {
        return 1;
    }
    if (val == "2") {
        return 2;
    }
    throw std::invalid_argument("--augment must be 0, 1, or 2");
}

[[nodiscard]] bool parse_table_flags(
    const std::vector<std::string>& args,
    std::size_t& idx,
    V71BcOptions& opt
) {
    const std::string_view a = args[idx];
    const std::array<std::pair<std::string_view, std::filesystem::path*>, 6U> paths = {{
        {"--best-out", &opt.best_out_path},
        {"--snapshot-dir", &opt.snapshot_dir},
        {"--manifest", &opt.manifest_path},
        {"--assets", &opt.assets_dir},
        {"--grp-weights", &opt.grp_weights_path},
        {"--player-weights", &opt.player_weights_path},
    }};
    for (const auto& [k, dst] : paths) {
        if (a == k) {
            *dst = std::filesystem::path(need_val(args, idx, k));
            return true;
        }
    }
    const std::array<std::pair<std::string_view, std::size_t*>, 9U> szs = {{
        {"--chunk-decisions", &opt.chunk_decisions},
        {"--reservoir-decisions", &opt.reservoir_decisions},
        {"--workers", &opt.num_workers},
        {"--val-games", &opt.val_games},
        {"--val-decisions", &opt.val_decisions},
        {"--eval-every-chunks", &opt.eval_every_chunks},
        {"--save-every-chunks", &opt.save_every_chunks},
        {"--snapshot-every-steps", &opt.snapshot_every_steps},
        {"--max-chunks", &opt.max_chunks},
    }};
    for (const auto& [k, dst] : szs) {
        if (a == k) {
            *dst = parse_uint_opt<std::size_t>(need_val(args, idx, k), k);
            return true;
        }
    }
    const std::array<std::pair<std::string_view, std::uint32_t*>, 4U> u32s = {{
        {"--warmup-steps", &opt.warmup_steps},
        {"--stable-steps", &opt.stable_steps},
        {"--total-steps", &opt.total_steps},
        {"--max-steps", &opt.max_steps},
    }};
    for (const auto& [k, dst] : u32s) {
        if (a == k) {
            *dst = parse_uint_opt<std::uint32_t>(need_val(args, idx, k), k);
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool parse_numeric_and_bool_flags(
    const std::vector<std::string>& args,
    std::size_t& idx,
    V71BcOptions& opt
) {
    const std::string_view a = args[idx];
    const std::array<std::pair<std::string_view, int*>, 3U> ints = {{
        {"--epochs", &opt.epochs},
        {"--minibatch", &opt.minibatch},
        {"--grad-accum", &opt.grad_accum},
    }};
    for (const auto& [k, dst] : ints) {
        if (a == k) {
            *dst = parse_pos_int_opt(need_val(args, idx, k), k);
            return true;
        }
    }

    struct FloatSpec {
        std::string_view flag;
        float* dst = nullptr;
        bool allow_zero = false;
    };

    const std::array<FloatSpec, 18U> floats = {{
        {"--lr", &opt.lr, false},
        {"--min-lr", &opt.min_lr, true},
        {"--beta1", &opt.beta1, false},
        {"--beta2", &opt.beta2, false},
        {"--eps", &opt.eps, false},
        {"--weight-decay", &opt.weight_decay, true},
        {"--max-grad-norm", &opt.max_grad_norm, true},
        {"--value-coef", &opt.value_coef, true},
        {"--grp-lambda-mc", &opt.grp_lambda_mc, true},
        {"--actor-weight-min", &opt.actor_weight_min, false},
        {"--actor-weight-max", &opt.actor_weight_max, false},
        {"--label-smoothing", &opt.label_smoothing, true},
        {"--label-smoothing-end", &opt.label_smoothing_end, true},
        {"--w-b1", &opt.w_b1, true},
        {"--w-b2a", &opt.w_b2a, true},
        {"--w-b2b", &opt.w_b2b, true},
        {"--w-b3-hl", &opt.w_b3_hl, true},
        {"--w-b3-cls", &opt.w_b3_cls, true},
    }};
    for (const FloatSpec& fs : floats) {
        if (a == fs.flag) {
            *fs.dst = parse_float_opt(need_val(args, idx, fs.flag), fs.flag, fs.allow_zero);
            return true;
        }
    }
    const std::array<std::pair<std::string_view, bool*>, 8U> bools = {{
        {"--resume", &opt.resume},
        {"--reset-cursor", &opt.reset_cursor},
        {"--allow-cold-opt", &opt.allow_cold_opt},
        {"--reset-best", &opt.reset_best},
        {"--eval-at-start", &opt.eval_at_start},
        {"--eval-only", &opt.eval_only},
        {"--tenhou-00a9-only", &opt.tenhou_00a9_only},
        {"--telemetry", &opt.telemetry},
    }};
    for (const auto& [k, dst] : bools) {
        if (a == k) {
            *dst = true;
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool parse_special_flags(
    const std::vector<std::string>& args,
    std::size_t& idx,
    V71BcOptions& opt
) {
    const std::string_view a = args[idx];
    if (a == "--v71") {
        return true;
    }
    if (a == "--precision") {
        opt.precision = parse_v71_precision(need_val(args, idx, a), a);
        return true;
    }
    if (a == "--eval-precision") {
        opt.eval_precision = parse_v71_precision(need_val(args, idx, a), a);
        return true;
    }
    if (a == "--optimizer") {
        opt.optimizer = parse_v71_optimizer(need_val(args, idx, a));
        return true;
    }
    if (a == "--lr-schedule") {
        opt.lr_schedule = parse_v71_lr_schedule(need_val(args, idx, a));
        return true;
    }
    if (a == "--seed") {
        opt.seed = parse_uint_opt<std::uint64_t>(need_val(args, idx, a), a);
        return true;
    }
    if (a == "--augment") {
        opt.augment_mode = parse_augment_mode(need_val(args, idx, a));
        return true;
    }
    if (a == "--dirs") {
        opt.dirs_csv = std::string(need_val(args, idx, a));
        return true;
    }
    if (a == "--val-dirs") {
        opt.val_dirs_csv = std::string(need_val(args, idx, a));
        return true;
    }
    if (a == "--start-game") {
        opt.start_game = parse_uint_opt<std::size_t>(need_val(args, idx, a), a);
        opt.start_game_set = true;
        return true;
    }
    if (a == "--start-decision") {
        opt.start_decision = parse_uint_opt<std::size_t>(need_val(args, idx, a), a);
        opt.start_decision_set = true;
        return true;
    }
    if (a == "--no-cautious") {
        opt.cautious = false;
        return true;
    }
    if (a == "--cautious") {
        opt.cautious = true;
        return true;
    }
    if (a == "-v" || a == "--verbose") {
        opt.verbose = true;
        opt.telemetry = true;
        return true;
    }
    return false;
}

void validate_v71_bc_options(const V71BcOptions& opt) {
    if (opt.source_path.empty() || opt.init_path.empty() ||
        (!opt.eval_only && opt.out_path.empty())) {
        throw std::invalid_argument(
            "v7.1 bc requires <source> <init.safetensors> <out.safetensors> (or --eval-only)"
        );
    }
    if (opt.chunk_decisions == 0U) {
        throw std::invalid_argument("--chunk-decisions must be positive");
    }
    if (opt.beta1 >= 1.0F || opt.beta2 >= 1.0F) {
        throw std::invalid_argument("--beta1 and --beta2 must be < 1.0");
    }
    if (opt.grp_lambda_mc > 1.0F) {
        throw std::invalid_argument("--grp-lambda-mc must be in [0.0, 1.0]");
    }
    if (opt.actor_weight_max < opt.actor_weight_min) {
        throw std::invalid_argument("--actor-weight-max must be >= --actor-weight-min");
    }
    if (opt.label_smoothing > 0.5F || opt.label_smoothing_end > 0.5F) {
        throw std::invalid_argument("--label-smoothing and --label-smoothing-end must be <= 0.5");
    }
}

}  // namespace

V71BcOptions parse_v71_bc_options(const std::vector<std::string>& args) {
    V71BcOptions opt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        if (parse_table_flags(args, i, opt) || parse_numeric_and_bool_flags(args, i, opt) ||
            parse_special_flags(args, i, opt)) {
            continue;
        }
        const std::string_view a = args[i];
        if (a.starts_with('-')) {
            throw std::invalid_argument("unknown v7.1 bc option: " + std::string(a));
        }
        if (opt.source_path.empty()) {
            opt.source_path = std::filesystem::path(a);
        } else if (opt.init_path.empty()) {
            opt.init_path = std::filesystem::path(a);
        } else if (opt.out_path.empty()) {
            opt.out_path = std::filesystem::path(a);
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    validate_v71_bc_options(opt);
    return opt;
}

void print_v71_bc_val_json(
    const V71BcEvalResult& v,
    std::uint32_t opt_step,
    std::size_t chunk_idx,
    std::uint64_t decisions_seen,
    bool is_best
) {
    std::println(
        R"({{"event":"bc_val","opt_step":{},"chunk":{},"decisions_seen":{},"is_best":{},"val_decisions":{},"val_trainable":{},"val_ce":{:.6f},"val_top1":{:.6f},"val_top3":{:.6f},"val_entropy":{:.6f},"val_discard_ce":{:.6f},"val_discard_top1":{:.6f},"val_discard_top3":{:.6f},"val_discard_n":{},"val_call_ce":{:.6f},"val_call_top1":{:.6f},"val_call_prec":{:.6f},"val_call_rec":{:.6f},"val_call_f1":{:.6f},"val_call_n":{},"val_riichi_ce":{:.6f},"val_riichi_top1":{:.6f},"val_riichi_prec":{:.6f},"val_riichi_rec":{:.6f},"val_riichi_f1":{:.6f},"val_riichi_n":{},"val_value_loss":{:.6f},"val_brier":{:.6f},"val_value_top1":{:.6f},"val_p_mean":[{:.5f},{:.5f},{:.5f},{:.5f}],"val_mean_conf":{:.6f},"val_logit_std":{:.6f},"val_logit_max_abs":{:.6f},"max_abs_logit":{:.6f},"val_overconf":{:.6f},"val_b1_loss":{:.6f},"val_b2a_loss":{:.6f},"val_b2b_loss":{:.6f},"val_b3_hl_loss":{:.6f},"val_b3_cls_loss":{:.6f},"b2_tenpai_auroc":{:.6f},"b3_hlgauss_ev":{:.6f},"ln_gamma_min":{:.6f},"ln_gamma_max":{:.6f},"attnres_q_max_abs":{:.6f},"w2d_rms":{:.6f},"w2d_max_rms":{:.6f},"w2d_enc_l2":{:.4f},"w2d_scorer_l2":{:.4f},"w2d_critic_l2":{:.4f},"w2d_belief_l2":{:.6f},"g1_min_head_std":{:.6f},"g1_min_head_mean":{:.6f},"g1_max_head_mean":{:.6f},"g1_dead_heads":{},"val_ms":{:.2f}}})",
        opt_step,
        chunk_idx,
        decisions_seen,
        is_best ? "true" : "false",
        v.decisions,
        v.trainable,
        v.ce_loss,
        v.top1_acc,
        v.top3_acc,
        v.entropy,
        v.discard_ce,
        v.discard_top1,
        v.discard_top3,
        v.discard_n,
        v.call_ce,
        v.call_top1,
        v.call_prec,
        v.call_rec,
        v.call_f1,
        v.call_n,
        v.riichi_ce,
        v.riichi_top1,
        v.riichi_prec,
        v.riichi_rec,
        v.riichi_f1,
        v.riichi_n,
        v.value_loss,
        v.value_brier,
        v.value_top1,
        v.value_p_mean[0],
        v.value_p_mean[1],
        v.value_p_mean[2],
        v.value_p_mean[3],
        v.mean_conf,
        v.logit_std,
        v.logit_max_abs,
        v.logit_max_abs,
        v.overconf,
        v.b1_loss,
        v.b2a_loss,
        v.b2b_loss,
        v.b3_hl_loss,
        v.b3_cls_loss,
        v.b2_tenpai_auroc,
        v.b3_hlgauss_ev,
        v.ln_gamma_min,
        v.ln_gamma_max,
        v.attnres_q_max_abs,
        v.w2d_rms,
        v.w2d_max_rms,
        v.w2d_enc_l2,
        v.w2d_scorer_l2,
        v.w2d_critic_l2,
        v.w2d_belief_l2,
        v.g1_min_head_std,
        v.g1_min_head_mean,
        v.g1_max_head_mean,
        v.g1_dead_heads,
        v.elapsed_ms
    );
    (void)std::fflush(stdout);
}

void probe_v71_weight_canaries(
    const V71PolicyParams& params,
    cudaStream_t stream,
    V71BcEvalResult& res
) {
    std::vector<float> hw;
    params.copy_f32_to_host(hw, stream);
    double g_min = std::numeric_limits<double>::infinity();
    double g_max = -std::numeric_limits<double>::infinity();
    double aq_max = 0.0;
    double sq_all = 0.0;
    double sq_enc = 0.0;
    double sq_sc = 0.0;
    double sq_cr = 0.0;
    double sq_bel = 0.0;
    double max_rms = 0.0;
    std::size_t n_all = 0U;
    for (const auto& sp : params.specs()) {
        const bool is_ln =
            (sp.name.contains("norm") || sp.name.contains("ln")) && sp.name.ends_with(".weight");
        const bool is_aq =
            (sp.name == "encoder.attn_res.query" || sp.name.contains("attn_res.query"));
        if (!is_ln && !is_aq && !sp.apply_wd) {
            continue;
        }
        double sq_t = 0.0;
        for (std::size_t i = 0U; i < sp.numel; ++i) {
            const auto v = static_cast<double>(hw[sp.offset_elems + i]);
            if (is_ln) {
                g_min = std::min(g_min, v);
                g_max = std::max(g_max, v);
            } else if (is_aq) {
                aq_max = std::max(aq_max, std::fabs(v));
            }
            if (sp.apply_wd) {
                sq_t += v * v;
            }
        }
        if (sp.apply_wd && sp.numel > 0U) {
            sq_all += sq_t;
            n_all += sp.numel;
            if (sp.shape.size() == 2U && sp.shape[0] >= 32U && sp.shape[1] >= 32U) {
                max_rms = std::max(max_rms, std::sqrt(sq_t / static_cast<double>(sp.numel)));
            }
            if (sp.name.starts_with("belief.")) {
                sq_bel += sq_t;
            } else if (sp.lr_group == LrGroup::Encoder) {
                sq_enc += sq_t;
            } else if (sp.lr_group == LrGroup::Scorer) {
                sq_sc += sq_t;
            } else {
                sq_cr += sq_t;
            }
        }
    }
    if (std::isfinite(g_min)) {
        res.ln_gamma_min = g_min;
        res.ln_gamma_max = g_max;
    }
    res.attnres_q_max_abs = aq_max;
    if (n_all > 0U) {
        res.w2d_rms = std::sqrt(sq_all / static_cast<double>(n_all));
        res.w2d_max_rms = max_rms;
        res.w2d_enc_l2 = std::sqrt(sq_enc);
        res.w2d_scorer_l2 = std::sqrt(sq_sc);
        res.w2d_critic_l2 = std::sqrt(sq_cr);
        res.w2d_belief_l2 = std::sqrt(sq_bel);
    }
}

}  // namespace hydra3::v71
