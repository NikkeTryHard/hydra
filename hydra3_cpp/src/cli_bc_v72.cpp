#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/v72/v72_bc.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "v72_bc_state_bridge.hpp"

namespace hydra3::v72 {
namespace {

void print_bc_v72_usage() {
    std::puts(
        "Usage: hydra3 bc-v72 --dirs <dir1,dir2,...> --out-dir <dir> [options]\n"
        "  --gpu <target>              Optional exact GPU target "
        "(rtx5070|rtxpro6000|gh200|h100)\n"
        "  --assets-dir <dir>          MahCu lookup tables dir (default: mahcu/assets)\n"
        "  --out-dir <dir>             Output checkpoint dir (default: v7/v7.2/runs/bc_v72_dev)\n"
        "  --dirs <d1,d2,...>          MJAI corpus directories (comma-separated or multi-arg)\n"
        "  --val-dirs <d1,d2,...>      Optional validation MJAI directories\n"
        "  --manifest-cache <path>     Optional cached corpus manifest path\n"
        "  --player-weights <path>     Optional empirical-Bayes player weights file\n"
        "  --init-actor <ckpt>         Optional initial Actor safetensors checkpoint\n"
        "  --init-privq <ckpt>         Optional initial PrivQCritic safetensors checkpoint\n"
        "  --arch <5m|5m_clean|5m_loop222|4m|6m|14m|...> Actor preset (default: 5m)\n"
        "  --critic-arch <arch|auto>   PrivQCritic preset (default: same as --arch)\n"
        "  --wire-version <6|7>        Wire schema version (default: preset, 7 on 5m)\n"
        "  --max-events <N>            Event-GRU history length (0=auto: 72 v6, 96 v7)\n"
        "  --[no-]s3-equiv             Enable/disable Option S3-C suit symmetry projection\n"
        "  --[no-]directed-graph-bias  Enable/disable 24-edge directed graph bias\n"
        "  --[no-]cand-direct          Enable/disable FP32 [13,16] cand_feat direct skip\n"
        "  --[no-]train-privq          Train PrivQCritic alongside Actor (default: on)\n"
        "  --[no-]privq-factorization-a Use Fact-A unified unseen pool in PrivQ (default: on)\n"
        "  --[no-]qboost-4seat         Enable 4-seat opponent Q-rank4 head (default: off)\n"
        "  --[no-]tenhou-00a9-only     Filter to Tenhou 00a9 Houou logs (default: on)\n"
        "  --[no-]critic-subsample-kyoku Subsample critic targets per kyoku (default: on)\n"
        "  --[no-]cand-target-stop-grad Stop-grad before cand_target head (default: on)\n"
        "  --gpus <W>                  Number of GPUs for DDP (default: 1)\n"
        "  --batch-size <B>            Per-GPU microbatch size (default: 2048)\n"
        "  --grad-accum <K>            Microbatches per optimizer step (default: 1)\n"
        "  --chunk-decisions <N>       Host stream chunk size (default: 65536)\n"
        "  --reservoir-decisions <N>   Cross-game reservoir shuffle size (default: 2097152)\n"
        "  --num-workers <N>           Rust decoder worker threads (0=auto)\n"
        "  --epochs <E>                Training epochs (default: 2)\n"
        "  --max-steps <N>             Optional max optimizer steps (0=full epochs)\n"
        "  --val-max-decisions <N>     Validation decision cap (default: 262144)\n"
        "  --log-every <N>             Log cadence in steps (default: 25)\n"
        "  --val-every <N>             Validation cadence in steps (default: 500)\n"
        "  --save-every <N>            Checkpoint cadence in steps (default: 1000)\n"
        "  --seed <U64>                RNG seed (default: 742026)\n"
        "  --actor-lr <F>              Actor peak LR (default: 3e-4)\n"
        "  --critic-lr <F>             PrivQCritic peak LR (default: 3e-4)\n"
        "  --lr-min-ratio <F>          Min LR decay ratio (default: 0.10)\n"
        "  --warmup-frac <F>           Linear warmup fraction (default: 0.05)\n"
        "  --wsd-stable-frac <F>       WSD stable plateau fraction (default: 0.80)\n"
        "  --muon-lr-ratio <F>         Muon 2D LR multiplier (default: 2.0)\n"
        "  --muon-wd <F>               Actor Muon 2D weight decay (default: 0.01)\n"
        "  --adam-wd <F>               Actor AdamW weight decay (default: 0.01)\n"
        "  --adam-beta2 <F>            AdamW beta2 (default: 0.95)\n"
        "  --critic-muon-wd <F>        PrivQ Muon 2D weight decay (default: 0.02)\n"
        "  --critic-wd <F>             PrivQ AdamW weight decay (default: 0.02)\n"
        "  --max-grad-norm <F>         Global gradient clip norm (default: 1.0)\n"
        "  --label-smoothing <F>       Policy label smoothing (default: 0.015)\n"
        "  --actor-weight-min <F>      Min EB player weight clamp (default: 0.25)\n"
        "  --actor-weight-max <F>      Max EB player weight clamp (default: 4.0)\n"
        "  --ema-beta <F>              Actor EMA decay (default: 0.995)\n"
        "  --privq-ema-beta <F>        PrivQ EMA decay (default: 0.99)\n"
        "  --b1-weight <F>             Actor B1 CD1 belief aux weight (default: 0.08)\n"
        "  --b2-weight <F>             Actor B2 wait/danger aux weight (default: 0.04)\n"
        "  --b2-pos-weight <F>         Positive-class BCE weight on B2 (default: 4.0)\n"
        "  --actor-rank4-weight <F>    Actor ValueHead rank4 weight (default: 0.0)\n"
        "  --actor-hlgauss-weight <F>  Actor ValueHead HL-Gauss weight (default: 0.0)\n"
        "  --cand-target-weight <F>    Actor cand_target aux weight (default: 0.03)\n"
        "  --read-target-weight <F>    Actor ReadingTarget aux weight (default: 0.0)\n"
        "  --q-rk4-weight <F>          PrivQ dist-q-rank4 CE weight (default: 1.0)\n"
        "  --q-mse-weight <F>          PrivQ scalar utility MSE weight (default: 0.50)\n"
        "  --q-huber-delta <F>         PrivQ Huber delta (>0 enables Huber, default: 0.0)\n"
        "  --critic-rank4-weight <F>   PrivQ 4-seat rank CE weight (default: 0.50)\n"
        "  --critic-hlgauss-weight <F> PrivQ HL-Gauss delta weight (default: 0.15)\n"
        "  --utility-mode <tenhou|arena|mean_rank> Placement utility mode (default: arena)\n"
        "  --uma-lambda <F>            Tenhou placement Uma lambda (default: 8.5)\n"
        "  --ns-mode <polar5|pion|pion32|pion23> Muon NS mode (default: polar5)\n"
        "  --use-muon / --no-muon      Enable/disable Muon 2D optimizer (default: on)\n"
        "  --bf16-ns / --no-bf16-ns    BF16 or FP32 Newton-Schulz (default: FP32)\n"
        "  --test-same-gpu             Unit-test DDP lockstep on 1 GPU"
    );
}

#ifdef HYDRA3_HAS_BC_RUST

struct BcCliMeta {
    std::string gpu_target;
    std::string arch = "5m";
    std::string critic_arch;
    int wire_version_override = 0;
    int max_events_override = -1;
    int s3_equiv_override = -1;
    int directed_graph_bias_override = -1;
    int cand_direct_override = -1;
    bool privq_factorization_a = true;
};

void append_csv_dirs(const std::string& token, std::vector<std::string>& dst) {
    std::size_t pos = 0U;
    while (pos <= token.size()) {
        const std::size_t comma = token.find(',', pos);
        const std::size_t len = (comma == std::string::npos) ? (token.size() - pos) : (comma - pos);
        if (len > 0U) {
            dst.push_back(token.substr(pos, len));
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1U;
    }
}

void consume_dir_list(
    const std::string& flag,
    const std::vector<std::string>& args,
    std::size_t& i,
    std::vector<std::string>& dst
) {
    if (i + 1U >= args.size()) {
        throw std::invalid_argument("bc-v72: missing value for " + flag);
    }
    append_csv_dirs(args[++i], dst);
    while (i + 1U < args.size() && !args[i + 1U].empty() && args[i + 1U][0] != '-') {
        append_csv_dirs(args[++i], dst);
    }
}

V72NsMode parse_ns_mode(std::string_view s) {
    if (s == "polar5" || s == "polar" || s == "polar_express5") {
        return V72NsMode::PolarExpress5;
    }
    if (s == "pion" || s == "pion32") {
        return V72NsMode::Pion32;
    }
    if (s == "pion23") {
        return V72NsMode::Pion23;
    }
    throw std::invalid_argument(
        "bc-v72: --ns-mode must be polar5|pion|pion32|pion23, got '" + std::string(s) + "'"
    );
}

bool parse_bc_paths_and_arch(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72BcConfig& cfg,
    BcCliMeta& meta
) {
    auto need = [&] -> const std::string& {
        if (i + 1U >= args.size()) {
            throw std::invalid_argument("bc-v72: missing value for " + a);
        }
        return args[++i];
    };
    if (a == "--gpu") {
        meta.gpu_target = need();
    } else if (a == "--assets-dir" || a == "--assets") {
        cfg.assets_dir = need();
    } else if (a == "--out-dir") {
        cfg.out_dir = need();
    } else if (a == "--dirs") {
        consume_dir_list(a, args, i, cfg.dirs);
    } else if (a == "--val-dirs") {
        consume_dir_list(a, args, i, cfg.val_dirs);
    } else if (a == "--manifest-cache") {
        cfg.manifest_cache = need();
    } else if (a == "--player-weights") {
        cfg.player_weights_path = need();
    } else if (a == "--init-actor") {
        cfg.init_actor_ckpt = need();
    } else if (a == "--init-privq") {
        cfg.init_privq_ckpt = need();
    } else if (a == "--arch") {
        meta.arch = need();
    } else if (a == "--critic-arch") {
        meta.critic_arch = need();
    } else if (a == "--wire-version") {
        const int wv = std::stoi(need());
        if (wv != 6 && wv != 7) {
            throw std::invalid_argument("bc-v72: --wire-version must be 6 or 7");
        }
        meta.wire_version_override = wv;
    } else if (a == "--max-events") {
        const int me = std::stoi(need());
        if (me < 0 || me > kV73MaxEvents) {
            throw std::invalid_argument("bc-v72: --max-events must be in [0, 96]");
        }
        meta.max_events_override = me;
    } else if (a == "--s3-equiv") {
        meta.s3_equiv_override = 1;
    } else if (a == "--no-s3-equiv") {
        meta.s3_equiv_override = 0;
    } else if (a == "--directed-graph-bias") {
        meta.directed_graph_bias_override = 1;
    } else if (a == "--no-directed-graph-bias") {
        meta.directed_graph_bias_override = 0;
    } else if (a == "--cand-direct") {
        meta.cand_direct_override = 1;
    } else if (a == "--no-cand-direct") {
        meta.cand_direct_override = 0;
    } else if (a == "--train-privq") {
        cfg.train_privq = true;
    } else if (a == "--no-train-privq") {
        cfg.train_privq = false;
    } else if (a == "--privq-factorization-a") {
        meta.privq_factorization_a = true;
    } else if (a == "--no-privq-factorization-a") {
        meta.privq_factorization_a = false;
    } else if (a == "--qboost-4seat") {
        cfg.qboost_4seat = true;
    } else if (a == "--no-qboost-4seat") {
        cfg.qboost_4seat = false;
    } else if (a == "--tenhou-00a9-only") {
        cfg.tenhou_00a9_only = true;
    } else if (a == "--no-tenhou-00a9-only") {
        cfg.tenhou_00a9_only = false;
    } else if (a == "--critic-subsample-kyoku") {
        cfg.critic_subsample_kyoku = true;
    } else if (a == "--no-critic-subsample-kyoku") {
        cfg.critic_subsample_kyoku = false;
    } else if (a == "--cand-target-stop-grad") {
        cfg.cand_target_stop_grad = true;
    } else if (a == "--no-cand-target-stop-grad") {
        cfg.cand_target_stop_grad = false;
    } else {
        return false;
    }
    return true;
}

bool parse_bc_schedule_and_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72BcConfig& cfg
) {
    auto need = [&] -> const std::string& {
        if (i + 1U >= args.size()) {
            throw std::invalid_argument("bc-v72: missing value for " + a);
        }
        return args[++i];
    };
    if (a == "--gpus") {
        cfg.gpus = std::stoi(need());
    } else if (a == "--batch-size") {
        cfg.batch_size = std::stoi(need());
    } else if (a == "--grad-accum") {
        cfg.grad_accum = std::stoi(need());
    } else if (a == "--chunk-decisions") {
        cfg.chunk_decisions = std::stoi(need());
    } else if (a == "--reservoir-decisions") {
        cfg.reservoir_decisions = std::stoi(need());
    } else if (a == "--num-workers") {
        cfg.num_workers = std::stoi(need());
    } else if (a == "--epochs") {
        cfg.epochs = std::stoi(need());
    } else if (a == "--max-steps") {
        cfg.max_steps = std::stoull(need());
    } else if (a == "--val-max-decisions") {
        cfg.val_max_decisions = std::stoull(need());
    } else if (a == "--log-every") {
        cfg.log_every = std::stoull(need());
    } else if (a == "--val-every") {
        cfg.val_every = std::stoull(need());
    } else if (a == "--save-every") {
        cfg.save_every = std::stoull(need());
    } else if (a == "--seed") {
        cfg.seed = std::stoull(need());
    } else if (a == "--actor-lr") {
        cfg.actor_lr = std::stof(need());
    } else if (a == "--critic-lr") {
        cfg.critic_lr = std::stof(need());
    } else if (a == "--lr-min-ratio") {
        cfg.lr_min_ratio = std::stof(need());
    } else if (a == "--warmup-frac") {
        cfg.warmup_frac = std::stof(need());
    } else if (a == "--wsd-stable-frac") {
        cfg.wsd_stable_frac = std::stof(need());
    } else if (a == "--muon-lr-ratio") {
        cfg.muon_lr_ratio = std::stof(need());
    } else if (a == "--muon-wd") {
        cfg.muon_wd = std::stof(need());
    } else if (a == "--adam-wd") {
        cfg.adam_wd = std::stof(need());
    } else if (a == "--adam-beta2") {
        const float b2 = std::stof(need());
        if (!std::isfinite(b2) || b2 <= 0.0F || b2 >= 1.0F) {
            throw std::invalid_argument("bc-v72: --adam-beta2 must be in (0, 1)");
        }
        cfg.adam_beta2 = b2;
    } else if (a == "--critic-muon-wd") {
        cfg.critic_muon_wd = std::stof(need());
    } else if (a == "--critic-wd") {
        cfg.critic_wd = std::stof(need());
    } else if (a == "--max-grad-norm") {
        cfg.max_grad_norm = std::stof(need());
    } else if (a == "--label-smoothing") {
        cfg.label_smoothing = std::stof(need());
    } else if (a == "--actor-weight-min") {
        cfg.actor_weight_min = std::stof(need());
    } else if (a == "--actor-weight-max") {
        cfg.actor_weight_max = std::stof(need());
    } else if (a == "--ema-beta") {
        cfg.ema_beta = std::stof(need());
    } else if (a == "--privq-ema-beta") {
        cfg.privq_ema_beta = std::stof(need());
    } else {
        return false;
    }
    return true;
}

bool parse_bc_losses_and_modes(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72BcConfig& cfg
) {
    auto need = [&] -> const std::string& {
        if (i + 1U >= args.size()) {
            throw std::invalid_argument("bc-v72: missing value for " + a);
        }
        return args[++i];
    };
    if (a == "--b1-weight") {
        cfg.b1_weight = std::stof(need());
    } else if (a == "--b2-weight") {
        cfg.b2_weight = std::stof(need());
    } else if (a == "--b2-pos-weight") {
        cfg.b2_pos_weight = std::stof(need());
    } else if (a == "--actor-rank4-weight") {
        cfg.actor_rank4_weight = std::stof(need());
    } else if (a == "--actor-hlgauss-weight") {
        cfg.actor_hlgauss_weight = std::stof(need());
    } else if (a == "--cand-target-weight") {
        cfg.cand_target_weight = std::stof(need());
    } else if (a == "--read-target-weight" || a == "--reading-target-weight") {
        cfg.read_target_weight = std::stof(need());
    } else if (a == "--q-rk4-weight") {
        cfg.q_rk4_weight = std::stof(need());
    } else if (a == "--q-mse-weight") {
        cfg.q_mse_weight = std::stof(need());
    } else if (a == "--q-huber-delta") {
        cfg.q_huber_delta = std::stof(need());
    } else if (a == "--critic-rank4-weight") {
        cfg.critic_rank4_weight = std::stof(need());
    } else if (a == "--critic-hlgauss-weight") {
        cfg.critic_hlgauss_weight = std::stof(need());
    } else if (a == "--utility-mode") {
        cfg.utility_mode = v72_utility_mode_from_name(need());
    } else if (a == "--uma-lambda") {
        cfg.uma_lambda = std::stof(need());
    } else if (a == "--ns-mode") {
        cfg.ns_mode = parse_ns_mode(need());
    } else if (a == "--use-muon") {
        cfg.use_muon = true;
    } else if (a == "--no-muon") {
        cfg.use_muon = false;
    } else if (a == "--bf16-ns") {
        cfg.bf16_ns = true;
    } else if (a == "--no-bf16-ns") {
        cfg.bf16_ns = false;
    } else if (a == "--test-same-gpu") {
        cfg.test_same_gpu = true;
    } else {
        return false;
    }
    return true;
}

void finalize_bc_model_configs(V72BcConfig& cfg, const BcCliMeta& meta) {
    V72ModelConfig acfg = v72_actor_config_from_name(meta.arch);
    if (meta.wire_version_override > 0) {
        acfg.wire_version = meta.wire_version_override;
    }
    if (meta.max_events_override >= 0) {
        acfg.max_events = meta.max_events_override;
    } else if (acfg.is_v73_wire() && acfg.max_events < kV73MaxEvents) {
        acfg.max_events = kV73MaxEvents;
    } else if (!acfg.is_v73_wire() && acfg.max_events > kV72MaxEvents) {
        acfg.max_events = kV72MaxEvents;
    }
    if (meta.s3_equiv_override >= 0) {
        acfg.enable_s3_equiv = (meta.s3_equiv_override != 0);
    }
    if (meta.directed_graph_bias_override >= 0) {
        acfg.directed_graph_bias = (meta.directed_graph_bias_override != 0);
    }
    if (meta.cand_direct_override >= 0) {
        acfg.enable_cand_direct = (meta.cand_direct_override != 0) && acfg.is_v73_wire();
    } else {
        acfg.enable_cand_direct = acfg.enable_cand_direct && acfg.is_v73_wire();
    }
    acfg.enable_cand_target = (cfg.cand_target_weight > 0.0F);
    acfg.enable_reading_heads = (cfg.read_target_weight > 0.0F);

    const std::string& critic_arch_eff = meta.critic_arch.empty() ? meta.arch : meta.critic_arch;
    V72ModelConfig qcfg = v72_privq_config_from_names(critic_arch_eff, meta.arch);
    qcfg.wire_version = acfg.wire_version;
    qcfg.max_events = acfg.effective_max_events();
    qcfg.directed_graph_bias = acfg.directed_graph_bias;
    qcfg.enable_s3_equiv = acfg.enable_s3_equiv;
    qcfg.enable_cand_direct = false;
    qcfg.enable_cand_target = false;
    qcfg.enable_reading_heads = false;
    qcfg.enable_dist_q_rank4 = (cfg.q_rk4_weight > 0.0F) || cfg.qboost_4seat;
    qcfg.privq_factorization_a = meta.privq_factorization_a;

    cfg.actor_cfg = acfg;
    cfg.privq_cfg = qcfg;
}

void validate_bc_config(const V72BcConfig& cfg) {
    if (cfg.dirs.empty()) {
        throw std::invalid_argument("bc-v72: requires at least one corpus directory via --dirs");
    }
    if (cfg.gpus <= 0) {
        throw std::invalid_argument("bc-v72: --gpus must be > 0");
    }
    if (cfg.batch_size <= 0) {
        throw std::invalid_argument("bc-v72: --batch-size must be > 0");
    }
    if (cfg.grad_accum <= 0) {
        throw std::invalid_argument("bc-v72: --grad-accum must be > 0");
    }
    if (cfg.chunk_decisions <= 0) {
        throw std::invalid_argument("bc-v72: --chunk-decisions must be > 0");
    }
    if (cfg.reservoir_decisions < 0) {
        throw std::invalid_argument("bc-v72: --reservoir-decisions must be >= 0");
    }
    if (cfg.num_workers < 0) {
        throw std::invalid_argument("bc-v72: --num-workers must be >= 0");
    }
    if (cfg.epochs <= 0 && cfg.max_steps == 0ULL) {
        throw std::invalid_argument("bc-v72: requires --epochs > 0 or --max-steps > 0");
    }
}

#endif

}  // namespace

int run_bc_v72_cli(int argc, char** argv) {
    std::vector<std::string> args;
    if (argc > 0 && argv != nullptr) {
        args.reserve(static_cast<std::size_t>(argc));
        for (int idx = 0; idx < argc; ++idx) {
            args.emplace_back(argv[idx] != nullptr ? argv[idx] : "");
        }
    }
    for (std::size_t i = 1U; i < args.size(); ++i) {
        if (args[i] == "-h" || args[i] == "--help") {
            print_bc_v72_usage();
            return 0;
        }
    }
#ifndef HYDRA3_HAS_BC_RUST
    std::println(
        stderr,
        "bc-v72: Rust BC staticlib is disabled in this build; reconfigure CMake with "
        "-DHYDRA3_ENABLE_BC_RUST=ON"
    );
    return 1;
#else
    V72BcConfig cfg{};
    cfg.assets_dir = "mahcu/assets";
    cfg.out_dir = "v7/v7.2/runs/bc_v72_dev";
    BcCliMeta meta{};

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (!parse_bc_paths_and_arch(a, args, i, cfg, meta) &&
            !parse_bc_schedule_and_opt(a, args, i, cfg) &&
            !parse_bc_losses_and_modes(a, args, i, cfg)) {
            throw std::invalid_argument("bc-v72: unknown option " + a);
        }
    }

    finalize_bc_model_configs(cfg, meta);
    validate_bc_config(cfg);

    if (!meta.gpu_target.empty()) {
        v72_select_gpu_target_by_name(meta.gpu_target);
    } else {
        v72_select_gpu_target(v72_detect_exact_gpu_target(-1));
    }

    const V72BcSummary s = run_v72_bc_ddp(cfg);
    std::println(
        "[bc-v72 DONE] steps={} decs={} mismatch={} train_ce={:.4f} train_top1={:.4f} "
        "train_q_ce={:.4f} best_val_ce={:.4f} best_val_top1={:.4f} best_val_q_ce={:.4f} "
        "{:.0f} dec/s",
        s.steps_done,
        s.decisions_seen,
        s.action_mismatches,
        s.last_train_ce,
        s.last_train_top1,
        s.last_train_q_ce,
        s.best_val_ce,
        s.best_val_top1,
        s.best_val_q_ce,
        s.decisions_per_sec
    );
    return 0;
#endif
}

}  // namespace hydra3::v72
