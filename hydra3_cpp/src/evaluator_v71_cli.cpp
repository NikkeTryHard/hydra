#include <cuda_runtime.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "evaluator_v71_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "mahcu/tables_io.hpp"
#include "v71_host_common.hpp"
#include "v71_rung1_cli_parse.hpp"

namespace hydra3::v71 {
namespace {

struct MultiEvalGpuContext {
    std::vector<int> dev_ids;
    std::vector<cudaStream_t> streams;
    std::vector<std::unique_ptr<V71PolicyRunner>> runners;
    std::vector<std::unique_ptr<V71PolicyParams>> refs;
    std::vector<std::unique_ptr<V71PolicyParams>> cands;

    explicit MultiEvalGpuContext(std::size_t wg)
        : dev_ids(wg), streams(wg, nullptr), runners(wg), refs(wg), cands(wg) {}

    ~MultiEvalGpuContext() noexcept {
        for (std::size_t r = 0U; r < dev_ids.size(); ++r) {
            if (cudaSetDevice(dev_ids[r]) == cudaSuccess) {
                if (streams[r] != nullptr) {
                    (void)cudaStreamSynchronize(streams[r]);
                    (void)cudaStreamDestroy(streams[r]);
                    streams[r] = nullptr;
                }
                runners[r].reset();
                refs[r].reset();
                cands[r].reset();
            }
        }
    }

    MultiEvalGpuContext(const MultiEvalGpuContext&) = delete;
    MultiEvalGpuContext& operator=(const MultiEvalGpuContext&) = delete;
    MultiEvalGpuContext(MultiEvalGpuContext&&) = delete;
    MultiEvalGpuContext& operator=(MultiEvalGpuContext&&) = delete;
};

V71EvalResult run_cmd_eval_v71_multi_gpu(
    const mahcu::Tables& tables,
    const std::filesystem::path& cand_path,
    const std::filesystem::path& ref_path,
    PrecisionMode prec,
    int gpus,
    int blocks,
    int cohort_blocks,
    std::uint64_t seed,
    const V71OorasuOptions* cand_oorasu
) {
    int dev_count = 0;
    cuda_check(cudaGetDeviceCount(&dev_count), "eval v71 device count");
    if (gpus > dev_count) {
        throw std::invalid_argument(
            "v7.1 eval --gpus " + std::to_string(gpus) + " exceeds visible CUDA devices (" +
            std::to_string(dev_count) + ")"
        );
    }
    const ScopedCudaDevice restore_dev;
    const auto wg = static_cast<std::size_t>(gpus);
    const bool same_ckpt = (ref_path == cand_path);
    MultiEvalGpuContext ctx(wg);
    std::vector<std::exception_ptr> init_errs(wg);
    {
        std::vector<std::jthread> init_threads;
        init_threads.reserve(wg);
        for (std::size_t r = 0U; r < wg; ++r) {
            ctx.dev_ids[r] = static_cast<int>(r);
            init_threads.emplace_back([&, r] {
                try {
                    cuda_check(cudaSetDevice(ctx.dev_ids[r]), "eval v71 multi init set dev");
                    cuda_check(
                        cudaStreamCreateWithFlags(&ctx.streams[r], cudaStreamNonBlocking),
                        "eval v71 multi stream"
                    );
                    ctx.cands[r] =
                        load_v71_checkpoint_new(cand_path, prec, nullptr, ctx.streams[r]);
                    if (!same_ckpt) {
                        ctx.refs[r] =
                            load_v71_checkpoint_new(ref_path, prec, nullptr, ctx.streams[r]);
                    }
                    ctx.runners[r] =
                        std::make_unique<V71PolicyRunner>(query_device_profile().cublas_ws_bytes);
                    cuda_check(cudaStreamSynchronize(ctx.streams[r]), "eval v71 multi init sync");
                } catch (...) {
                    init_errs[r] = std::current_exception();
                }
            });
        }
    }
    for (const auto& ep : init_errs) {
        if (ep) {
            std::rethrow_exception(ep);
        }
    }
    std::vector<const V71PolicyParams*> cand_ptrs(wg);
    std::vector<const V71PolicyParams*> ref_ptrs(wg);
    std::vector<V71PolicyRunner*> run_ptrs(wg);
    for (std::size_t r = 0U; r < wg; ++r) {
        cand_ptrs[r] = ctx.cands[r].get();
        ref_ptrs[r] = same_ckpt ? ctx.cands[r].get() : ctx.refs[r].get();
        run_ptrs[r] = ctx.runners[r].get();
    }
    return evaluate_v71_paired_multi_gpu(
        tables,
        cand_ptrs,
        ref_ptrs,
        run_ptrs,
        ctx.dev_ids,
        blocks,
        seed,
        prec,
        cohort_blocks,
        ctx.streams,
        cand_oorasu
    );
}

V71EvalResult run_cmd_eval_v71_mixed(
    const mahcu::Tables& tables,
    const std::filesystem::path& cand_path,
    const std::vector<std::string>& mixed_paths,
    PrecisionMode pr,
    int blocks,
    int cohort_blocks,
    std::uint64_t seed,
    const V71OorasuOptions* cand_oorasu
) {
    if (mixed_paths.size() != 3U) {
        throw std::invalid_argument("--mixed-opps requires exactly 3 comma-separated checkpoints");
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto cand = load_v71_checkpoint_new(cand_path, pr);
    std::array<std::unique_ptr<V71PolicyParams>, 3> opps;
    std::array<const V71PolicyParams*, 3> opp_ptrs{};
    for (std::size_t i = 0U; i < 3U; ++i) {
        opps[i] = load_v71_checkpoint_new(mixed_paths[i], pr);
        opp_ptrs[i] = opps[i].get();
    }
    V71PolicyRunner runner;
    const eval_detail::EvalPartial partial = eval_detail::run_eval_block_range(
        tables,
        *cand,
        *opps[0],
        runner,
        0,
        blocks,
        seed,
        pr,
        cohort_blocks,
        nullptr,
        cand_oorasu,
        &opp_ptrs
    );
    V71EvalResult out{};
    eval_detail::finalize_eval(out, partial, blocks, seed);
    const auto dt = std::chrono::steady_clock::now() - t0;
    out.core.elapsed_ms = std::chrono::duration<double, std::milli>(dt).count();
    return out;
}

void print_eval_v71_json(
    PrecisionMode pr,
    const V71EvalResult& ev,
    bool rung1_enabled,
    const V71Rung1SearchStats& r1_stats
) {
    const EvalResult& r = ev.core;
    std::print(R"({{"event":"eval_v71","arch":"v7.1","precision":"{}")", precision_mode_name(pr));
    std::print(R"(,"wall_blocks":{},"completed_hanchan":{})", r.wall_blocks, r.completed_hanchan);
    std::print(R"(,"mean_rank":{:.6f},"rank_delta":{:.6f})", r.candidate_mean_rank, r.rank_delta);
    std::print(R"(,"ci_low":{:.6f},"ci_high":{:.6f})", r.ci_low, r.ci_high);
    std::print(R"(,"d_star":{:.6f},"delta_pt_10d":{:.6f})", r.d_star_phoenix, r.delta_pt_10d);
    std::print(R"(,"d_win":{:.6f},"d_houjuu":{:.6f})", ev.d_win, ev.d_houjuu);
    std::print(R"(,"riichi_rate":{:.6f},"call_rate":{:.6f})", r.cand_riichi_rate, r.cand_call_rate);
    std::print(
        R"(,"cand_fuuro_by_round":[{:.6f},{:.6f},{:.6f},{:.6f}])",
        ev.cand_fuuro_by_round[0],
        ev.cand_fuuro_by_round[1],
        ev.cand_fuuro_by_round[2],
        ev.cand_fuuro_by_round[3]
    );
    std::print(
        R"(,"ref_fuuro_by_round":[{:.6f},{:.6f},{:.6f},{:.6f}])",
        ev.ref_fuuro_by_round[0],
        ev.ref_fuuro_by_round[1],
        ev.ref_fuuro_by_round[2],
        ev.ref_fuuro_by_round[3]
    );
    if (rung1_enabled) {
        std::print(
            R"(,"rung1_turns":{},"rung1_voi_exits":{},"rung1_oorasu_win":{},"rung1_sashikomi":{})",
            r1_stats.total_turns,
            r1_stats.voi_early_exits,
            r1_stats.oorasu_win_turns,
            r1_stats.oorasu_sashikomi_turns
        );
        const double mcmc_acc = (r1_stats.mcmc_proposals > 0U)
            ? (static_cast<double>(r1_stats.mcmc_accepts) /
               static_cast<double>(r1_stats.mcmc_proposals))
            : 0.0;
        std::print(
            R"(,"rung1_rollouts":{},"rung1_sh_exits":{},"rung1_sir_turns":{},"rung1_mcmc_turns":{},"rung1_mcmc_acc":{:.3f},"rung1_overrides":{},"rung1_vetoes":{},"rung1_ms":{:.2f})",
            r1_stats.rollout_turns,
            r1_stats.sh_early_exits,
            r1_stats.sir_reweighted_turns,
            r1_stats.mcmc_turns,
            mcmc_acc,
            r1_stats.sparta_overrides,
            r1_stats.sparta_vetoes,
            r1_stats.total_ms
        );
    }
    std::println(R"(,"elapsed_ms":{:.2f}}})", r.elapsed_ms);
    (void)std::fflush(stdout);
}

struct EvalV71CliOpts {
    std::filesystem::path cp, rp, priv_cp;
    std::vector<std::string> mixed_opps;
    std::string td = "mahcu/assets";
    PrecisionMode pr = PrecisionMode::Fp32;
    int bl = 4, cb = 64, gpus = 1;
    std::uint64_t sd = 1ULL;
    V71OorasuOptions oorasu{};
    V71Rung1SearchConfig rung1{};
};

EvalV71CliOpts parse_eval_v71_cli_opts(const std::vector<std::string>& args) {
    EvalV71CliOpts o{};
    auto ps = [&](std::size_t& i, std::string_view f) -> std::string_view {
        return (i + 1U < args.size()) ? std::string_view(args[++i])
                                      : throw std::invalid_argument("missing " + std::string(f));
    };
    auto pf = [&](std::size_t& i, std::string_view f) {
        const std::string_view s = ps(i, f);
        float v = 0.0F;
        const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        if (s.empty() || ec != std::errc{} || p != s.data() + s.size() || !std::isfinite(v) ||
            v < 0.0F) {
            throw std::invalid_argument("bad float: " + std::string(f));
        }
        return v;
    };
    auto pu = [&](std::size_t& i, std::string_view f) {
        const std::string_view s = ps(i, f);
        std::uint64_t v = 0ULL;
        const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        return (!s.empty() && ec == std::errc{} && p == s.data() + s.size())
            ? v
            : throw std::invalid_argument("bad uint: " + std::string(f));
    };
    std::string priv_str;
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--arch") {
            const std::string_view val = ps(i, a);
            if (val != "v7.1") {
                throw std::invalid_argument(
                    "unsupported --arch for v7.1 eval (expected v7.1): " + std::string(val)
                );
            }
            continue;
        }
        if (a == "--v71" || a == "--arch=v7.1") {
            continue;
        }
        if (a == "--candidate" || a == "--a" || a == "--ckpt" || a == "--reference" || a == "--b") {
            ((a == "--reference" || a == "--b") ? o.rp : o.cp) = ps(i, a);
        } else if (a == "--blocks" || a == "--cohort") {
            (a == "--blocks" ? o.bl : o.cb) = static_cast<int>(pu(i, a));
        } else if (a == "--gpus") {
            o.gpus = static_cast<int>(pu(i, a));
            if (o.gpus < 1) {
                throw std::invalid_argument("--gpus must be >= 1");
            }
        } else if (a == "--seed") {
            o.sd = pu(i, a);
        } else if (a == "--precision") {
            const std::string_view p = ps(i, a);
            o.pr = (p == "fp32")                  ? PrecisionMode::Fp32
                : (p == "tf32")                   ? PrecisionMode::Tf32
                : (p == "bf16_sr" || p == "bf16") ? PrecisionMode::Bf16Sr
                                                  : throw std::invalid_argument("bad --precision");
        } else if (a == "--tables") {
            o.td = std::string(ps(i, a));
        } else if (a == "--oorasu-pmcpa") {
            o.oorasu.enabled = true;
        } else if (a == "--oorasu-tau") {
            o.oorasu.tau_al = pf(i, a);
            o.rung1.oorasu_tau = o.oorasu.tau_al;
        } else if (a == "--oorasu-lambda") {
            o.oorasu.ppo_lambda = pf(i, a);
            o.rung1.ppo_lambda = o.oorasu.ppo_lambda;
        } else if (a == "--oorasu-grp") {
            o.oorasu.grp_path = std::string(ps(i, a));
            o.rung1.grp_path = o.oorasu.grp_path;
        } else if (a == "--mixed-opps") {
            append_v71_csv_paths(ps(i, a), o.mixed_opps);
        } else if (parse_v71_rung1_flag(args, i, o.rung1, priv_str)) {
            if (!priv_str.empty()) {
                o.priv_cp = priv_str;
            }
        } else if (!a.starts_with('-') && (o.cp.empty() || o.rp.empty())) {
            (o.cp.empty() ? o.cp : o.rp) = a;
        } else {
            throw std::invalid_argument("invalid v7.1 eval argument: " + std::string(a));
        }
    }
    if (o.cp.empty() || (o.rp.empty() && o.mixed_opps.empty())) {
        throw std::invalid_argument("v7.1 eval requires --candidate and --reference checkpoints");
    }
    return o;
}

}  // namespace

int cmd_eval_v71(const std::vector<std::string>& args) {
    EvalV71CliOpts o = parse_eval_v71_cli_opts(args);
    mahcu::TableSet tables{};
    if (std::string err; !mahcu::load_tables(o.td, tables, err)) {
        throw std::runtime_error("failed to load MahCu tables from " + o.td + ": " + err);
    }
    V71EvalResult ev{};
    V71Rung1SearchStats r1_stats{};
    const V71OorasuOptions* oorasu_ptr = o.oorasu.enabled ? &o.oorasu : nullptr;
    if (!o.mixed_opps.empty()) {
        ev = run_cmd_eval_v71_mixed(
            tables.view,
            o.cp,
            o.mixed_opps,
            o.pr,
            o.bl,
            o.cb,
            o.sd,
            oorasu_ptr
        );
    } else if (o.rung1.enabled) {
        const bool needs_priv_grp = (o.rung1.enable_1orbit_rollout || !o.rung1.vrpo_q_ckpt.empty());
        if (needs_priv_grp && !o.priv_cp.empty() && o.rung1.grp_path.empty()) {
            throw std::invalid_argument(
                "v7.1 eval --rung1-search --priv-ckpt requires --oorasu-grp for residual critic "
                "kyoku_start_p4 calibration"
            );
        }
        o.rung1.precision = o.pr;
        auto cand = load_v71_checkpoint_new(o.cp, o.pr);
        auto ref = (o.rp == o.cp) ? nullptr : load_v71_checkpoint_new(o.rp, o.pr);
        auto priv = o.priv_cp.empty() ? nullptr : load_v71_checkpoint_new(o.priv_cp, o.pr);
        ev = evaluate_v71_rung1_paired(
            tables.view,
            *cand,
            priv.get(),
            ref ? *ref : *cand,
            o.rung1,
            o.bl,
            o.sd,
            o.cb,
            nullptr,
            &r1_stats
        );
    } else if (o.gpus <= 1) {
        auto cand = load_v71_checkpoint_new(o.cp, o.pr);
        auto ref = (o.rp == o.cp) ? nullptr : load_v71_checkpoint_new(o.rp, o.pr);
        V71PolicyRunner runner;
        ev = evaluate_v71_paired_gpu(
            tables.view,
            *cand,
            ref ? *ref : *cand,
            runner,
            o.bl,
            o.sd,
            o.pr,
            o.cb,
            nullptr,
            oorasu_ptr
        );
    } else {
        ev = run_cmd_eval_v71_multi_gpu(
            tables.view,
            o.cp,
            o.rp,
            o.pr,
            o.gpus,
            o.bl,
            o.cb,
            o.sd,
            oorasu_ptr
        );
    }
    print_eval_v71_json(o.pr, ev, o.rung1.enabled && o.mixed_opps.empty(), r1_stats);
    return 0;
}

}  // namespace hydra3::v71
