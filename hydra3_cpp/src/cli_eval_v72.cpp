#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"

namespace hydra3::v72 {

namespace eval_detail {
inline constexpr std::uint32_t kExplicitDepth = 1U << 0U;
inline constexpr std::uint32_t kExplicitTau = 1U << 1U;
inline constexpr std::uint32_t kExplicitOorasuTau = 1U << 2U;
inline constexpr std::uint32_t kExplicitSpartaGuard = 1U << 3U;
inline constexpr std::uint32_t kExplicitSpartaZ = 1U << 4U;
inline constexpr std::uint32_t kExplicitScreenWorlds = 1U << 5U;
inline constexpr std::uint32_t kExplicitConfirmWorlds = 1U << 6U;
inline constexpr std::uint32_t kExplicitPolicyPortfolio = 1U << 7U;

std::uint32_t swap_cli_explicit_search_flags(std::uint32_t mask) noexcept;

}  // namespace eval_detail

namespace {

struct ScopedCliExplicitSearchFlags {
    std::uint32_t prev = 0U;

    explicit ScopedCliExplicitSearchFlags(std::uint32_t mask) noexcept
        : prev(eval_detail::swap_cli_explicit_search_flags(mask)) {}

    ~ScopedCliExplicitSearchFlags() noexcept {
        (void)eval_detail::swap_cli_explicit_search_flags(prev);
    }

    ScopedCliExplicitSearchFlags(const ScopedCliExplicitSearchFlags&) = delete;
    ScopedCliExplicitSearchFlags& operator=(const ScopedCliExplicitSearchFlags&) = delete;
    ScopedCliExplicitSearchFlags(ScopedCliExplicitSearchFlags&&) = delete;
    ScopedCliExplicitSearchFlags& operator=(ScopedCliExplicitSearchFlags&&) = delete;
};

void print_eval_v72_usage() {
    std::puts(
        "Usage: hydra3 eval-v72 --gpu <rtx5070|rtxpro6000|gh200|h100> --cand <ckpt> --opp <ckpt> "
        "[options]\n"
        "  --gpu <target>            REQUIRED exact GPU target (rtx5070|rtxpro6000|gh200|h100)\n"
        "  --cand-type <v72|v71|mortal0308|epsilon760> Candidate model family (default: v72)\n"
        "  --cand-arch <4m|5m|5m_clean|5m_rec|6m|14m|14m_rec|mvp|18m|21m|27m|54m|fast12m> "
        "Candidate "
        "v7.2 arch (default: 54m)\n"
        "  --cand-fp32               Run v7.1/ext candidate in FP32\n"
        "  --cand-prec <auto|fp32|tf32|bf16> External candidate precision (default: auto)\n"
        "  --opp-type <v71|v72|mortal0308|epsilon760> Opponent model family (default: v71)\n"
        "  --opp-arch <4m|5m|5m_clean|5m_rec|6m|14m|14m_rec|mvp|18m|21m|27m|54m|fast12m> Opponent "
        "arch "
        "when --opp-type v72\n"
        "  --opp-prec <auto|fp32|tf32|bf16> External opponent precision (default: auto)\n"
        "  --assets-dir <dir>        MahCu lookup tables dir (default: mahcu/assets)\n"
        "  --games <N>               Total paired CRN hanchan games (default: 256)\n"
        "  --batch-games <B>         Parallel GPU games (default: 2048 on gh200, 256 elsewhere)\n"
        "  --no-continuous-refill    Disable continuous quad-slot refill (use locked waves)\n"
        "  --uma-lambda <F>          Tenhou lambda for pt (default: 8.5)\n"
        "  --cand-temp <T>           Candidate sampling temp (default: 0.0 greedy)\n"
        "  --opp-temp <T>            Opponent sampling temp (default: 0.0 greedy)\n"
        "  --opp-fp32                Run v7.1 opponent in FP32 instead of Bf16Sr\n"
        "  --aivat                   Enable baked-in MahCu GPU Tier-0++ AIVAT variance reduction\n"
        "  --bidirectional           Run symmetric 1v3 + 3v1 (independent direction seeds "
        "default)\n"
        "  --legacy-coupled-dir-seed Reuse identical quad seeds across 1v3 and 3v1 (legacy repro)\n"
        "  --json-out <path>         Write structured JSON eval summary to path\n"
        "  --search-rung <0..4>      Candidate test-time search rung (default: 0)\n"
        "  --cand-privq <path>       Candidate PrivQCritic ckpt (for --search-rung >= 1)\n"
        "  --cand-privq-arch <auto|14m|...> Candidate PrivQCritic preset (default: auto)\n"
        "  --cand-bnet <path>        Candidate B-Net v7.2 ckpt (for --search-rung >= 2)\n"
        "  --cand-fast <path>        Candidate v7.2-Fast ckpt (for --search-rung >= 4)\n"
        "  --cand-fast-arch <auto|fast12m|14m> Candidate Fast rollout preset (default: auto)\n"
        "  --search-worlds <K>       Sampled belief worlds per move (default: 256)\n"
        "  --search-depth <D>        Rung-4 rollout depth plies (default: 4)\n"
        "  --search-tau <F>          God-Equation prior KL tau (default: 0.25)\n"
        "  --search-oorasu-tau <F>   Oorasu pMCPA tau (<0=default 0.15, 0=exact argmax)\n"
        "  --search-sparta-guard     Require Welch LCB / signed z >= sparta-z to override prior\n"
        "  --search-sparta-z <F>     Signed Welch z threshold (default: 2.0)\n"
        "  --utility-mode <tenhou|arena|mean_rank> Search utility mode (default: tenhou)\n"
        "  --dist-q-rank4            Load distributional 4-rank PrivQCritic\n"
        "  --search-screen-worlds <N> Two-phase stratified screening worlds (0=off)\n"
        "  --search-confirm-worlds <N> Independent Maurer-Pontil confirmation worlds (0=off)\n"
        "  --search-policy-portfolio Enable {neutral,safety,value} continuation portfolio\n"
        "  --search-ataraxos-core    Apply Stage-5 Ataraxos-Core Rung-4 defaults\n"
        "  --search-rollout-to-kyoku-end Roll out Rung-4 until kyoku end\n"
        "  --search-bayes-reweight   Enable ESS-tempered Bayesian opponent likelihood reweight\n"
        "  --search-bayes-ess-floor <F> Min ESS ratio for Bayesian auto-tempering (default: 0.45)\n"
        "  --privq-fact-a            Enable VR-1B Factorization-A PrivQCritic encoding in search\n"
        "  --no-agari-certified      Disable Oorasu AgariOrder.CERTIFIED 32-bit ura-DP\n"
        "  --agari-certified-0ply    Enable RC-7 AgariOrder.CERTIFIED clamp on 0-ply eval\n"
        "  --dual-agari-report       Run raw then +AgariOrder.CERTIFIED 0-ply and report delta\n"
        "  --seed <U64>              RNG seed (default: 72500)"
    );
}

bool parse_eval_search_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72EvalConfig& cfg,
    std::uint32_t& explicit_search_flags
) {
    auto need = [&] -> const std::string& {
        if (i + 1U >= args.size()) {
            throw std::invalid_argument("eval-v72: missing value for " + a);
        }
        return args[++i];
    };
    if (a == "--search-rung") {
        cfg.search_rung = std::stoi(need());
    } else if (a == "--cand-privq") {
        cfg.cand_privq_ckpt = need();
    } else if (a == "--cand-privq-arch") {
        cfg.cand_privq_arch = need();
    } else if (a == "--cand-bnet") {
        cfg.cand_bnet_ckpt = need();
    } else if (a == "--cand-fast") {
        cfg.cand_fast_ckpt = need();
    } else if (a == "--cand-fast-arch") {
        cfg.cand_fast_arch = need();
    } else if (a == "--search-worlds") {
        cfg.search_worlds = std::stoi(need());
    } else if (a == "--search-depth") {
        cfg.search_depth = std::stoi(need());
        explicit_search_flags |= eval_detail::kExplicitDepth;
    } else if (a == "--search-tau") {
        cfg.search_tau = std::stof(need());
        explicit_search_flags |= eval_detail::kExplicitTau;
    } else if (a == "--search-oorasu-tau") {
        cfg.search_oorasu_tau = std::stof(need());
        explicit_search_flags |= eval_detail::kExplicitOorasuTau;
    } else if (a == "--search-sparta-guard") {
        cfg.search_sparta_guard = true;
        explicit_search_flags |= eval_detail::kExplicitSpartaGuard;
    } else if (a == "--search-sparta-z") {
        cfg.search_sparta_z = std::stof(need());
        explicit_search_flags |= eval_detail::kExplicitSpartaZ;
    } else if (a == "--search-screen-worlds") {
        cfg.search_screen_worlds = std::stoi(need());
        explicit_search_flags |= eval_detail::kExplicitScreenWorlds;
    } else if (a == "--search-confirm-worlds") {
        cfg.search_confirm_worlds = std::stoi(need());
        explicit_search_flags |= eval_detail::kExplicitConfirmWorlds;
    } else if (a == "--search-policy-portfolio") {
        cfg.search_policy_portfolio = true;
        explicit_search_flags |= eval_detail::kExplicitPolicyPortfolio;
    } else if (a == "--search-ataraxos-core") {
        cfg.search_ataraxos_core = true;
    } else if (a == "--search-rollout-to-kyoku-end") {
        cfg.search_rollout_to_kyoku_end = true;
    } else if (a == "--search-bayes-reweight") {
        cfg.search_bayes_reweight = true;
    } else if (a == "--search-bayes-ess-floor") {
        cfg.search_bayes_ess_floor = std::stof(need());
    } else {
        return false;
    }
    return true;
}

}  // namespace

int cmd_eval_v72(const std::vector<std::string>& args) {
    V72EvalConfig cfg{};
    cfg.auto_batch_games = true;
    std::string gpu_target;
    std::uint32_t explicit_search_flags = 0U;
    bool explicit_cand_prec = false;
    bool explicit_opp_prec = false;
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need = [&] -> const std::string& {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument("eval-v72: missing value for " + a);
            }
            return args[++i];
        };
        if (a == "-h" || a == "--help") {
            print_eval_v72_usage();
            return 0;
        }
        if (a == "--gpu") {
            gpu_target = need();
        } else if (a == "--cand") {
            cfg.cand_ckpt = need();
        } else if (a == "--opp") {
            cfg.opp_ckpt = need();
        } else if (a == "--cand-type") {
            cfg.cand_type = need();
        } else if (a == "--cand-arch") {
            cfg.cand_arch = need();
        } else if (a == "--cand-fp32") {
            cfg.cand_fp32 = true;
        } else if (a == "--cand-prec") {
            cfg.cand_prec = need();
            explicit_cand_prec = true;
        } else if (a == "--opp-type") {
            cfg.opp_type = need();
        } else if (a == "--opp-arch") {
            cfg.opp_arch = need();
        } else if (a == "--opp-prec") {
            cfg.opp_prec = need();
            explicit_opp_prec = true;
        } else if (a == "--assets-dir") {
            cfg.assets_dir = need();
        } else if (a == "--games") {
            cfg.games = std::stoi(need());
        } else if (a == "--batch-games") {
            cfg.batch_games = std::stoi(need());
            cfg.auto_batch_games = false;
        } else if (a == "--no-continuous-refill") {
            cfg.continuous_refill = false;
        } else if (a == "--uma-lambda") {
            cfg.uma_lambda = std::stof(need());
        } else if (a == "--cand-temp") {
            cfg.cand_temp = std::stof(need());
        } else if (a == "--opp-temp") {
            cfg.opp_temp = std::stof(need());
        } else if (a == "--opp-fp32") {
            cfg.opp_fp32 = true;
        } else if (a == "--aivat") {
            cfg.use_aivat = true;
        } else if (a == "--bidirectional") {
            cfg.bidirectional = true;
        } else if (a == "--legacy-coupled-dir-seed") {
            cfg.indep_dir_seeds = false;
        } else if (a == "--json-out") {
            cfg.json_out = need();
        } else if (a == "--utility-mode") {
            cfg.utility_mode = v72_utility_mode_from_name(need());
        } else if (a == "--dist-q-rank4") {
            cfg.dist_q_rank4 = true;
        } else if (a == "--privq-fact-a") {
            cfg.privq_factorization_a = true;
        } else if (a == "--no-agari-certified") {
            cfg.enable_agari_certified = false;
        } else if (a == "--agari-certified-0ply") {
            cfg.enable_agari_certified_0ply = true;
        } else if (a == "--no-agari-certified-0ply") {
            cfg.enable_agari_certified_0ply = false;
        } else if (a == "--dual-agari-report") {
            cfg.dual_agari_report = true;
        } else if (a == "--seed") {
            cfg.seed = std::stoull(need());
        } else if (parse_eval_search_opt(a, args, i, cfg, explicit_search_flags)) {
        } else {
            throw std::invalid_argument("eval-v72: unknown option " + a);
        }
    }
    if (cfg.cand_fp32) {
        if (explicit_cand_prec && cfg.cand_prec != "auto" && cfg.cand_prec != "fp32") {
            throw std::invalid_argument(
                "eval-v72: conflicting --cand-fp32 and --cand-prec " + cfg.cand_prec
            );
        }
        cfg.cand_prec = "fp32";
    }
    if (cfg.opp_fp32) {
        if (explicit_opp_prec && cfg.opp_prec != "auto" && cfg.opp_prec != "fp32") {
            throw std::invalid_argument(
                "eval-v72: conflicting --opp-fp32 and --opp-prec " + cfg.opp_prec
            );
        }
        cfg.opp_prec = "fp32";
    }
    v72_select_gpu_target_by_name(gpu_target);
    const ScopedCliExplicitSearchFlags explicit_flags_guard(explicit_search_flags);
    const auto s = run_v72_paired_eval(cfg);
    std::println(
        "[eval-v72 DONE] games={} ({} quads{}) arena_pl={:+.4f}+/-{:.4f} (raw={:+.4f}+/-{:.4f}) "
        "MR={:.4f}+/-{:.4f} pt7d={:+.2f}+/-{:.2f} pt9d_rel={:+.2f}+/-{:.2f} "
        "HDan={:.2f}+/-{:.2f} TDan={:.2f}+/-{:.2f} r1={:.3f} r2={:.3f} r3={:.3f} r4={:.3f} "
        "score={:.0f} {:.1f} g/s",
        s.games_completed,
        s.quads_completed,
        s.bidirectional ? " bidir" : "",
        s.arena_pl_norm,
        s.arena_pl_norm_se,
        s.arena_pl_raw,
        s.arena_pl_raw_se,
        s.mean_rank,
        s.mean_rank_se,
        s.pt_7d,
        s.pt_7d_se,
        s.pt_9d_rel,
        s.pt_9d_se,
        s.stable_dan_houou,
        s.stable_dan_houou_se,
        s.stable_dan_tokujou,
        s.stable_dan_tokujou_se,
        s.rank_rates[0],
        s.rank_rates[1],
        s.rank_rates[2],
        s.rank_rates[3],
        s.mean_score,
        s.games_per_sec
    );
    if (cfg.use_aivat) {
        std::println(
            "[eval-v72 AIVAT] applied={} K={} active_ch={} max|z|={:.2f} (ch={}) "
            "T2={:.2f} (p={:.4f}) hausman_z={:+.2f} VR={:.2f}x "
            "PL120_CS95=[{:+.2f},{:+.2f}] "
            "(pl_raw {:+.4f}+/-{:.4f} -> {:+.4f}+/-{:.4f} | pt7d {:+.2f}+/-{:.2f} -> "
            "{:+.2f}+/-{:.2f})",
            s.aivat_applied ? "yes" : "no",
            s.aivat_k_folds,
            s.aivat_active_channels,
            s.aivat_max_abs_z,
            s.aivat_worst_channel,
            s.aivat_hotelling_t2,
            s.aivat_hotelling_p,
            s.aivat_hausman_z,
            s.aivat_vr_factor,
            s.arena_pl120_cs95_lo,
            s.arena_pl120_cs95_hi,
            s.raw_arena_pl_raw,
            s.raw_arena_pl_raw_se,
            s.arena_pl_raw,
            s.arena_pl_raw_se,
            s.raw_pt_7d,
            s.raw_pt_7d_se,
            s.pt_7d,
            s.pt_7d_se
        );
    }
    if (cfg.search_rung > 0 && s.search_calls > 0ULL) {
        std::println(
            "[eval-v72 SEARCH R{}] calls={} override={:.1f}% voi_skip={:.1f}% oorasu={:.1f}% "
            "strat={:.1f}% ms(mean/p95/max)={:.2f}/{:.2f}/{:.2f} cont(N/S/V)={:.0f}/{:.0f}/{:.0f}% "
            "eb_lo={:+.4f}",
            cfg.search_rung,
            s.search_calls,
            100.0 * s.search_override_rate,
            100.0 * s.search_voi_skip_rate,
            100.0 * s.search_oorasu_rate,
            100.0 * s.search_stratified_rate,
            s.search_ms_mean,
            s.search_ms_p95,
            s.search_ms_max,
            100.0 * s.search_cont_policy_fracs[0],
            100.0 * s.search_cont_policy_fracs[1],
            100.0 * s.search_cont_policy_fracs[2],
            s.search_confirm_eb_mean
        );
    }
    if (s.bidirectional) {
        std::println(
            "[eval-v72 BIDIR] 1v3 pl_raw={:+.4f}+/-{:.4f} pt7d={:+.2f}+/-{:.2f} pt9d_rel={:+.2f} "
            "HDan={:.2f} | "
            "3v1(opp) pl_raw={:+.4f}+/-{:.4f} pt7d={:+.2f}+/-{:.2f} pt9d_rel={:+.2f} HDan={:.2f}",
            s.dir_1v3.arena_pl_raw,
            s.dir_1v3.arena_pl_raw_se,
            s.dir_1v3.pt_7d,
            s.dir_1v3.pt_7d_se,
            s.dir_1v3.pt_9d_rel,
            s.dir_1v3.stable_dan_houou,
            s.dir_3v1_opp.arena_pl_raw,
            s.dir_3v1_opp.arena_pl_raw_se,
            s.dir_3v1_opp.pt_7d,
            s.dir_3v1_opp.pt_7d_se,
            s.dir_3v1_opp.pt_9d_rel,
            s.dir_3v1_opp.stable_dan_houou
        );
    }
    if (s.dual_agari_reported) {
        std::println(
            "[eval-v72 AGARI-CERT-0PLY] aivat_pl120={:+.2f} delta_pl120={:+.2f} cb_share={:.1f}%",
            s.agari_cert_0ply_aivat_pl120,
            s.agari_cert_0ply_delta_pl120,
            100.0 * s.agari_cert_0ply_cb_share
        );
    }
    return 0;
}

}  // namespace hydra3::v72
