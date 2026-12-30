#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_mjai_v72_internal.hpp"

namespace hydra3::v72::mjai_v72_detail {

void apply_ataraxos_core_to_options(ServeV72Options& opt) noexcept {
    V72SearchR34Config ac{};
    v72_apply_ataraxos_core_defaults(ac);
    opt.search_ataraxos_core = true;
    opt.search_tau = ac.tau;
    opt.search_oorasu_tau = ac.oorasu_tau;
    opt.search_dealin_blend = ac.dealin_blend;
    opt.search_voi_skip = ac.voi_skip_prob;
    opt.search_sparta_guard = ac.use_sparta_guard;
    opt.search_sparta_z = ac.sparta_z;
    opt.search_control_variate = ac.use_control_variate;
    opt.screen_worlds = ac.screen_worlds;
    opt.confirm_worlds = ac.confirm_worlds;
    opt.policy_portfolio = ac.enable_policy_portfolio;
    opt.search_shortlist = ac.init_shortlist;
    opt.search_depth = ac.rollout_depth;
}

void print_serve_v72_usage() {
    std::puts(
        "Usage: hydra3 mjai-serve-v72 --gpu <rtx5070|rtxpro6000|gh200|h100> "
        "--cand <v72.safetensors> [options]\n"
        "  --gpu <target>            REQUIRED exact GPU target (rtx5070|rtxpro6000|gh200|h100)\n"
        "  --arch <14m|14m_rec|mvp|18m|21m|27m|54m|fast12m> Actor preset (default: 54m)\n"
        "  --privq <ckpt>            Optional v7.2-PrivQCritic ckpt (Rung 1..5)\n"
        "  --privq-arch <auto|14m|...> Optional PrivQCritic preset (default: auto)\n"
        "  --bnet <ckpt>             Optional B-Net v7.2 ckpt (Rung 2..5)\n"
        "  --fast <ckpt>             Optional v7.2-Fast ckpt (Rung 4..5; optional with "
        "--search-ataraxos-core)\n"
        "  --fast-arch <auto|fast12m|14m> Optional Fast rollout preset (default: auto)\n"
        "  --assets <dir>            MahCu tables dir (default: mahcu/assets)\n"
        "  --search-rung <0..5>      0=0ply, 1=B1, 2=BNet, 3=DealIn+Oorasu, 4=FastHalving, "
        "5=Ponder\n"
        "  --search-worlds <K>       Belief worlds K (default: 256)\n"
        "  --search-depth <D>        Rung-4 rollout depth plies (default: 4; 12 in ataraxos-core)\n"
        "  --search-shortlist <M>    Rung-4 initial shortlist size (default: 8; 4 in "
        "ataraxos-core)\n"
        "  --search-tau <T>          God-Equation KL temperature (default: 0.25; 0.03 in "
        "ataraxos-core)\n"
        "  --search-oorasu-tau <T>   Oorasu pMCPA tau (<0=inherit tau, 0=exact argmax)\n"
        "  --search-voi-skip <P>     Non-Oorasu VoI skip prior threshold (default: 0.985; >1=off)\n"
        "  --search-ataraxos-core    Enable Clean Ataraxos-Core Rung-4 defaults (direct actor)\n"
        "  --search-kyoku-end        Latch Rung-4 rollout lanes at kyoku settlement\n"
        "  --search-sparta-guard     Require Welch LCB / signed z >= sparta-z to override prior\n"
        "  --search-sparta-z <Z>     Signed Welch z threshold (default: 2.0)\n"
        "  --override-log <path>     Append per-decision V72OverrideGateRecord JSONL diagnostics\n"
        "  --uma-lambda <L>          Placement Uma lambda (default: 8.5)\n"
        "  --utility-mode <tenhou|arena|mean_rank> Search utility mode (default: tenhou)\n"
        "  --rules <tenhou|majsoul|mleague> Active mahcu RuleConfig preset (default: tenhou)\n"
        "  --dist-q-rank4            Load distributional 4-rank PrivQCritic\n"
        "  --privq-fact-a            Enable VR-1B Factorization-A PrivQCritic wire in search\n"
        "  --no-privq-fact-a         Disable VR-1B Factorization-A auto-detection\n"
        "  --agari-certified         Enable exact reachable-ura AgariOrder.CERTIFIED (default: "
        "on)\n"
        "  --no-agari-certified      Disable AgariOrder.CERTIFIED terminal certification\n"
        "  --search-bayes-reweight   Enable ESS-tempered Bayesian opponent-action reweighting\n"
        "  --search-bayes-ess-floor <F> Bayesian auto-tempering ESS floor ratio (default: 0.45)\n"
        "  --search-bayes-eps-opp <F> Bayesian OOD uniform smoothing epsilon (default: 0.05)\n"
        "  --search-bayes-max-events <N> Max causal opponent events for Bayes reweight (default: "
        "3)\n"
        "  --bank-aware              Enable RiichiDev 3s-grace + 15s-bank clock allocator\n"
        "  --screen-worlds <N>       Two-phase stratified screening worlds (0=off)\n"
        "  --confirm-worlds <N>      Independent Maurer-Pontil confirmation worlds (0=off)\n"
        "  --policy-portfolio        Enable {neutral,safety,value} continuation portfolio\n"
        "  --ponder-draws <P>        Max speculative hero draws (default: 10)\n"
        "  --seed <U64>              RNG seed (default: 72900)"
    );
}

ServeV72Options parse_serve_v72_options(const std::vector<std::string>& args) {
    ServeV72Options opt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need = [&] -> const std::string& {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument("mjai-serve-v72: missing value for " + a);
            }
            return args[++i];
        };
        if (a == "-h" || a == "--help") {
            print_serve_v72_usage();
            opt.cand_ckpt = "__help__";
            return opt;
        }
        if (a == "--gpu") {
            opt.gpu_target = need();
        } else if (a == "--cand" || a == "--model") {
            opt.cand_ckpt = need();
        } else if (a == "--privq") {
            opt.privq_ckpt = need();
        } else if (a == "--privq-arch") {
            opt.privq_arch = need();
        } else if (a == "--bnet") {
            opt.bnet_ckpt = need();
        } else if (a == "--fast") {
            opt.fast_ckpt = need();
        } else if (a == "--fast-arch") {
            opt.fast_arch = need();
        } else if (a == "--arch") {
            opt.arch = need();
        } else if (a == "--assets" || a == "--assets-dir") {
            opt.assets_dir = need();
        } else if (a == "--search-rung") {
            opt.search_rung = std::stoi(need());
        } else if (a == "--search-worlds") {
            opt.search_worlds = std::stoi(need());
        } else if (a == "--search-depth") {
            opt.search_depth = std::stoi(need());
        } else if (a == "--search-shortlist") {
            opt.search_shortlist = std::stoi(need());
        } else if (a == "--search-tau") {
            opt.search_tau = std::stof(need());
        } else if (a == "--search-oorasu-tau") {
            opt.search_oorasu_tau = std::stof(need());
        } else if (a == "--search-voi-skip") {
            opt.search_voi_skip = std::stof(need());
        } else if (a == "--search-ataraxos-core") {
            apply_ataraxos_core_to_options(opt);
        } else if (a == "--search-kyoku-end") {
            opt.search_kyoku_end = true;
        } else if (a == "--search-sparta-guard") {
            opt.search_sparta_guard = true;
        } else if (a == "--search-sparta-z") {
            opt.search_sparta_z = std::stof(need());
        } else if (a == "--override-log") {
            opt.override_log_path = need();
        } else if (a == "--uma-lambda") {
            opt.uma_lambda = std::stof(need());
        } else if (a == "--utility-mode") {
            opt.utility_mode = v72_utility_mode_from_name(need());
        } else if (a == "--rules") {
            const std::string& rv = need();
            if (rv == "tenhou" || rv == "tenhou_houou") {
                opt.rules = mahcu::RuleConfig::tenhou_houou();
            } else if (rv == "majsoul" || rv == "majsoul_throne") {
                opt.rules = mahcu::RuleConfig::majsoul_throne();
            } else if (rv == "mleague") {
                opt.rules = mahcu::RuleConfig::mleague();
            } else {
                throw std::invalid_argument("mjai-serve-v72: unknown --rules preset " + rv);
            }
        } else if (a == "--dist-q-rank4") {
            opt.dist_q_rank4 = true;
        } else if (a == "--privq-fact-a" || a == "--privq-factorization-a") {
            opt.privq_factorization_a = true;
            opt.privq_fact_a_explicit = true;
        } else if (a == "--no-privq-fact-a" || a == "--no-privq-factorization-a") {
            opt.privq_factorization_a = false;
            opt.privq_fact_a_explicit = true;
        } else if (a == "--agari-certified") {
            opt.agari_certified = true;
        } else if (a == "--no-agari-certified") {
            opt.agari_certified = false;
        } else if (a == "--search-bayes-reweight") {
            opt.search_bayes_reweight = true;
        } else if (a == "--search-bayes-ess-floor") {
            opt.search_bayes_ess_floor = std::stof(need());
        } else if (a == "--search-bayes-eps-opp") {
            opt.search_bayes_eps_opp = std::stof(need());
        } else if (a == "--search-bayes-max-events") {
            opt.search_bayes_max_events = std::stoi(need());
        } else if (a == "--bank-aware") {
            opt.bank_aware = true;
        } else if (a == "--screen-worlds") {
            opt.screen_worlds = std::stoi(need());
        } else if (a == "--confirm-worlds") {
            opt.confirm_worlds = std::stoi(need());
        } else if (a == "--policy-portfolio") {
            opt.policy_portfolio = true;
        } else if (a == "--ponder-draws") {
            opt.ponder_max_draws = std::stoi(need());
        } else if (a == "--seed") {
            opt.seed = std::stoull(need());
        } else {
            throw std::invalid_argument("mjai-serve-v72: unknown option " + a);
        }
    }
    if (opt.cand_ckpt.empty()) {
        throw std::invalid_argument("mjai-serve-v72 requires --cand <v72.safetensors>");
    }
    return opt;
}

}  // namespace hydra3::v72::mjai_v72_detail
