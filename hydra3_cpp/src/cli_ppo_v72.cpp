#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_ppo_v72_internal.hpp"
#include "hydra3/v72/v72_ddp.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_rl.hpp"

namespace hydra3::v72 {

int cmd_ppo_v72(const std::vector<std::string>& args) {
    using namespace cli_ppo_v72_detail;
    V72RlConfig cfg{};
    std::string gpu_target;
    bool saw_regret_blend = false;
    bool saw_fork_max_count = false;
    bool saw_fork_audit_prob = false;
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "-h" || a == "--help") {
            print_ppo_v72_usage();
            return 0;
        }
        if (a == "--gpu") {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument("ppo-v72: missing value for --gpu");
            }
            gpu_target = args[++i];
            continue;
        }
        if (a == "--regret-dr-blend") {
            saw_regret_blend = true;
        } else if (a == "--fork-max-count") {
            saw_fork_max_count = true;
        } else if (a == "--fork-audit-prob") {
            saw_fork_audit_prob = true;
        }
        if (!parse_ppo_core_opt(a, args, i, cfg) && !parse_ppo_frontier_opt(a, args, i, cfg) &&
            !parse_ppo_vr_opt(a, args, i, cfg) && !parse_ppo_v73_opt(a, args, i, cfg) &&
            !parse_ppo_wave4_opt(a, args, i, cfg)) {
            throw std::invalid_argument("ppo-v72: unknown option " + a);
        }
    }
    if (cfg.regret_use_for_dr && !saw_regret_blend && cfg.regret_dr_blend <= 0.0F) {
        cfg.regret_dr_blend = 1.0F;
    }
    if (saw_fork_max_count && cfg.fork_max_count > 0 && !saw_fork_audit_prob &&
        cfg.fork_audit_prob <= 0.0F) {
        cfg.fork_audit_prob = 0.004F;
        std::println(
            stderr,
            "[ppo-v72] --fork-max-count={} specified without --fork-audit-prob; "
            "defaulting fork_audit_prob={:.4f}",
            cfg.fork_max_count,
            cfg.fork_audit_prob
        );
    }
    v72_select_gpu_target_by_name(gpu_target);
    const auto s = (cfg.bench_grad_snr > 0)
        ? run_v72_stage2a_ppo(cfg)
        : ((cfg.gpus > 1) ? run_v72_stage2a_ppo_ddp(cfg, false) : run_v72_stage2a_ppo(cfg));
    if (cfg.bench_grad_snr > 0) {
        return 0;
    }
    std::println(
        "[ppo-v72 DONE] gens={} decs={} max_ep0_kl={:.2e} kl_ema={:.4f} kl_bc={:.4f} ent={:.3f} "
        "q_mse={:.4f} {:.0f} dec/s",
        s.gens_done,
        s.total_decisions,
        s.max_ep0_init_kl,
        s.last_kl_ema,
        s.last_kl_bc,
        s.last_entropy,
        s.last_q_mse,
        s.decisions_per_sec
    );
    return 0;
}

}  // namespace hydra3::v72
