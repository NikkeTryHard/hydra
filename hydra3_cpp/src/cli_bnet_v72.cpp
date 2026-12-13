#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_bnet_trainer.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"

namespace hydra3::v72 {
namespace {

void print_bnet_v72_usage() {
    std::puts(
        "Usage: hydra3 bnet-v72 --gpu <rtx5070|rtxpro6000|gh200|h100> "
        "--actor <v72.safetensors|__synthetic__> [options]\n"
        "  --gpu <target>              REQUIRED exact GPU target (rtx5070|rtxpro6000|gh200|h100)\n"
        "  --resume <bnet.safetensors> Resume B-Net checkpoint\n"
        "  --assets-dir <dir>          MahCu lookup tables dir (default: mahcu/assets)\n"
        "  --out-dir <dir>             Output checkpoint & metrics dir\n"
        "  --arch <14m|mvp|18m|21m|27m|54m|fast12m> Frozen Actor arch (default: 54m)\n"
        "  --games <B>                 Parallel GPU games / batch size (default: 256)\n"
        "  --steps <S>                 Optimizer steps (default: 2000)\n"
        "  --warmup-ticks <W>          Initial rollout ticks (default: 8)\n"
        "  --rollout-stride <K>        Turns stepped per train batch (default: 2)\n"
        "  --rollout-temp <T>          Actor rollout temp (default: 1.0)\n"
        "  --ood-eps <E>               Ataraxos OOD uniform-legal prob (default: 0.12)\n"
        "  --cond-dropout <P>          Detached enc_final dropout (default: 0.20)\n"
        "  --lr <F>                    Peak AdamW LR (default: 4e-4)\n"
        "  --warmup-steps <W>          LR warmup steps (default: 100)\n"
        "  --log-every <N>             Log interval (default: 25)\n"
        "  --save-every <N>            Save interval (default: 500)\n"
        "  --seed <U64>                RNG seed (default: 72400)"
    );
}

}  // namespace

int cmd_bnet_v72(const std::vector<std::string>& args) {
    V72BNetTrainConfig cfg{};
    std::string gpu_target;
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need = [&] -> const std::string& {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument("bnet-v72: missing value for " + a);
            }
            return args[++i];
        };
        if (a == "-h" || a == "--help") {
            print_bnet_v72_usage();
            return 0;
        }
        if (a == "--gpu") {
            gpu_target = need();
        } else if (a == "--actor") {
            cfg.actor_ckpt = need();
        } else if (a == "--resume") {
            cfg.resume_bnet = need();
        } else if (a == "--assets-dir") {
            cfg.assets_dir = need();
        } else if (a == "--out-dir") {
            cfg.out_dir = need();
        } else if (a == "--arch") {
            cfg.arch = need();
        } else if (a == "--games") {
            cfg.games = std::stoi(need());
        } else if (a == "--steps") {
            cfg.steps = std::stoi(need());
        } else if (a == "--warmup-ticks") {
            cfg.warmup_ticks = std::stoi(need());
        } else if (a == "--rollout-stride") {
            cfg.rollout_stride = std::stoi(need());
        } else if (a == "--rollout-temp") {
            cfg.rollout_temp = std::stof(need());
        } else if (a == "--ood-eps") {
            cfg.ood_eps = std::stof(need());
        } else if (a == "--cond-dropout") {
            cfg.cond_dropout = std::stof(need());
        } else if (a == "--lr") {
            cfg.lr = std::stof(need());
        } else if (a == "--warmup-steps") {
            cfg.warmup_steps = std::stoi(need());
        } else if (a == "--log-every") {
            cfg.log_every = std::stoi(need());
        } else if (a == "--save-every") {
            cfg.save_every = std::stoi(need());
        } else if (a == "--seed") {
            cfg.seed = std::stoull(need());
        } else {
            throw std::invalid_argument("bnet-v72: unknown option " + a);
        }
    }
    v72_select_gpu_target_by_name(gpu_target);
    const auto s = run_v72_bnet_train(cfg);
    std::println(
        "[bnet-v72 DONE] steps={} states={} nll={:.4f}->{:.4f} {:.0f} st/s",
        s.steps_done,
        s.total_states,
        s.first_nll,
        s.last_nll,
        s.states_per_sec
    );
    return 0;
}

}  // namespace hydra3::v72
