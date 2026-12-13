#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_ddp.hpp"
#include "hydra3/v72/v72_distill.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"

namespace hydra3::v72 {

namespace {

void print_distill_usage() {
    std::puts(
        "Usage: hydra3 distill-v72 --gpu <rtx5070|rtxpro6000|gh200|h100> "
        "--teacher <ckpt.safetensors> [options]\n"
        "  --gpu <target>            REQUIRED exact GPU target (rtx5070|rtxpro6000|gh200|h100)\n"
        "  --teacher-type <v71|v72>  Teacher model type (default: v71)\n"
        "  --teacher-arch <14m|18m|21m|27m|54m|fast12m> Teacher preset when --teacher-type v72\n"
        "  --out-dir <dir>           Output dir (default: v7/v7.2/runs/stage1_distill_dev)\n"
        "  --assets-dir <dir>        MahCu tables dir (default: mahcu/assets)\n"
        "  --resume <ckpt>           Resume v7.2 safetensors checkpoint\n"
        "  --arch <14m|mvp|18m|21m|27m|54m|fast12m|privq|privq14m> Model preset (default: 54m)\n"
        "  --steps <N>               Optimizer steps (default: 1000)\n"
        "  --games <B>               Parallel GPU games per microbatch (default: 256)\n"
        "  --grad-accum <K>          Microbatches per optimizer step (default: 4)\n"
        "  --rollout-stride <S>      Env steps per microbatch (default: 2)\n"
        "  --warmup-ticks <N>        Initial teacher rollout ticks (default: 16)\n"
        "  --reset-every-ticks <N>   Cohort reset cadence in ticks (default: 96)\n"
        "  --distill-temp <T>        Soft-KL temperature (default: 1.5)\n"
        "  --rollout-temp <T>        Teacher rollout sampling temperature (default: 0.85)\n"
        "  --lr-muon <F>             Muon peak LR (default: 1.5e-3)\n"
        "  --lr-adamw <F>            AdamW peak LR (default: 4.0e-4)\n"
        "  --warmup-steps <N>        Linear warmup steps (default: 50)\n"
        "  --log-every <N>           Log cadence (default: 10)\n"
        "  --save-every <N>          Checkpoint cadence (default: 200)\n"
        "  --gpus <W>                Number of GPUs for NCCL DDP (default: 1)\n"
        "  --seed <U64>              RNG seed (default: 72001)\n"
        "  --teacher-fp32            Run teacher in FP32 instead of Bf16Sr\n"
        "  --fp32-ns                 Use FP32 Newton-Schulz in Muon instead of BF16\n"
        "  --no-event-gru            Disable Event-GRU (Gate 0A ablation)\n"
        "  --no-graph-bias           Disable 16-edge tile-graph bias (Gate 0B ablation)\n"
        "  --no-attn-res             Disable Block AttnRes (Gate 0C ablation)"
    );
}

}  // namespace

int cmd_distill_v72(const std::vector<std::string>& args) {
    V72DistillConfig cfg{};
    std::string gpu_target;
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need = [&] -> const std::string& {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument("distill-v72: missing value for " + a);
            }
            return args[++i];
        };
        if (a == "-h" || a == "--help") {
            print_distill_usage();
            return 0;
        }
        if (a == "--gpu") {
            gpu_target = need();
        } else if (a == "--teacher") {
            cfg.teacher_ckpt = need();
        } else if (a == "--teacher-type") {
            cfg.teacher_type = need();
        } else if (a == "--teacher-arch") {
            cfg.teacher_arch = need();
        } else if (a == "--out-dir") {
            cfg.out_dir = need();
        } else if (a == "--assets-dir") {
            cfg.assets_dir = need();
        } else if (a == "--resume") {
            cfg.resume_ckpt = need();
        } else if (a == "--arch") {
            cfg.arch = need();
        } else if (a == "--steps") {
            cfg.steps = std::stoi(need());
        } else if (a == "--games") {
            cfg.games = std::stoi(need());
        } else if (a == "--grad-accum") {
            cfg.grad_accum = std::stoi(need());
        } else if (a == "--rollout-stride") {
            cfg.rollout_stride = std::stoi(need());
        } else if (a == "--warmup-ticks") {
            cfg.warmup_ticks = std::stoi(need());
        } else if (a == "--reset-every-ticks") {
            cfg.reset_every_ticks = std::stoi(need());
        } else if (a == "--distill-temp") {
            cfg.distill_temp = std::stof(need());
        } else if (a == "--rollout-temp") {
            cfg.rollout_temp = std::stof(need());
        } else if (a == "--lr-muon") {
            cfg.lr_muon = std::stof(need());
        } else if (a == "--lr-adamw") {
            cfg.lr_adamw = std::stof(need());
        } else if (a == "--warmup-steps") {
            cfg.warmup_steps = std::stoi(need());
        } else if (a == "--log-every") {
            cfg.log_every = std::stoi(need());
        } else if (a == "--save-every") {
            cfg.save_every = std::stoi(need());
        } else if (a == "--gpus") {
            cfg.gpus = std::stoi(need());
        } else if (a == "--seed") {
            cfg.seed = std::stoull(need());
        } else if (a == "--teacher-fp32") {
            cfg.teacher_fp32 = true;
        } else if (a == "--fp32-ns") {
            cfg.bf16_ns = false;
        } else if (a == "--no-event-gru") {
            cfg.enable_event_gru = false;
        } else if (a == "--no-graph-bias") {
            cfg.enable_graph_bias = false;
        } else if (a == "--no-attn-res") {
            cfg.enable_attn_res = false;
        } else {
            throw std::invalid_argument("distill-v72: unknown option " + a);
        }
    }
    v72_select_gpu_target_by_name(gpu_target);
    const auto s =
        (cfg.gpus > 1) ? run_v72_stage1_distill_ddp(cfg, false) : run_v72_stage1_distill(cfg);
    std::println(
        "[distill-v72 DONE] steps={} states={} kl={:.4f}->{:.4f} agree={:.3f}->{:.3f} {:.0f} st/s",
        s.steps_done,
        s.total_states,
        s.first_kl,
        s.last_kl,
        s.first_agree,
        s.last_agree,
        s.states_per_sec
    );
    return 0;
}

}  // namespace hydra3::v72
