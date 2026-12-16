#include "cli_common.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"

namespace hydra3::cli {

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
        "  init       <out.safetensors> [--v71] [--scorer edit|plain] [--width 128] [--depth 4]\n"
        "             [--heads 4] [--ff 384] [--critic-classes 1|4] [--gated-attn] [--attn-res]\n"
        "             [--v7] [--belief-rank 64] [--priv-critic] [--no-belief-heads] [--seed 1]\n"
        "  ppo        <init.safetensors> <out.safetensors> [--games 1024] [--generations 1]\n"
        "             [--epochs 1] [--minibatch 1024] [--grad-accum 1] [--lr 3e-4] [--min-lr 0]\n"
        "             [--warmup-steps 0] [--total-steps 0] [--beta2 0.999] [--weight-decay 1e-2]\n"
        "             [--enc-lr-scale 1.0] [--anchor-wd 0] [--critic-detach-enc]\n"
        "             [--max-grad-norm 1.0] [--ppo-clip 0.2] [--value-coef 0.5]\n"
        "             [--entropy-coef 0.01] [--lambda 12.0] [--crn-group 1|4]\n"
        "             [--gae-lambda 1.0] [--gamma 1.0] [--adv-norm] [--easyppo-norm]\n"
        "             [--actor-keep-frac 1.0] [--critic-warmup-gens 0] [--critic-warmup-lr 0]\n"
        "             [--anchor-ckpt p] [--kl-coef 0] [--kl-min-coef 0] [--kl-loss-coef 0]\n"
        "             [--kl-loss-min-coef 0] [--kl-loss-mode reverse|forward|symmetric]\n"
        "             [--league-dir d] [--league-frac 0] [--league-anchor-prob 0.30]\n"
        "             [--snapshot-every 0] [--league-rotate-every 1] [--opp-greedy]\n"
        "             [--league-opp-fp8] [--dinkelbach-adaptive] [--lambda-min 9]\n"
        "             [--lambda-max 14] [--lambda-ema 0.1] [--chord-bc-dir d]\n"
        "             [--chord-manifest path] [--chord-dirs csv] [--chord-tenhou-00a9-only]\n"
        "             [--chord-workers 4] [--chord-coef 0] [--chord-min-coef 0]\n"
        "             [--chord-value-coef 0.5] [--chord-decisions 8192] [--chord-no-parabolic]\n"
        "             [--save-every 1] [--reset-opt] [--best-out p] [--eval-every 0]\n"
        "             [--eval-blocks 64] [--eval-cohort 64] [--eval-at-start]\n"
        "             [--eval-seed-val 0] [--eval-audit-blocks 0] [--eval-prev-best p]\n"
        "             [--eval-ladder csv] [--val-bc-dir d] [--val-bc-manifest path]\n"
        "             [--val-bc-dirs csv] [--val-bc-tenhou-00a9-only] [--val-bc-every 0]\n"
        "             [--val-bc-decisions 65536] [--val-bc-workers 8]\n"
        "             [--run-id id] [--phase-idx 0]\n"
        "             [--precision fp32|tf32|bf16_sr|bf16|fp8] [--seed 1]\n"
        "             [--tables mahcu/assets] [--record out.h3corp] [--telemetry] [-v]\n"
        "  bc         <source.h3corp|mjai_dir> <init.safetensors> <out.safetensors>\n"
        "             [--epochs 1] [--minibatch 1024] [--grad-accum 1] [--lr 3e-4] [--min-lr 0]\n"
        "             [--warmup-steps 0] [--total-steps 0] [--precision bf16|fp8] [--seed 1]\n"
        "             [--chunk-decisions 65536] [--workers 0] [--start-game 0]\n"
        "             [--start-decision 0] [--resume] [--reset-best] [--eval-at-start]\n"
        "             [--val-games 0] [--val-decisions 0] [--eval-every-chunks 0]\n"
        "             [--save-every-chunks 0] [--snapshot-dir d] [--snapshot-every-chunks 0]\n"
        "             [--max-chunks 0] [--best-out p] [--manifest path] [--dirs csv]\n"
        "             [--val-dirs csv] [--tenhou-00a9-only] [--value-coef 0.5]\n"
        "             [--telemetry] [-v]\n"
        "  eval       <cand.safetensors> <opp.safetensors> [--blocks 4] [--cohort 64]\n"
        "             [--seed 1] [--tables mahcu/assets]\n"
        "  bench      [--games 1024] [--generations 2] [--epochs 1] [--minibatch 1024]\n"
        "             [--scorer edit|plain] [--width 128] [--depth 4] [--heads 4] [--ff 384]\n"
        "             [--critic-classes 1|4] [--gated-attn] [--attn-res] [--v7]\n"
        "             [--precision bf16|fp8] [--seed 1] [--tables mahcu/assets]\n"
        "  mjai-serve --cand <ckpt.safetensors> [--precision fp32|bf16] [--seed 1]\n"
        "  distill-v72 --gpu <rtx5070|rtxpro6000|gh200|h100> [options] (use --help)\n"
        "  ppo-v72    --gpu <rtx5070|rtxpro6000|gh200|h100> [options] (use --help)\n"
        "  eval-v72   --gpu <rtx5070|rtxpro6000|gh200|h100> --cand <ckpt> --opp <ckpt> [options]\n"
        "  bnet-v72   --gpu <rtx5070|rtxpro6000|gh200|h100> [options] (use --help)\n"
        "  mjai-serve-v72 --gpu <rtx5070|rtxpro6000|gh200|h100> --cand <ckpt> [options]\n"
        "  version    Print build provenance JSON (alias: --version)\n"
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

}  // namespace hydra3::cli
