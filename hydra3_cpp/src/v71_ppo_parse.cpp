#include <algorithm>
#include <array>
#include <charconv>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/phase5.hpp"
#include "hydra3/v71/rl.hpp"
#include "v71_ppo_internal.hpp"

namespace hydra3::v71 {

namespace {

using O = V71PpoOptions;
using Path = std::filesystem::path;
using cli::json_escape;

struct PathOptSpec {
    std::string_view flag;
    Path O::* member = nullptr;
    std::string_view json_key;
};

struct IntOptSpec {
    std::string_view flag;
    int O::* member = nullptr;
    std::string_view json_key;
};

struct FloatOptSpec {
    std::string_view flag;
    float O::* member = nullptr;
    std::string_view json_key;
};

struct BoolOptSpec {
    std::string_view flag;
    bool O::* member = nullptr;
    bool value = false;
    std::string_view json_key;
};

constexpr std::array<PathOptSpec, 13U> kPathOpts{{
    {"--init", &O::init_path, ""},
    {"--out", &O::out_path, "out"},
    {"--best-out", &O::best_out, "best_out"},
    {"--anchor", &O::anchor_ckpt, ""},
    {"--anchor-ckpt", &O::anchor_ckpt, ""},
    {"--eval-ref", &O::eval_ref_ckpt, "eval_ref"},
    {"--grp", &O::grp_path, "grp"},
    {"--league-dir", &O::league_dir, "league_dir"},
    {"--opponent-weights-json", &O::opponent_weights_json, "opponent_weights_json"},
    {"--chord-bc-dir", &O::chord_bc_dir, "chord_bc_dir"},
    {"--chord-manifest", &O::chord_manifest, "chord_manifest"},
    {"--val-bc-dir", &O::val_bc_dir, "val_bc_dir"},
    {"--val-bc-manifest", &O::val_bc_manifest, "val_bc_manifest"},
}};

constexpr std::array<IntOptSpec, 27U> kIntOpts{{
    {"--gpus", &O::num_gpus, "num_gpus"},
    {"--games", &O::games, "games"},
    {"--generations", &O::generations, "generations"},
    {"--epochs", &O::epochs, "epochs"},
    {"--minibatch", &O::minibatch, "minibatch"},
    {"--grad-accum", &O::grad_accum, "grad_accum"},
    {"--warmup-steps", &O::warmup_steps, "warmup_steps"},
    {"--crn-group", &O::crn_group, "crn_group"},
    {"--critic-warmup", &O::critic_warmup_gens, "critic_warmup"},
    {"--league-sub-cohorts", &O::league_sub_cohorts, "league_sub_cohorts"},
    {"--grp-refresh-every", &O::grp_refresh_every, "grp_refresh_every"},
    {"--snapshot-every", &O::snapshot_every, "snapshot_every"},
    {"--save-every", &O::save_every, "save_every"},
    {"--eval-every", &O::eval_every, "eval_every"},
    {"--eval-tier1-blocks", &O::eval_tier1_blocks, "eval_tier1_blocks"},
    {"--eval-tier2-blocks", &O::eval_tier2_blocks, "eval_tier2_blocks"},
    {"--eval-tier2-every", &O::eval_tier2_every, "eval_tier2_every"},
    {"--eval-cohort-blocks", &O::eval_cohort_blocks, "eval_cohort_blocks"},
    {"--val-bc-every", &O::val_bc_every, "val_bc_every"},
    {"--critic-replay-gens", &O::critic_replay_gens, "critic_replay_gens"},
    {"--critic-steps", &O::critic_steps_per_gen, "critic_steps"},
    {"--phase-a-gens", &O::phase_a_gens, "phase_a_gens"},
    {"--phase-b-gens", &O::phase_b_gens, "phase_b_gens"},
    {"--vrpo-rank", &O::vrpo_rank, "vrpo_rank"},
    {"--vrpo-warmup-gens", &O::vrpo_warmup_gens, "vrpo_warmup_gens"},
    {"--vrpo-steps", &O::vrpo_steps_per_gen, "vrpo_steps"},
    {"--league-rescan-every", &O::league_rescan_every, "league_rescan_every"},
}};

constexpr std::array<FloatOptSpec, 46U> kFloatOpts{{
    {"--lr", &O::lr, "lr"},
    {"--min-lr", &O::min_lr, "min_lr"},
    {"--enc-lr-scale", &O::enc_lr_scale, "enc_lr_scale"},
    {"--critic-lr-scale", &O::critic_lr_scale, "critic_lr_scale"},
    {"--critic-lr", &O::critic_lr, "critic_lr"},
    {"--critic-min-lr", &O::critic_min_lr, "critic_min_lr"},
    {"--critic-beta2", &O::critic_beta2, "critic_beta2"},
    {"--critic-wd", &O::critic_wd, "critic_wd"},
    {"--critic-ema-decay", &O::critic_ema_decay, "critic_ema_decay"},
    {"--w-hl21", &O::w_hl21, "w_hl21"},
    {"--beta1", &O::beta1, "beta1"},
    {"--beta2", &O::beta2, "beta2"},
    {"--wd", &O::weight_decay, "wd"},
    {"--max-grad-norm", &O::max_grad_norm, "max_grad_norm"},
    {"--temp", &O::temperature, "temp"},
    {"--clip-lo", &O::clip_lo, "clip_lo"},
    {"--clip-hi", &O::clip_hi, "clip_hi"},
    {"--dual-clip", &O::dual_clip, "dual_clip"},
    {"--gamma", &O::gamma, "gamma"},
    {"--gae-lambda", &O::gae_lambda, "gae_lambda"},
    {"--lambda-p1", &O::ppo_lambda_p1, "lambda_p1"},
    {"--lambda-p2", &O::ppo_lambda_p2, "lambda_p2"},
    {"--lambda-p3", &O::ppo_lambda_p3, "lambda_p3"},
    {"--grp-blend", &O::grp_blend, "grp_blend"},
    {"--w-b1", &O::w_b1_rl, "w_b1"},
    {"--lambda-lg-p3", &O::ppo_lambda_lg_p3, "lambda_lg_p3"},
    {"--league-frac", &O::league_frac, "league_frac"},
    {"--kl-bc", &O::kl_bc_coef, "kl_bc"},
    {"--kl-ema", &O::kl_ema_coef, "kl_ema"},
    {"--ema-decay", &O::ema_decay, "ema_decay"},
    {"--ent-disc", &O::ent_disc_coef, "ent_disc"},
    {"--ent-call", &O::ent_call_coef, "ent_call"},
    {"--ent-kan", &O::ent_kan_coef, "ent_kan"},
    {"--w-b2a", &O::w_b2a_rl, "w_b2a"},
    {"--w-b2b", &O::w_b2b_rl, "w_b2b"},
    {"--ent-riichi", &O::ent_riichi_coef, "ent_riichi"},
    {"--value-coef", &O::value_coef, "value_coef"},
    {"--chord-coef", &O::chord_coef, "chord_coef"},
    {"--vrpo-blend", &O::vrpo_blend, "vrpo_blend"},
    {"--vrpo-lr", &O::vrpo_lr, "vrpo_lr"},
    {"--vrpo-huber-delta", &O::vrpo_huber_delta, "vrpo_huber_delta"},
    {"--style-call-bonus", &O::style_call_bonus, "style_call_bonus"},
    {"--style-riichi-bonus", &O::style_riichi_bonus, "style_riichi_bonus"},
    {"--style-opp-riichi-call-pen", &O::style_opp_riichi_call_penalty, "style_opp_riichi_call_pen"},
    {"--style-deal-in-pen", &O::style_deal_in_penalty, "style_deal_in_pen"},
    {"--style-clip", &O::style_clip_abs, "style_clip"},
}};

constexpr std::array<BoolOptSpec, 15U> kBoolOpts{{
    {"--cispo", &O::use_cispo, true, "use_cispo"},
    {"--reset-opt", &O::reset_opt, true, "reset_opt"},
    {"--eval-at-start", &O::eval_at_start, true, "eval_at_start"},
    {"--telemetry", &O::telemetry, true, "telemetry"},
    {"--adaptive-entropy", &O::adaptive_entropy, true, "adaptive_entropy"},
    {"--drop-small-tail", &O::drop_small_tail, true, "drop_small_tail"},
    {"--no-priv-critic", &O::enable_priv_critic, false, ""},
    {"--no-telemetry", &O::telemetry, false, ""},
    {"--no-adaptive-entropy", &O::adaptive_entropy, false, ""},
    {"--no-drop-small-tail", &O::drop_small_tail, false, ""},
    {"--vrpo", &O::enable_vrpo, true, "enable_vrpo"},
    {"--vrpo-use-huber", &O::vrpo_use_huber, true, "vrpo_use_huber"},
    {"--no-lambda-sp-cap", &O::no_lambda_sp_cap, true, "no_lambda_sp_cap"},
    {"--league-readonly", &O::league_readonly, true, "league_readonly"},
    {"--pfsp-no-anchor-slot", &O::pfsp_no_anchor_slot, true, "pfsp_no_anchor_slot"},
}};

volatile std::sig_atomic_t& ppo_stop_signal_slot() noexcept {
    static volatile std::sig_atomic_t slot = 0;
    return slot;
}

extern "C" void handle_v71_ppo_signal(int sig) noexcept {
    volatile std::sig_atomic_t& slot = ppo_stop_signal_slot();
    if (slot == 0) {
        slot = sig;
    }
}

template <class... Ts>
void jf(const char* k, double v, Ts... r) {
    std::print(R"(,"{}":{:.6f})", k, v);
    if constexpr (sizeof...(r) > 0U) {
        jf(r...);
    }
}

[[nodiscard]] std::string_view req(
    const std::vector<std::string>& args,
    std::size_t& idx,
    std::string_view flag
) {
    if (idx + 1U >= args.size()) {
        throw std::invalid_argument("missing " + std::string(flag));
    }
    return args[++idx];
}

template <typename T>
[[nodiscard]] T parse_num(std::string_view s, std::string_view flag) {
    T val{};
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (s.empty() || ec != std::errc{} || ptr != s.data() + s.size()) {
        throw std::invalid_argument("invalid number for " + std::string(flag));
    }
    return val;
}

[[nodiscard]] bool match_table_opt(const std::vector<std::string>& args, std::size_t& idx, O& o) {
    const std::string_view fl = args[idx];
    if (!fl.starts_with("--")) {
        return false;
    }
    for (const auto& s : kPathOpts) {
        if (s.flag == fl) {
            o.*s.member = Path(req(args, idx, fl));
            return true;
        }
    }
    for (const auto& s : kIntOpts) {
        if (s.flag == fl) {
            o.*s.member = parse_num<int>(req(args, idx, fl), fl);
            return true;
        }
    }
    for (const auto& s : kFloatOpts) {
        if (s.flag == fl) {
            o.*s.member = parse_num<float>(req(args, idx, fl), fl);
            return true;
        }
    }
    for (const auto& s : kBoolOpts) {
        if (s.flag == fl) {
            o.*s.member = s.value;
            return true;
        }
    }
    return false;
}

}  // namespace

namespace ppo_detail {

void emit_ppo_start_json(
    const V71PpoOptions& opt,
    const V71CheckpointMeta& meta,
    std::size_t num_params,
    double score3_w_norm_init,
    std::uint64_t start_gen,
    std::uint64_t start_opt_step
) {
    const V71PpoOptions& o = opt;
    const V71CheckpointMeta& m = meta;
    const BuildInfo& bi = get_build_info();
    const char* onm = (o.optimizer == OptimizerKind::MuonClipPion) ? "muon" : "adamw";
    const char* ep = precision_mode_name(o.eval_precision);
    const char* gsha = (bi.git_sha != nullptr) ? bi.git_sha : "unknown";
    const int ccap = std::max(compute_safe_cand_cap(std::min(o.minibatch, 256)), o.minibatch * 20);
    std::print(R"({{"event":"ppo_start","arch":"v7.1","git_dirty":{})", bi.git_dirty);
    std::print(R"(,"git_sha":{},"precision":"{}")", json_escape(gsha), m.precision);
    std::print(R"(,"optimizer":"{}","binary_sha256":"{}")", onm, compute_self_binary_sha256());
    std::print(R"(,"init_ckpt":{},"phase_idx":{})", json_escape(m.parent_ckpt_path), o.phase_idx);
    std::print(R"(,"init_ckpt_sha256":"{}","eval_precision":"{}")", m.parent_ckpt_sha256, ep);
    std::print(R"(,"anchor_ckpt_sha256":"{}","param_count":{})", m.anchor_ckpt_sha256, num_params);
    std::print(
        R"(,"seed":{},"start_gen":{},"start_opt_step":{})",
        o.seed,
        start_gen,
        start_opt_step
    );
    std::print(
        R"(,"priv_critic":{},"score3_w_norm_init":{:.6f})",
        o.enable_priv_critic,
        score3_w_norm_init
    );
    for (const auto& s : kPathOpts) {
        if (!s.json_key.empty()) {
            std::print(R"(,"{}":{})", s.json_key, json_escape((o.*s.member).string()));
        }
    }
    for (const auto& s : kIntOpts) {
        std::print(R"(,"{}":{})", s.json_key, o.*s.member);
    }
    for (const auto& s : kFloatOpts) {
        std::print(R"(,"{}":{:.6f})", s.json_key, double{o.*s.member});
    }
    for (const auto& s : kBoolOpts) {
        if (!s.json_key.empty()) {
            std::print(R"(,"{}":{})", s.json_key, o.*s.member);
        }
    }
    std::print(
        R"(,"total_generations":{},"val_bc_dirs":{},"crn_round_wall_key":{},"cand_cap":{})",
        o.total_generations,
        json_escape(o.val_bc_dirs_csv),
        o.crn_group > 1,
        ccap
    );
    if (!o.exploiter_role.empty()) {
        std::print(R"(,"exploiter_role":{})", json_escape(o.exploiter_role));
    }
    std::println(R"(,"run_id":{},"raw_argv":{}}})", json_escape(o.run_id), m.cli_argv_json);
    (void)std::fflush(stdout);
}

void emit_ppo_gen_json(
    const V71PpoGenMetrics& m,
    const V71PpoWeightDiag& w,
    std::uint64_t done_gen,
    bool saved_ckpt
) {
    const std::uint64_t dg = done_gen;
    const bool sv = saved_ckpt;
    const auto dv = [](double a, double d) noexcept {
        return (d > 0.0) ? (a / d) : 0.0;
    };
    const auto& rl = m.rl_loss;
    const double aw = rl[kRlMetActiveWeight];
    const double ar = rl[kRlMetActorRows];
    const double cw = rl[kRlMetCriticWeight];
    const auto sd = static_cast<double>(m.updates);
    const auto bd = static_cast<double>(m.belief_mbs);

    std::print(R"({{"event":"ppo_gen","arch":"v7.1","generation":{},"updates":{})", dg, m.updates);
    std::print(R"(,"done_generations":{},"eff_lr":{:.8g},"saved_ckpt":{})", dg, m.eff_lr, sv);
    std::print(
        R"(,"lambda":{:.3f},"lambda_sp":{:.3f},"lambda_lg":{:.3f})",
        m.lambda_sp,
        m.lambda_sp,
        m.lambda_lg
    );
    std::print(R"(,"ep0_init_kl":{:.6e},"ep0_pre_opt_kl":{:.6e})", m.ep0_init_kl, m.ep0_init_kl);
    jf("policy_loss", dv(rl[kRlMetPolLoss], aw), "value_loss", dv(rl[kRlMetValLoss], cw));
    jf("exact_anchor_kl", dv(rl[kRlMetExactAnchorKl], aw));
    jf("anchor_kl_rev", dv(rl[kRlMetExactAnchorKl], aw));
    jf("anchor_kl_fwd", dv(rl[kRlMetAnchorKlFwd], aw));
    jf("anchor_kl_jsd", dv(rl[kRlMetAnchorKlJsd], aw), "adamw_l2_snr", m.adamw_l2_snr);
    jf("exact_ema_kl", dv(rl[kRlMetExactEmaKl], aw));
    jf("exact_anchor_kl_gt05", dv(rl[kRlMetExactAnchorKlGt05], ar));
    jf("grad_norm", m.grad_norm_last, "clip_fraction", dv(rl[kRlMetClipFrac], ar));
    jf("clip_hi_frac", dv(rl[kRlMetClipHiFrac], ar), "clip_lo_frac", dv(rl[kRlMetClipLoFrac], ar));
    jf("ent_disc", dv(rl[kRlMetEntDiscSum], rl[kRlMetEntDiscCnt]));
    jf("ent_call", dv(rl[kRlMetEntCallSum], rl[kRlMetEntCallCnt]));
    jf("ent_riichi", dv(rl[kRlMetEntRiiSum], rl[kRlMetEntRiiCnt]));
    jf("ent_kan", dv(rl[kRlMetEntKanSum], rl[kRlMetEntKanCnt]));
    jf("ent_alpha_disc", m.ent_alpha[0], "ent_alpha_call", m.ent_alpha[1]);
    jf("ent_alpha_riichi", m.ent_alpha[2]);
    jf("grad_clip_frac", dv(static_cast<double>(m.grad_clipped_steps), sd));
    jf("critic_ev", m.critic_ev, "critic_ev_east", m.critic_ev_east);
    jf("critic_ev_s4", m.critic_ev_s4, "critic_bias", m.critic_bias);
    jf("score_net_win_cos", w.score_net_win_cos);
    jf("crn_beta_sp1", m.crn_beta_sp, "crn_beta_lg1", m.crn_beta_lg);
    jf("crn_beta_sp", m.crn_beta_sp, "crn_beta_lg", m.crn_beta_lg, "ratio_min", m.ratio_min);
    jf("ratio_max", m.ratio_max, "grad_norm_max", m.grad_norm_max);
    jf("g1_min_head_std", m.g1_min_head_std, "elapsed_ms", m.elapsed_ms);
    jf("sp_critic_bias", m.sp_critic_bias, "lg_critic_bias", m.lg_critic_bias);
    jf("critic_ce_loss", m.critic_ce_loss, "b1_loss", dv(m.b1_loss_sum, bd));
    jf("b2a_loss", dv(m.b2a_loss_sum, bd), "b2b_loss", dv(m.b2b_loss_sum, bd));
    jf("enc_win_cos", w.enc_win_cos, "ent_alpha_kan", m.ent_alpha[3]);
    jf("score3_w_norm", w.score3_w_norm, "critic_hl_loss", m.critic_hl_loss);
    jf("grad_norm_mean", dv(m.grad_norm_sum, sd));
    jf("win_choice_prob", dv(rl[kRlMetWinProbSum], rl[kRlMetWinChoiceCnt]));
    jf("enc_l2_snr", w.enc_l2_snr);
    std::print(
        R"(,"g1_dead_heads":{},"nonfinite_skips":{},"sp_games":{})",
        m.g1_dead_heads,
        m.nonfinite_skips,
        m.sp_games
    );
    std::print(
        R"(,"cand_cap_overflow_dec":{},"cand_cap_max_cands":{})",
        m.cand_cap_overflow_dec,
        m.cand_cap_max_cands
    );
    std::print(R"(,"decisions":{},"lg_games":{})", m.decisions, m.lg_games);
    std::print(
        R"(,"opt_step":{},"archive_overflow":{},"grp_samples":{})",
        m.opt_step,
        m.archive_overflow,
        m.grp_samples
    );
    std::print(
        R"(,"critic_steps":{},"critic_skips":{},"pfsp_pool_size":{})",
        m.critic_steps,
        m.critic_skips,
        m.pfsp_pool_size
    );
    if (m.vrpo_enabled) {
        jf("vrpo_q_loss", m.vrpo_q_loss, "vrpo_q_grad_norm", m.vrpo_q_grad_norm);
        jf("vrpo_blend", m.vrpo_blend, "vrpo_adv_std", m.vrpo_adv_std);
        jf("vrpo_q_adv_mean", m.vrpo_q_adv_mean);
        std::print(R"(,"vrpo_q_steps":{})", m.vrpo_q_steps);
    }
    std::println(R"(,"critic_only":{}}})", m.critic_only);

    std::print(
        R"({{"event":"ppo_weight_diag","arch":"v7.1","generation":{},"done_generations":{},"opt_step":{})",
        dg,
        dg,
        m.opt_step
    );
    jf("enc_l2_snr", w.enc_l2_snr, "enc_win_cos", w.enc_win_cos, "enc_rel_drift", w.enc_rel_drift);
    jf("enc_win_step", w.enc_win_step, "score_net_win_cos", w.score_net_win_cos);
    jf("score3_w_norm", w.score3_w_norm, "ln_gamma_min", w.ln_gamma_min);
    jf("ln_gamma_max", w.ln_gamma_max, "attnres_q_max_abs", w.attnres_q_max_abs);
    jf("w2d_rms", w.w2d_rms, "w2d_max_rms", w.w2d_max_rms, "w2d_enc_l2", w.w2d_enc_l2);
    jf("w2d_scorer_l2", w.w2d_scorer_l2, "w2d_critic_l2", w.w2d_critic_l2);
    jf("w2d_belief_l2", w.w2d_belief_l2);
    std::println(R"(,"adamw_l2_snr":{:.6f}}})", m.adamw_l2_snr);
    (void)std::fflush(stdout);
}

void install_v71_ppo_signal_handlers() noexcept {
    struct sigaction sa{};
    sa.sa_handler = &handle_v71_ppo_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    (void)sigaction(SIGTERM, &sa, nullptr);
    (void)sigaction(SIGINT, &sa, nullptr);
    (void)sigaction(SIGUSR1, &sa, nullptr);
}

void reset_v71_ppo_stop_flag() noexcept {
    ppo_stop_signal_slot() = 0;
}

bool v71_ppo_stop_requested() noexcept {
    return ppo_stop_signal_slot() != 0;
}

int v71_ppo_stop_signal() noexcept {
    return static_cast<int>(ppo_stop_signal_slot());
}

void emit_ppo_done_json(
    std::uint64_t done_gen,
    std::uint64_t opt_step,
    std::string_view reason,
    int signal_num
) {
    std::println(
        R"({{"event":"ppo_done","arch":"v7.1","generation":{},"done_generations":{},"opt_step":{},"reason":{},"signal":{}}})",
        done_gen,
        done_gen,
        opt_step,
        json_escape(reason),
        signal_num
    );
    (void)std::fflush(stdout);
}

}  // namespace ppo_detail

bool should_dispatch_v71_ppo(const std::vector<std::string>& args) {
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--v71" || a == "--arch=v7.1" ||
            (a == "--arch" && i + 1U < args.size() && args[i + 1U] == "v7.1") ||
            (a == "--init" && i + 1U < args.size() && is_v71_checkpoint(args[i + 1U])) ||
            (!a.starts_with('-') && is_v71_checkpoint(a))) {
            return true;
        }
    }
    return false;
}

V71PpoOptions parse_v71_ppo_options(const std::vector<std::string>& args) {
    V71PpoOptions o{};
    o.raw_argv = args;
    std::array<bool, 5U> style_override{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--arch") {
            const auto val = req(args, i, a);
            if (val != "v7.1") {
                throw std::invalid_argument(
                    "unsupported --arch for v7.1 ppo (expected v7.1): " + std::string(val)
                );
            }
            continue;
        }
        if (a == "--style-call-bonus") {
            style_override[0] = true;
        } else if (a == "--style-riichi-bonus") {
            style_override[1] = true;
        } else if (a == "--style-opp-riichi-call-pen") {
            style_override[2] = true;
        } else if (a == "--style-deal-in-pen") {
            style_override[3] = true;
        } else if (a == "--style-clip") {
            style_override[4] = true;
        }
        if (a == "--v71" || a == "--arch=v7.1" || match_table_opt(args, i, o)) {
            continue;
        }
        if (a == "--tables" || a == "--run-id") {
            (a == "--tables" ? o.tables_dir : o.run_id) = std::string(req(args, i, a));
        } else if (a == "--exploiter-role") {
            o.exploiter_role = std::string(req(args, i, a));
        } else if (a == "--val-bc-dirs") {
            o.val_bc_dirs_csv = std::string(req(args, i, a));
        } else if (a == "--total-generations") {
            o.total_generations = parse_num<int>(req(args, i, a), a);
        } else if (a == "--seed") {
            o.seed = parse_num<std::uint64_t>(req(args, i, a), a);
        } else if (a == "--phase-idx") {
            o.phase_idx = parse_num<std::uint32_t>(req(args, i, a), a);
        } else if (a == "--precision" || a == "--eval-precision") {
            const auto v = req(args, i, a);
            auto& dst = (a == "--precision") ? o.precision : o.eval_precision;
            if (v == "fp32") {
                dst = PrecisionMode::Fp32;
            } else if (v == "tf32") {
                dst = PrecisionMode::Tf32;
            } else if (v == "bf16_sr" || v == "bf16") {
                dst = PrecisionMode::Bf16Sr;
            } else {
                throw std::invalid_argument("bad precision");
            }
        } else if (a == "--optimizer") {
            const auto v = req(args, i, a);
            if (v == "muon" || v == "muon_clip" || v == "muon_pion") {
                o.optimizer = OptimizerKind::MuonClipPion;
            } else if (v == "adamw" || v == "cautious_adamw") {
                o.optimizer = OptimizerKind::CautiousAdamW;
            } else {
                throw std::invalid_argument("bad opt");
            }
        } else if (!a.starts_with('-') && (o.init_path.empty() || o.out_path.empty())) {
            (o.init_path.empty() ? o.init_path : o.out_path) = a;
        } else {
            throw std::invalid_argument("unknown v7.1 ppo option: " + std::string(a));
        }
    }
    if (!o.exploiter_role.empty()) {
        bool matched = false;
        ExploiterRole role = ExploiterRole::MainExploiter;
        for (std::uint8_t idx = 0U; idx < 4U; ++idx) {
            const auto cand = static_cast<ExploiterRole>(idx);
            if (o.exploiter_role == exploiter_role_name(cand)) {
                role = cand;
                matched = true;
                break;
            }
        }
        if (!matched) {
            throw std::invalid_argument("unknown --exploiter-role: " + o.exploiter_role);
        }
        const V71StyleShapingConfig sc = canonical_style_shaping(role);
        if (!style_override[0]) {
            o.style_call_bonus = sc.call_bonus;
        }
        if (!style_override[1]) {
            o.style_riichi_bonus = sc.riichi_bonus;
        }
        if (!style_override[2]) {
            o.style_opp_riichi_call_penalty = sc.opp_riichi_call_penalty;
        }
        if (!style_override[3]) {
            o.style_deal_in_penalty = sc.deal_in_penalty;
        }
        if (!style_override[4]) {
            o.style_clip_abs = sc.clip_abs;
        }
    }
    return o;
}

}  // namespace hydra3::v71
