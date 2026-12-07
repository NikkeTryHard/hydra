#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <format>
#include <memory>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl.hpp"
#include "mahcu/tables_io.hpp"

namespace hydra3::v71 {

extern "C" {
void* h3_v71_ppo_new(const void* o, const void* t, void* s, int sp, int lg, void** p);
void h3_v71_ppo_del(void* ctx) noexcept;
void h3_v71_ppo_run(void* c, int gi, const std::uint64_t* g, double* f, std::uint64_t* u);
}

namespace {

using O = V71PpoOptions;
using sz = std::size_t;
using u8 = std::uint8_t;
using u64 = std::uint64_t;
using cli::json_escape;
using std::tie;
using std::tuple;
constexpr auto kD2D = cudaMemcpyDeviceToDevice;

void j2(const char* a, double x, const char* b, double y) {
    std::print(R"(,"{}":{:.6f},"{}":{:.6f})", a, x, b, y);
}

void j3(const char* a, double x, const char* b, double y, const char* c, double z) {
    std::print(R"(,"{}":{:.6f},"{}":{:.6f},"{}":{:.6f})", a, x, b, y, c, z);
}

[[nodiscard]] std::string_view req(const std::vector<std::string>& a, sz& i, std::string_view f) {
    return (i + 1U < a.size()) ? std::string_view(a[++i])
                               : throw std::invalid_argument("missing " + std::string(f));
}

template <typename T>
[[nodiscard]] T pnum(std::string_view s, std::string_view f) {
    T v{};
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    return (!s.empty() && ec == std::errc{} && p == s.data() + s.size())
        ? v
        : throw std::invalid_argument("invalid number for " + std::string(f));
}

[[nodiscard]] bool match_opt(const std::vector<std::string>& a, sz& i, O& o) {
    static constexpr std::string_view kF =
        " --init --out --best-out --anchor --anchor-ckpt --grp --league-dir --chord-bc-dir"
        " --games --epochs --critic-warmup --eval-tier1-blocks --crn-group --minibatch"
        " --league-sub-cohorts --eval-tier2-blocks --grad-accum --save-every --grp-refresh-every"
        " --eval-tier2-every --eval-every --generations --snapshot-every --eval-cohort-blocks"
        " --lr --min-lr --enc-lr-scale --critic-lr-scale --beta1 --beta2 --wd --max-grad-norm"
        " --temp --clip-lo --clip-hi --gamma --gae-lambda --lambda-p1 --lambda-p2 --lambda-p3"
        " --grp-blend --league-frac --kl-bc --kl-ema --ema-decay --ent-disc --ent-call"
        " --ent-riichi --value-coef --w-b1 --w-b2a --w-b2b --chord-coef ";
    static constexpr std::array<std::array<std::filesystem::path O::*, 4>, 2> kPM{{
        {&O::init_path, &O::out_path, &O::best_out, &O::anchor_ckpt},
        {&O::anchor_ckpt, &O::grp_path, &O::league_dir, &O::chord_bc_dir},
    }};
    static constexpr std::array<std::array<int O::*, 4>, 4> kIM{{
        {&O::games, &O::epochs, &O::critic_warmup_gens, &O::eval_tier1_blocks},
        {&O::crn_group, &O::minibatch, &O::league_sub_cohorts, &O::eval_tier2_blocks},
        {&O::grad_accum, &O::save_every, &O::grp_refresh_every, &O::eval_tier2_every},
        {&O::eval_every, &O::generations, &O::snapshot_every, &O::eval_cohort_blocks},
    }};
    static constexpr std::array<float O::*, 29> kFM = {
        &O::lr,          &O::min_lr,        &O::enc_lr_scale,  &O::critic_lr_scale,
        &O::beta1,       &O::beta2,         &O::weight_decay,  &O::max_grad_norm,
        &O::temperature, &O::clip_lo,       &O::clip_hi,       &O::gamma,
        &O::gae_lambda,  &O::ppo_lambda_p1, &O::ppo_lambda_p2, &O::ppo_lambda_p3,
        &O::grp_blend,   &O::league_frac,   &O::kl_bc_coef,    &O::kl_ema_coef,
        &O::ema_decay,   &O::ent_disc_coef, &O::ent_call_coef, &O::ent_riichi_coef,
        &O::value_coef,  &O::w_b1_rl,       &O::w_b2a_rl,      &O::w_b2b_rl,
        &O::chord_coef
    };
    const std::string_view fl = a[i];
    const sz pos = (fl.empty() || fl.contains(' ')) ? std::string_view::npos
                                                    : kF.find(" " + std::string(fl) + " ");
    if (pos == std::string_view::npos) {
        return false;
    }
    const auto k = static_cast<sz>(std::ranges::count(kF.substr(0U, pos), ' '));
    const std::string_view v = req(a, i, fl);
    if (k < 8U) {
        o.*kPM[k / 4U][k % 4U] = std::filesystem::path(v);
    } else if (k < 24U) {
        o.*kIM[(k - 8U) / 4U][(k - 8U) % 4U] = pnum<int>(v, fl);
    } else {
        o.*kFM[k - 24U] = static_cast<float>(pnum<double>(v, fl));
    }
    return true;
}

struct WeightDyn {
    sz en = 0U, so = 0U, sn = 0U, s3o = 0U, s3n = 0U;
    std::vector<float> e0, sprev, ped, psd, h;
    std::deque<std::vector<float>> eh;
    std::deque<double> snorm;
    double e0n = 1.0, s3i = 0.0;

    static double l2(const float* p, sz n) noexcept {
        double s = 0.0;
        for (sz i = 0U; i < n; ++i) {
            s += double{p[i]} * double{p[i]};
        }
        return std::sqrt(s);
    }

    static double scos(const float* c, const float* p, std::vector<float>& pd, sz n, double& s2) {
        const bool hp = !pd.empty();
        pd.resize(n);
        std::array<double, 3> a{};
        for (sz i = 0U; i < n; ++i) {
            const double d = double{c[i]} - double{p[i]};
            const double y = hp ? double{pd[i]} : 0.0;
            pd[i] = static_cast<float>(d);
            tie(a[0], a[1], a[2]) = tuple{a[0] + d * y, a[1] + d * d, a[2] + y * y};
        }
        s2 = a[1];
        return (a[1] * a[2] > 1.0e-36) ? (a[0] / std::sqrt(a[1] * a[2])) : 0.0;
    }

    void init(const V71PolicyParams& p, cudaStream_t s) {
        const auto& sp = p.specs();
        const auto& id = p.ids();
        if (id.final_norm >= 0) {
            const auto& f = sp[static_cast<sz>(id.final_norm)];
            en = f.offset_elems + f.numel;
        }
        if (id.score1_w >= 0 && id.score3_w >= 0) {
            const auto& s1 = sp[static_cast<sz>(id.score1_w)];
            const auto& s3 = sp[static_cast<sz>(id.score3_w)];
            tie(so, sn) = tuple{s1.offset_elems, s3.offset_elems + s3.numel - s1.offset_elems};
            tie(s3o, s3n) = tuple{s3.offset_elems, s3.numel};
        }
        p.copy_f32_to_host(h, s);
        e0.assign(h.data(), h.data() + en);
        sprev.assign(h.data() + so, h.data() + so + sn);
        tie(e0n, s3i) = tuple{std::max(l2(e0.data(), en), 1.0e-12), l2(h.data() + s3o, s3n)};
        eh.push_back(e0);
    }

    std::array<double, 6> update(const V71PolicyParams& p, cudaStream_t s) {
        p.copy_f32_to_host(h, s);
        const float* ep = h.data();
        std::array<double, 6> w{};
        std::array<double, 4> t{};
        w[1] = scos(ep, eh.back().data(), ped, en, t[0]);
        w[4] = scos(ep + so, sprev.data(), psd, sn, t[1]);
        sprev.assign(ep + so, ep + so + sn);
        tie(w[3], w[5]) = tuple{std::sqrt(t[0]), l2(ep + s3o, s3n)};
        eh.emplace_back(ep, ep + en);
        snorm.push_back(w[3]);
        if (snorm.size() > 10U) {
            eh.pop_front();
            snorm.pop_front();
        }
        for (sz i = 0U; i < en; ++i) {
            const double r = double{ep[i]} - double{e0[i]};
            const double d = double{ep[i]} - double{eh.front()[i]};
            tie(t[2], t[3]) = tuple{t[2] + r * r, t[3] + d * d};
        }
        const double path = std::accumulate(snorm.begin(), snorm.end(), 0.0);
        w[2] = std::sqrt(t[2]) / e0n;
        w[0] = (path > 1.0e-12) ? (std::sqrt(t[3]) / path) : 1.0;
        return w;
    }
};

struct StreamDel {
    void operator()(cudaStream_t s) const noexcept {
        if (s != nullptr) {
            (void)cudaStreamSynchronize(s);
            (void)cudaStreamDestroy(s);
        }
    }
};

[[nodiscard]] std::unique_ptr<V71PolicyParams> clone_p(const V71PolicyParams& src, cudaStream_t s) {
    auto p = std::make_unique<V71PolicyParams>(src.config(), src.precision());
    const sz nb = src.total_numel() * 4U;
    cuda_check(cudaMemcpyAsync(p->f32_base(), src.f32_base(), nb, kD2D, s), "cp");
    if (p->precision() == PrecisionMode::Bf16Sr) {
        p->sync_bf16_from_f32(false, 0ULL, 0U, s);
    }
    return p;
}

void warm_priv(const V71PolicyParams& act, V71PolicyParams& pr, u64 sd, cudaStream_t s) {
    pr.init_seeded(sd, s);
    std::vector<float> ha;
    std::vector<float> hp;
    act.copy_f32_to_host(ha, s);
    pr.copy_f32_to_host(hp, s);
    for (const auto& sp : pr.specs()) {
        auto* d = hp.data() + sp.offset_elems;
        if (sp.name == "critic.priv_proj.weight" || sp.name == "critic.priv_delta.weight") {
            std::fill_n(d, sp.numel, 0.0F);
            continue;
        }
        for (const auto& ap : act.specs()) {
            if (ap.name == sp.name && ap.numel == sp.numel) {
                std::copy_n(ha.data() + ap.offset_elems, sp.numel, d);
                break;
            }
        }
    }
    pr.copy_f32_from_host(hp, s);
    if (pr.precision() == PrecisionMode::Bf16Sr) {
        pr.sync_bf16_from_f32(false, 0ULL, 0U, s);
    }
}

void emit_start(const O& o, const V71CheckpointMeta& m, sz np, double s3i, u64 sg, u64 os) {
    const auto& bi = get_build_info();
    std::print(R"({{"event":"ppo_start","arch":"v7.1","git_dirty":{})", bi.git_dirty);
    std::print(R"(,"git_sha":"{}","precision":"{}")", json_escape(bi.git_sha), m.precision);
    std::print(R"(,"binary_sha256":"{}")", compute_self_binary_sha256());
    std::print(R"(,"init_ckpt":"{}")", json_escape(m.parent_ckpt_path));
    std::print(R"(,"phase_idx":{},"init_ckpt_sha256":"{}")", o.phase_idx, m.parent_ckpt_sha256);
    std::print(R"(,"crn_group":{},"anchor_ckpt_sha256":"{}")", o.crn_group, m.anchor_ckpt_sha256);
    std::print(R"(,"eval_precision":"{}")", precision_mode_name(o.eval_precision));
    std::print(R"(,"param_count":{},"priv_critic":{})", np, o.enable_priv_critic);
    std::print(R"(,"generations":{},"start_gen":{},"start_opt_step":{})", o.generations, sg, os);
    std::print(R"(,"minibatch":{},"grad_accum":{},"games":{})", o.minibatch, o.grad_accum, o.games);
    j3("score3_w_norm_init", s3i, "kl_bc", double{o.kl_bc_coef}, "kl_ema", double{o.kl_ema_coef});
    j2("league_frac", double{o.league_frac}, "ema_decay", double{o.ema_decay});
    std::println(R"(,"run_id":"{}","raw_argv":{}}})", json_escape(o.run_id), m.cli_argv_json);
    (void)std::fflush(stdout);
}

void emit_gen(const double* f, const u64* u, const double* w, int gi, u64 dg, bool sv, double ms) {
    auto dv = [](double a, double d) noexcept {
        return (d > 0.0) ? (a / d) : 0.0;
    };
    const double aw = f[kRlMetActiveWeight];
    const double ar = f[kRlMetActorRows];
    const double cw = f[kRlMetCriticWeight];
    const auto sd = static_cast<double>(u[2]);
    const auto bd = static_cast<double>(u[1]);
    std::print(R"({{"event":"ppo_gen","arch":"v7.1","generation":{})", gi + 1);
    std::print(R"(,"done_generations":{},"lambda":{:.3f},"eff_lr":{:.8g})", dg, f[31], f[32]);
    j3("ep0_init_kl", f[33], "ep0_pre_opt_kl", f[33], "policy_loss", dv(f[0], aw));
    j3("value_loss", dv(f[1], cw), "exact_anchor_kl", dv(f[2], aw), "anchor_kl_rev", dv(f[2], aw));
    j3("exact_anchor_kl_gt05", dv(f[3], ar), "exact_ema_kl", dv(f[4], aw), "grad_norm", f[36]);
    j3("clip_fraction", dv(f[6], ar), "clip_hi_frac", dv(f[7], ar), "clip_lo_frac", dv(f[8], ar));
    j3("ratio_min", f[34], "ratio_max", f[35], "win_choice_prob", dv(f[17], f[18]));
    j3("ent_disc", dv(f[11], f[12]), "ent_call", dv(f[13], f[14]), "ent_riichi", dv(f[15], f[16]));
    const double cf = dv(static_cast<double>(u[0]), sd);
    j3("grad_norm_mean", dv(f[37], sd), "grad_norm_max", f[38], "grad_clip_frac", cf);
    j3("critic_ev", f[39], "critic_ev_east", f[40], "critic_ev_s4", f[41]);
    j3("critic_bias", f[42], "sp_critic_bias", f[43], "lg_critic_bias", f[44]);
    j3("b1_loss", dv(f[28], bd), "b2a_loss", dv(f[29], bd), "b2b_loss", dv(f[30], bd));
    j3("enc_l2_snr", w[0], "enc_win_cos", w[1], "score_net_win_cos", w[4]);
    j3("score3_w_norm", w[5], "g1_min_head_std", f[45], "elapsed_ms", ms);
    std::print(R"(,"g1_dead_heads":{},"nonfinite_skips":{},"sp_games":{})", u[3], u[7], u[4]);
    std::print(R"(,"cand_cap_overflow_dec":{},"lg_games":{},"decisions":{})", u[8], u[5], u[6]);
    std::print(R"(,"updates":{},"opt_step":{},"critic_only":{})", u[2], u[9], u[12] != 0U);
    std::println(R"(,"pfsp_pool_size":{},"grp_samples":{},"saved_ckpt":{}}})", u[10], u[11], sv);
    std::print(R"({{"event":"ppo_weight_diag","done_generations":{},"opt_step":{})", dg, u[9]);
    j3("enc_l2_snr", w[0], "enc_win_cos", w[1], "enc_rel_drift", w[2]);
    j3("enc_win_step", w[3], "score_net_win_cos", w[4], "score3_w_norm", w[5]);
    std::println("}}");
    (void)std::fflush(stdout);
}

void emit_eval(std::string_view t, u64 dg, u64 os, const V71EvalResult& ev, bool ib, double bpt) {
    const EvalResult& c = ev.core;
    const double orc = ev.cand_opp_riichi_call_rate;
    const double ro = ev.ref_opp_riichi_call_rate;
    std::print(R"({{"event":"ppo_eval","arch":"v7.1","tier":"{}","done_generations":{})", t, dg);
    std::print(R"(,"wall_blocks":{},"completed_hanchan":{})", c.wall_blocks, c.completed_hanchan);
    std::print(R"(,"opt_step":{},"ci_95":[{:.6f},{:.6f}])", os, c.ci_low, c.ci_high);
    j3("rank_delta", c.rank_delta, "d_star_phoenix", c.d_star_phoenix, "dWin", ev.d_win);
    j3("delta_pt_7d", c.delta_pt_7d, "delta_pt_9d", c.delta_pt_9d, "dHoujuu", ev.d_houjuu);
    j2("candidate_mean_rank", c.candidate_mean_rank, "delta_pt_10d", c.delta_pt_10d);
    std::print(R"(,"combat":{{"cand_win_per_game":{:.6f})", ev.cand_win_per_game);
    j2("ref_win_per_game", ev.ref_win_per_game, "cand_houjuu_per_game", c.cand_houjuu_per_game);
    j2("ref_houjuu_per_game", c.ref_houjuu_per_game, "cand_riichi_rate", c.cand_riichi_rate);
    j2("cand_call_rate", c.cand_call_rate, "cand_opp_riichi_call_rate", orc);
    std::print(R"(,"ref_opp_riichi_call_rate":{:.6f}}},"is_best":{})", ro, ib);
    std::println(R"(,"best_delta_pt_10d":{:.6f},"elapsed_ms":{:.2f}}})", bpt, c.elapsed_ms);
    (void)std::fflush(stdout);
}

}  // namespace

extern "C" void h3_v71_critic_diag(const float* ov, const void* up, int n, float lam, double* f) {
    const auto nd = static_cast<sz>(n);
    const auto* u8p = static_cast<const u8*>(up);
    std::array<std::array<double, 5>, 6> a{};
    const double l6 = double{lam} / 6.0;
    for (sz d = 0U; d < nd; ++d) {
        if (const auto wt = double{ov[nd * 8U + d]}; wt > 0.0) {
            const float* po = ov + d * 4U;
            const float* pr = ov + (nd + d) * 4U;
            const double t = double{pr[0]} + 0.5 * double{pr[1]} - l6 * double{pr[3]};
            const double e = double{po[0]} + 0.5 * double{po[1]} - l6 * double{po[3]} - t;
            const std::array<double, 5> dv{wt, wt * t, wt * t * t, wt * e, wt * e * e};
            const sz sb = ((u8p[nd * 2U + d] & kStepFlagIsLeague) != 0U) ? 4U : 3U;
            const sz rb = (u8p[nd + d] < 4U) ? 1U : ((u8p[nd + d] == 7U) ? 2U : 5U);
            for (const sz i : {sz{0U}, sb, rb}) {
                for (sz k = 0U; k < 5U; ++k) {
                    a[i][k] += dv[k];
                }
            }
        }
    }
    for (sz i = 0U; i < 3U; ++i) {
        if (const double w = a[i][0]; w > 1.0e-9) {
            const double vt = std::max(a[i][2] / w - (a[i][1] / w) * (a[i][1] / w), 1.0e-12);
            f[39U + i] = 1.0 - std::max(a[i][4] / w - (a[i][3] / w) * (a[i][3] / w), 0.0) / vt;
        }
        const auto& b = a[(i == 0U) ? 0U : (i + 2U)];
        f[42U + i] = (b[0] > 0.0) ? (b[3] / b[0]) : 0.0;
    }
}

extern "C" bool h3_v71_grp_fin(void* g, const void* o, const void* const* p, float* k) {
    auto& grp = *static_cast<V71GrpMarkovTable*>(g);
    const auto& opt = *static_cast<const V71PpoOptions*>(o);
    const auto* ks = static_cast<const V71KyokuState*>(p[0]);
    const auto* tr = static_cast<const std::vector<V71KyokuTransition>*>(p[1]);
    const auto* kh = static_cast<const u8*>(p[2]);
    const auto* sl_a = static_cast<const std::uint16_t*>(p[3]);
    const auto* seat_a = static_cast<const u8*>(p[4]);
    const auto* dm = static_cast<const u64*>(p[5]);
    const auto nd = static_cast<sz>(dm[0]);
    const bool ho = grp.has_offline_model();
    if (!tr->empty()) {
        grp.record_transitions(*tr);
        const int rf = opt.grp_refresh_every;
        if (!ho || (rf > 0 && ((dm[2] + 1U) % static_cast<u64>(rf) == 0U))) {
            grp.refresh_online_table();
        }
    }
    if (opt.grp_blend <= 0.0F || (!ho && grp.online_sample_count() == 0U)) {
        return false;
    }
    std::fill_n(k, nd * 4U, 0.0F);
    for (sz d = 0U; d < nd; ++d) {
        const auto sl = static_cast<sz>(sl_a[d]);
        for (sz nr = std::min<sz>(seat_a[nd + d], 15U) + 1U; sl < dm[1] && nr < 16U; ++nr) {
            if (kh[sl * 16U + nr] != 0U) {
                const auto p4 = grp.seat_placement_probs(ks[sl * 16U + nr], seat_a[d] & 3);
                std::copy_n(p4.begin(), 4U, k + d * 4U);
                break;
            }
        }
    }
    return true;
}

bool should_dispatch_v71_ppo(const std::vector<std::string>& args) {
    for (sz i = 1U; i < args.size(); ++i) {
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
    for (sz i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--v71" || a == "--arch=v7.1" || (a == "--arch" && req(args, i, a) == "v7.1") ||
            match_opt(args, i, o)) {
            continue;
        }
        if (a == "--tables" || a == "--run-id") {
            (a == "--tables" ? o.tables_dir : o.run_id) = std::string(req(args, i, a));
        } else if (a == "--seed") {
            o.seed = pnum<u64>(req(args, i, a), a);
        } else if (a == "--phase-idx") {
            o.phase_idx = pnum<std::uint32_t>(req(args, i, a), a);
        } else if (a == "--precision" || a == "--eval-precision") {
            const auto v = req(args, i, a);
            auto& dst = (a == "--precision") ? o.precision : o.eval_precision;
            dst = (v == "fp32")                   ? PrecisionMode::Fp32
                : (v == "tf32")                   ? PrecisionMode::Tf32
                : (v == "bf16_sr" || v == "bf16") ? PrecisionMode::Bf16Sr
                                                  : throw std::invalid_argument("bad precision");
        } else if (a == "--optimizer") {
            const auto v = req(args, i, a);
            o.optimizer = (v == "muon" || v == "muon_clip" || v == "muon_pion")
                ? OptimizerKind::MuonClipPion
                : (v == "adamw" || v == "cautious_adamw") ? OptimizerKind::CautiousAdamW
                                                          : throw std::invalid_argument("bad opt");
        } else if (a == "--cispo" || a == "--reset-opt" || a == "--eval-at-start") {
            (a == "--cispo" ? o.use_cispo : (a == "--reset-opt" ? o.reset_opt : o.eval_at_start)) =
                true;
        } else if (a == "--no-priv-critic" || a == "--telemetry" || a == "--no-telemetry") {
            (a == "--no-priv-critic" ? o.enable_priv_critic : o.telemetry) = (a == "--telemetry");
        } else if (!a.starts_with('-') && (o.init_path.empty() || o.out_path.empty())) {
            (o.init_path.empty() ? o.init_path : o.out_path) = a;
        } else {
            throw std::invalid_argument("unknown v7.1 ppo option: " + std::string(a));
        }
    }
    return o;
}

int cmd_ppo_v71(const std::vector<std::string>& args) {
    const V71PpoOptions o = parse_v71_ppo_options(args);
    if (o.init_path.empty() || o.out_path.empty()) {
        throw std::invalid_argument("v7.1 ppo requires --init and --out checkpoints");
    }
    const mahcu::TableSet tb = cli::load_mahcu_tables(o.tables_dir);
    cudaStream_t raw_s = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&raw_s, cudaStreamNonBlocking), "ppo stream");
    const std::unique_ptr<CUstream_st, StreamDel> sg(raw_s);
    const V71CheckpointMeta imeta = read_v71_checkpoint_meta(o.init_path);
    const u64 sgen = imeta.updates;
    const std::string isha = compute_file_sha256(o.init_path);
    const std::string asha = o.anchor_ckpt.empty() ? isha : compute_file_sha256(o.anchor_ckpt);
    V71PolicyParams act(imeta.config, o.precision);
    V71OptimState ao(act);
    load_v71_checkpoint(o.init_path, act, o.reset_opt ? nullptr : &ao, nullptr, raw_s);
    auto anc = o.anchor_ckpt.empty()
        ? clone_p(act, raw_s)
        : load_v71_checkpoint_new(o.anchor_ckpt, o.precision, nullptr, raw_s);
    auto ema = clone_p(act, raw_s);
    std::unique_ptr<V71PolicyParams> pr;
    std::unique_ptr<V71OptimState> po;
    if (o.enable_priv_critic) {
        V71ModelConfig pc = act.config();
        tie(pc.is_priv_critic, pc.enable_belief_heads) = tuple{true, false};
        pr = std::make_unique<V71PolicyParams>(pc, o.precision);
        warm_priv(act, *pr, derive_seed(o.seed, "v71/priv", 0U), raw_s);
        po = std::make_unique<V71OptimState>(*pr);
    }
    V71GrpMarkovTable grp;
    if (!o.grp_path.empty()) {
        grp.load_h3grp1(o.grp_path);
    }
    V71PfspPool pl(o.league_dir, o.precision);
    pl.register_anchor(o.anchor_ckpt.empty() ? o.init_path : o.anchor_ckpt, anc.get());
    pl.scan_directory();
    const int crn = std::max(1, o.crn_group);
    int lg = std::clamp(static_cast<int>(std::lround(double{o.league_frac} * o.games)), 0, o.games);
    int sp = o.games - lg;
    sp = (sp >= crn) ? ((sp / crn) * crn) : sp;
    lg = o.games - sp;
    V71PolicyRunner run;
    std::array<void*, 9> pt{&act, anc.get(), ema.get(), pr.get(), &ao, po.get(), &grp, &pl, &run};
    using CtxP = std::unique_ptr<void, decltype(&h3_v71_ppo_del)>;
    const CtxP ctx(h3_v71_ppo_new(&o, &tb.view, raw_s, sp, lg, pt.data()), &h3_v71_ppo_del);
    std::string avj = "[";
    for (sz i = 0U; i < o.raw_argv.size(); ++i) {
        avj += (i > 0U ? ",\"" : "\"") + json_escape(o.raw_argv[i]) + "\"";
    }
    avj += ']';
    V71CheckpointMeta bm{};
    tie(bm.config, bm.has_rng, bm.rng_seed) = tuple{act.config(), true, o.seed};
    tie(bm.run_id, bm.phase_idx, bm.cli_argv_json) = tuple{o.run_id, o.phase_idx, avj};
    bm.lineage_json = append_resume_lineage_json(imeta.lineage_json, o.phase_idx, sgen, isha);
    tie(bm.parent_ckpt_path, bm.parent_ckpt_sha256) = tuple{o.init_path.string(), isha};
    tie(bm.anchor_ckpt_sha256, bm.precision) = tuple{asha, precision_mode_name(o.precision)};
    WeightDyn wdyn;
    wdyn.init(act, raw_s);
    emit_start(o, bm, act.total_numel(), wdyn.s3i, sgen, ao.step());
    auto save_m = [&](const std::filesystem::path& p, u64 dg, bool ho) {
        tie(bm.updates, bm.opt_step, bm.has_optimizer) = tuple{dg, ao.step(), ho};
        save_v71_checkpoint(p, act, ho ? &ao : nullptr, bm, raw_s);
    };
    double best_pt = -1.0e30;
    auto do_eval = [&](std::string_view tr, int en, int blk, int g1, u64 dg, const char* tag) {
        if (blk > 0 && en > 0 && g1 % en == 0) {
            const auto es = derive_seed(o.seed, tag, dg);
            const auto ep = o.eval_precision;
            const int cb = o.eval_cohort_blocks;
            const auto ev =
                evaluate_v71_paired_gpu(tb.view, act, *anc, run, blk, es, ep, cb, raw_s);
            const bool ib = (ev.core.delta_pt_10d > best_pt);
            best_pt = ib ? ev.core.delta_pt_10d : best_pt;
            if (ib && !o.best_out.empty()) {
                save_m(o.best_out, dg, true);
            }
            emit_eval(tr, dg, ao.step(), ev, ib, best_pt);
        }
    };
    do_eval("tier1_anchor", o.eval_at_start ? 1 : 0, o.eval_tier1_blocks, 0, sgen, "v71/eval/t1");
    const u64 tg = sgen + static_cast<u64>(std::max(1, o.generations));
    std::array<double, 46> f64{};
    std::array<u64, 13> u64v{};
    for (int gi = 0; gi < o.generations; ++gi) {
        const int g1 = gi + 1;
        const std::array<u64, 2> gr{sgen + static_cast<u64>(gi), tg};
        const u64 dg = gr[0] + 1U;
        const auto t0 = cli::Clock::now();
        HardwareSampler hw(dg, o.telemetry);
        h3_v71_ppo_run(ctx.get(), gi, gr.data(), f64.data(), u64v.data());
        hw.stop();
        const auto ws = wdyn.update(act, raw_s);
        const bool sv = (g1 == o.generations) || (o.save_every > 0 && g1 % o.save_every == 0);
        if (sv) {
            save_m(o.out_path, dg, true);
        }
        if (!o.league_dir.empty() && o.snapshot_every > 0 && g1 % o.snapshot_every == 0) {
            std::filesystem::create_directories(o.league_dir);
            const auto spp = o.league_dir / std::format("gen_{:05d}.safetensors", dg);
            save_m(spp, dg, false);
            pl.register_snapshot(spp, dg, (dg % 50U == 0U) || (g1 % (o.snapshot_every * 5) == 0));
        }
        const double ms = cli::elapsed_ms(t0, cli::Clock::now());
        emit_gen(f64.data(), u64v.data(), ws.data(), gi, dg, sv, ms);
        do_eval("tier1_anchor", o.eval_every, o.eval_tier1_blocks, g1, dg, "v71/eval/t1");
        do_eval("tier2_audit", o.eval_tier2_every, o.eval_tier2_blocks, g1, dg, "v71/eval/t2");
    }
    return 0;
}

}  // namespace hydra3::v71
