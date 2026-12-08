#include <charconv>
#include <cmath>
#include <cstdio>
#include <format>
#include <limits>
#include <numeric>
#include <print>
#include <stdexcept>
#include <tuple>

#include "cli_common.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl_state.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71 {

extern "C" {
void* h3_v71_ppo_new(const void* o, const void* t, void* s, int sp, int lg, void** p);
void h3_v71_ppo_del(void* ctx) noexcept;
void h3_v71_ppo_run(void* c, int gi, const std::uint64_t* g, double* f, std::uint64_t* u);
}

namespace {

using O = V71PpoOptions;
using PP = V71PolicyParams;
using ER = V71EvalResult;
using Run = V71PolicyRunner;
using GM = V71GrpMarkovTable;
using sz = std::size_t;
using u64 = std::uint64_t;
using U3 = std::array<u64, 3>;
using Path = std::filesystem::path;
using cli::json_escape;
using std::tie;
using std::tuple;
constexpr auto kD2D = cudaMemcpyDeviceToDevice;

constexpr std::string_view kF =
    " --init --out --best-out --anchor --anchor-ckpt --grp --league-dir --chord-bc-dir"
    " --chord-manifest --val-bc-dir --val-bc-manifest --games --generations --epochs --minibatch"
    " --grad-accum --warmup-steps --crn-group --critic-warmup --league-sub-cohorts"
    " --grp-refresh-every --snapshot-every --save-every --eval-every --eval-tier1-blocks"
    " --eval-tier2-blocks --eval-tier2-every --eval-cohort-blocks --val-bc-every"
    " --critic-replay-gens --critic-steps --lr --min-lr --enc-lr-scale --critic-lr-scale"
    " --critic-lr --critic-min-lr --critic-beta2 --critic-wd --critic-ema-decay --w-hl21 --beta1"
    " --beta2 --wd --max-grad-norm --temp --clip-lo --clip-hi --dual-clip --gamma --gae-lambda"
    " --lambda-p1 --lambda-p2 --lambda-p3 --grp-blend --w-b1 --lambda-lg-p3 --league-frac --kl-bc"
    " --kl-ema --ema-decay --ent-disc --ent-call --ent-kan --w-b2a --w-b2b --ent-riichi "
    "--value-coef"
    " --chord-coef --cispo --reset-opt --eval-at-start --telemetry --adaptive-entropy"
    " --drop-small-tail --no-priv-critic --no-telemetry --no-adaptive-entropy "
    "--no-drop-small-tail ";
constexpr std::array<std::array<Path O::*, 4>, 3> kPM{
    {{&O::init_path, &O::out_path, &O::best_out, &O::anchor_ckpt},
     {&O::anchor_ckpt, &O::grp_path, &O::league_dir, &O::chord_bc_dir},
     {&O::chord_manifest, &O::val_bc_dir, &O::val_bc_manifest, nullptr}}
};
constexpr std::array<std::array<int O::*, 4>, 5> kIM{
    {{&O::games, &O::generations, &O::epochs, &O::minibatch},
     {&O::grad_accum, &O::warmup_steps, &O::crn_group, &O::critic_warmup_gens},
     {&O::league_sub_cohorts, &O::grp_refresh_every, &O::snapshot_every, &O::save_every},
     {&O::eval_every, &O::eval_tier1_blocks, &O::eval_tier2_blocks, &O::eval_tier2_every},
     {&O::eval_cohort_blocks, &O::val_bc_every, &O::critic_replay_gens, &O::critic_steps_per_gen}}
};
constexpr std::array<std::array<float O::*, 5>, 8> kFM{
    {{&O::lr, &O::min_lr, &O::enc_lr_scale, &O::critic_lr_scale, &O::critic_lr},
     {&O::critic_min_lr, &O::critic_beta2, &O::critic_wd, &O::critic_ema_decay, &O::w_hl21},
     {&O::beta1, &O::beta2, &O::weight_decay, &O::max_grad_norm, &O::temperature},
     {&O::clip_lo, &O::clip_hi, &O::dual_clip, &O::gamma, &O::gae_lambda},
     {&O::ppo_lambda_p1, &O::ppo_lambda_p2, &O::ppo_lambda_p3, &O::grp_blend, &O::w_b1_rl},
     {&O::ppo_lambda_lg_p3, &O::league_frac, &O::kl_bc_coef, &O::kl_ema_coef, &O::ema_decay},
     {&O::ent_disc_coef, &O::ent_call_coef, &O::ent_kan_coef, &O::w_b2a_rl, &O::w_b2b_rl},
     {&O::ent_riichi_coef, &O::value_coef, &O::chord_coef, nullptr, nullptr}}
};
constexpr std::array<std::array<bool O::*, 4>, 3> kBM{
    {{&O::use_cispo, &O::reset_opt, &O::eval_at_start, &O::telemetry},
     {&O::adaptive_entropy, &O::drop_small_tail, &O::enable_priv_critic, &O::telemetry},
     {&O::adaptive_entropy, &O::drop_small_tail, nullptr, nullptr}}
};
static_assert(std::ranges::count(kF, ' ') == 80);

template <class... Ts>
void jf(const char* k, double v, Ts... r) {
    std::print(R"(,"{}":{:.6f})", k, v);
    if constexpr (sizeof...(r) > 0U) {
        jf(r...);
    }
}

std::string_view req(const std::vector<std::string>& a, sz& i, std::string_view f) {
    return (i + 1U < a.size()) ? std::string_view(a[++i])
                               : throw std::invalid_argument("missing " + std::string(f));
}

template <typename T>
T pnum(std::string_view s, std::string_view f) {
    T v{};
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    return (!s.empty() && ec == std::errc{} && p == s.data() + s.size())
        ? v
        : throw std::invalid_argument("invalid number for " + std::string(f));
}

bool match_opt(const std::vector<std::string>& a, sz& i, O& o) {
    const std::string_view fl = a[i];
    const sz pos = (!fl.starts_with("--") || fl.contains(' '))
        ? std::string_view::npos
        : kF.find(" " + std::string(fl) + " ");
    if (pos == std::string_view::npos) {
        return false;
    }
    const auto k = static_cast<sz>(std::ranges::count(kF.substr(0U, pos), ' '));
    if (k < 11U) {
        o.*kPM[k / 4U][k % 4U] = Path(req(a, i, fl));
    } else if (k < 31U) {
        o.*kIM[(k - 11U) / 4U][(k - 11U) % 4U] = pnum<int>(req(a, i, fl), fl);
    } else if (k < 69U) {
        o.*kFM[(k - 31U) / 5U][(k - 31U) % 5U] = pnum<float>(req(a, i, fl), fl);
    } else {
        o.*kBM[(k - 69U) / 4U][(k - 69U) % 4U] = (k < 75U);
    }
    return true;
}

void del_stream(cudaStream_t s) noexcept {
    (void)cudaStreamSynchronize(s);
    (void)cudaStreamDestroy(s);
}

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool armed = true;

    explicit StreamSyncGuard(cudaStream_t s) noexcept : stream(s) {}

    ~StreamSyncGuard() noexcept {
        if (armed) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    void disarm() noexcept {
        armed = false;
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;
};

struct WeightDiagOut {
    double enc_l2_snr = 1.0;
    double enc_win_cos = 0.0;
    double enc_rel_drift = 0.0;
    double enc_win_step = 0.0;
    double score_net_win_cos = 0.0;
    double score3_w_norm = 0.0;
    double ln_gamma_min = 0.0;
    double ln_gamma_max = 0.0;
    double attnres_q_max_abs = 0.0;
    double w2d_rms = 0.0;
    double w2d_max_rms = 0.0;
    double w2d_enc_l2 = 0.0;
    double w2d_scorer_l2 = 0.0;
    double w2d_critic_l2 = 0.0;
    double w2d_belief_l2 = 0.0;
};

void fill_weight_health(const PP& p, const float* ep, WeightDiagOut& out) noexcept {
    double ln_min = std::numeric_limits<double>::infinity();
    double ln_max = -std::numeric_limits<double>::infinity();
    bool has_ln = false;
    double ar_max = 0.0;
    double tot_sq = 0.0;
    sz tot_n = 0U;
    double max_rms = 0.0;
    double enc_sq = 0.0;
    double scr_sq = 0.0;
    double crt_sq = 0.0;
    double bel_sq = 0.0;
    for (const auto& sp : p.specs()) {
        const float* ptr = ep + sp.offset_elems;
        if ((sp.name.contains("norm") || sp.name.contains("ln")) && sp.name.ends_with(".weight")) {
            for (sz i = 0U; i < sp.numel; ++i) {
                const auto v = double{ptr[i]};
                ln_min = std::min(ln_min, v);
                ln_max = std::max(ln_max, v);
                has_ln = true;
            }
        }
        if (sp.name == "encoder.attn_res.query" || sp.name.contains("attn_res.query")) {
            for (sz i = 0U; i < sp.numel; ++i) {
                ar_max = std::max(ar_max, std::fabs(double{ptr[i]}));
            }
        }
        if (sp.apply_wd && sp.shape.size() == 2U && sp.shape[0] >= 32U && sp.shape[1] >= 32U) {
            double sq = 0.0;
            for (sz i = 0U; i < sp.numel; ++i) {
                const auto v = double{ptr[i]};
                sq += v * v;
            }
            tot_sq += sq;
            tot_n += sp.numel;
            if (sp.numel > 0U) {
                max_rms = std::max(max_rms, std::sqrt(sq / static_cast<double>(sp.numel)));
            }
            if (sp.name.starts_with("belief.")) {
                bel_sq += sq;
            } else if (sp.lr_group == LrGroup::Encoder) {
                enc_sq += sq;
            } else if (sp.lr_group == LrGroup::Scorer) {
                scr_sq += sq;
            } else {
                crt_sq += sq;
            }
        }
    }
    out.ln_gamma_min = has_ln ? ln_min : 0.0;
    out.ln_gamma_max = has_ln ? ln_max : 0.0;
    out.attnres_q_max_abs = ar_max;
    out.w2d_rms = (tot_n > 0U) ? std::sqrt(tot_sq / static_cast<double>(tot_n)) : 0.0;
    out.w2d_max_rms = max_rms;
    out.w2d_enc_l2 = std::sqrt(enc_sq);
    out.w2d_scorer_l2 = std::sqrt(scr_sq);
    out.w2d_critic_l2 = std::sqrt(crt_sq);
    out.w2d_belief_l2 = std::sqrt(bel_sq);
}

struct WeightDyn {
    sz en = 0U, so = 0U, sn = 0U, s3o = 0U, s3n = 0U;
    std::vector<float> e0, sprev, ped, psd, h;
    std::deque<std::vector<float>> eh;
    std::deque<double> snorm;
    double e0n = 1.0;

    static double l2(const float* a, const float* b, sz n) noexcept {
        double s = 0.0;
        for (sz i = 0U; i < n; ++i) {
            const double d = double{a[i]} - ((b != nullptr) ? double{b[i]} : 0.0);
            s += d * d;
        }
        return std::sqrt(s);
    }

    static double scos(const float* c, const float* p, std::vector<float>& pd, sz n, double& s2) {
        pd.resize(n, 0.0F);
        std::array<double, 3> a{};
        for (sz i = 0U; i < n; ++i) {
            const double d = double{c[i]} - double{p[i]};
            const auto y = double{pd[i]};
            pd[i] = static_cast<float>(d);
            tie(a[0], a[1], a[2]) = tuple{a[0] + d * y, a[1] + d * d, a[2] + y * y};
        }
        s2 = a[1];
        return (a[1] * a[2] > 1.0e-36) ? (a[0] / std::sqrt(a[1] * a[2])) : 0.0;
    }

    double init(const PP& p, cudaStream_t s) {
        const auto& sp = p.specs();
        const auto& id = p.ids();
        if (id.final_norm >= 0 && id.score1_w >= 0 && id.score3_w >= 0) {
            const auto& fn = sp[static_cast<sz>(id.final_norm)];
            const auto& s1 = sp[static_cast<sz>(id.score1_w)];
            const auto& s3 = sp[static_cast<sz>(id.score3_w)];
            en = fn.offset_elems + fn.numel;
            tie(so, sn) = tuple{s1.offset_elems, s3.offset_elems + s3.numel - s1.offset_elems};
            tie(s3o, s3n) = tuple{s3.offset_elems, s3.numel};
        }
        p.copy_f32_to_host(h, s);
        e0.assign(h.data(), h.data() + en);
        sprev.assign(h.data() + so, h.data() + so + sn);
        e0n = std::max(l2(e0.data(), nullptr, en), 1.0e-12);
        eh.push_back(e0);
        return l2(h.data() + s3o, nullptr, s3n);
    }

    WeightDiagOut update(const PP& p, cudaStream_t s) {
        p.copy_f32_to_host(h, s);
        const float* ep = h.data();
        double s2 = 0.0;
        const double c0 = scos(ep, eh.back().data(), ped, en, s2);
        snorm.push_back(std::sqrt(s2));
        const double c1 = scos(ep + so, sprev.data(), psd, sn, s2);
        sprev.assign(ep + so, ep + so + sn);
        eh.emplace_back(ep, ep + en);
        if (snorm.size() > 10U) {
            eh.pop_front();
            snorm.pop_front();
        }
        const double pt = std::accumulate(snorm.begin(), snorm.end(), 0.0);
        const double w0 = (pt > 1e-12) ? (l2(ep, eh.front().data(), en) / pt) : 1.0;
        WeightDiagOut out{};
        out.enc_l2_snr = w0;
        out.enc_win_cos = c0;
        out.enc_rel_drift = l2(ep, e0.data(), en) / e0n;
        out.enc_win_step = snorm.back();
        out.score_net_win_cos = c1;
        out.score3_w_norm = l2(ep + s3o, nullptr, s3n);
        fill_weight_health(p, ep, out);
        return out;
    }
};

#ifdef HYDRA3_HAS_BC_RUST
std::unique_ptr<H3BcManifest, decltype(&h3_bc_manifest_free)> open_val_bc_manifest(const O& o) {
    std::unique_ptr<H3BcManifest, decltype(&h3_bc_manifest_free)> vm(nullptr, h3_bc_manifest_free);
    const bool want_val_bc =
        !o.val_bc_dir.empty() || !o.val_bc_dirs_csv.empty() || !o.val_bc_manifest.empty();
    if (!want_val_bc || (o.val_bc_every <= 0 && !o.eval_at_start)) {
        return vm;
    }
    const Path vdir = o.val_bc_dir.empty() ? o.chord_bc_dir : o.val_bc_dir;
    const Path vman = o.val_bc_manifest.empty() ? o.chord_manifest : o.val_bc_manifest;
    const std::string vdir_s = vdir.string();
    const std::string vman_s = vman.string();
    const char* dp = vdir_s.c_str();
    const char* mp = vman_s.empty() ? nullptr : vman_s.c_str();
    const char* vdirs = o.val_bc_dirs_csv.empty() ? nullptr : o.val_bc_dirs_csv.c_str();
    sz val_games = 0U;
    if (vdirs == nullptr) {
        const sz hdr_val = vman.empty() ? 0U : cli::read_manifest_val_count(vman);
        val_games = (hdr_val > 0U) ? hdr_val : 1000000U;
    }
    H3BcManifestSummary sm{};
    vm.reset(h3_bc_index_corpus_filtered(dp, o.seed, val_games, mp, nullptr, vdirs, 0, &sm));
    if (!vm) {
        throw std::runtime_error(
            std::string("ppo_val_bc h3_bc_index_corpus_filtered failed: ") + h3_bc_last_error()
        );
    }
    if (sm.val_count == 0U) {
        throw std::runtime_error("ppo_val_bc found 0 validation games");
    }
    return vm;
}

void run_val_bc(const H3BcManifest* m, const O& o, const PP& a, Run& r, U3 g, cudaStream_t s) {
    const bool ev = o.val_bc_every > 0 && g[2] % static_cast<u64>(o.val_bc_every) == 0U;
    if (m == nullptr || !(g[2] == 0U ? o.eval_at_start : ev)) {
        return;
    }
    V71BcOptions vo{};
    tie(vo.assets_dir, vo.eval_precision, vo.seed, vo.val_decisions) =
        tuple{o.tables_dir, o.eval_precision, o.seed, 65536U};
    const auto vr = run_v71_bc_validation_mjai(m, a, r, vo, s);
    std::print(
        R"({{"event":"ppo_val_bc","arch":"v7.1","generation":{},"done_generations":{})",
        g[0],
        g[0]
    );
    std::print(R"(,"opt_step":{})", g[1]);
    jf("val_ce", vr.ce_loss, "val_top1", vr.top1_acc, "val_top3", vr.top3_acc);
    jf("val_entropy", vr.entropy, "val_discard_top1", vr.discard_top1);
    jf("val_call_f1", vr.call_f1, "val_riichi_f1", vr.riichi_f1, "val_value_loss", vr.value_loss);
    jf("val_brier", vr.value_brier, "val_overconf", vr.overconf);
    jf("val_logit_max_abs", vr.logit_max_abs, "val_b1_loss", vr.b1_loss);
    jf("val_b2a_loss", vr.b2a_loss, "val_b2b_loss", vr.b2b_loss);
    jf("g1_min_head_std", vr.g1_min_head_std, "g1_min_head_mean", vr.g1_min_head_mean);
    jf("g1_max_head_mean", vr.g1_max_head_mean);
    std::println(R"(,"g1_dead_heads":{},"elapsed_ms":{:.2f}}})", vr.g1_dead_heads, vr.elapsed_ms);
    (void)std::fflush(stdout);
}
#endif

std::unique_ptr<PP> clone_p(const PP& x, cudaStream_t s) {
    auto p = std::make_unique<PP>(x.config(), x.precision());
    StreamSyncGuard unwind_sync(s);
    cuda_check(cudaMemcpyAsync(p->f32_base(), x.f32_base(), x.total_numel() * 4U, kD2D, s), "cp");
    if (p->precision() == PrecisionMode::Bf16Sr) {
        p->sync_bf16_from_f32(false, 0ULL, 0U, s);
    }
    unwind_sync.disarm();
    return p;
}

void warm_priv(const PP& act, PP& pr, u64 sd, cudaStream_t s) {
    pr.init_seeded(sd, s);
    std::array<std::vector<float>, 2> hv;
    act.copy_f32_to_host(hv[0], s);
    pr.copy_f32_to_host(hv[1], s);
    const auto& as = act.specs();
    for (const auto& sp : pr.specs()) {
        auto* d = hv[1].data() + sp.offset_elems;
        if (sp.name.starts_with("critic.priv_") || sp.name.starts_with("critic.out_4c.")) {
            std::fill_n(d, sp.numel, 0.0F);
            continue;
        }
        const auto it = std::ranges::find(as, sp.name, &V71ParamSpec::name);
        if (it != as.end() && it->numel == sp.numel) {
            std::copy_n(hv[0].data() + it->offset_elems, sp.numel, d);
        }
    }
    pr.copy_f32_from_host(hv[1], s);
    if (pr.precision() == PrecisionMode::Bf16Sr) {
        pr.sync_bf16_from_f32(false, 0ULL, 0U, s);
    }
}

void emit_start(const O& o, const V71CheckpointMeta& m, sz np, double s3i, u64 sg, u64 os) {
    const auto& bi = get_build_info();
    const char* onm = (o.optimizer == OptimizerKind::MuonClipPion) ? "muon" : "adamw";
    const char* ep = precision_mode_name(o.eval_precision);
    const char* gsha = (bi.git_sha != nullptr) ? bi.git_sha : "unknown";
    const int ccap = std::max(compute_safe_cand_cap(std::min(o.minibatch, 256)), o.minibatch * 20);
    std::print(R"({{"event":"ppo_start","arch":"v7.1","git_dirty":{})", bi.git_dirty);
    std::print(R"(,"git_sha":{},"precision":"{}")", json_escape(gsha), m.precision);
    std::print(R"(,"optimizer":"{}","binary_sha256":"{}")", onm, compute_self_binary_sha256());
    std::print(R"(,"init_ckpt":{},"phase_idx":{})", json_escape(m.parent_ckpt_path), o.phase_idx);
    std::print(R"(,"init_ckpt_sha256":"{}","eval_precision":"{}")", m.parent_ckpt_sha256, ep);
    std::print(R"(,"anchor_ckpt_sha256":"{}","param_count":{})", m.anchor_ckpt_sha256, np);
    std::print(R"(,"seed":{},"start_gen":{},"start_opt_step":{})", o.seed, sg, os);
    std::print(R"(,"priv_critic":{},"score3_w_norm_init":{:.6f})", o.enable_priv_critic, s3i);
    sz i = 0U;
    for (sz p = kF.find("--"); p != std::string_view::npos; p = kF.find("--", p + 2U), ++i) {
        std::string k(kF.substr(p + 2U, kF.find(' ', p) - p - 2U));
        std::ranges::replace(k, '-', '_');
        if (i < 11U && i != 0U && i != 3U && i != 4U) {
            std::print(R"(,"{}":{})", k, json_escape((o.*kPM[i / 4U][i % 4U]).string()));
        } else if (i >= 11U && i < 31U) {
            std::print(R"(,"{}":{})", k, o.*kIM[(i - 11U) / 4U][(i - 11U) % 4U]);
        } else if (i >= 31U && i < 69U) {
            std::print(R"(,"{}":{:.6f})", k, double{o.*kFM[(i - 31U) / 5U][(i - 31U) % 5U]});
        } else if (i >= 69U && i < 75U) {
            const bool bv = o.*kBM[(i - 69U) / 4U][(i - 69U) % 4U];
            std::print(R"(,"{}":{})", (i == 69U) ? "use_cispo" : k, bv);
        }
    }
    std::print(
        R"(,"total_generations":{},"val_bc_dirs":{},"crn_round_wall_key":{},"cand_cap":{})",
        o.total_generations,
        json_escape(o.val_bc_dirs_csv),
        o.crn_group > 1,
        ccap
    );
    std::println(R"(,"run_id":{},"raw_argv":{}}})", json_escape(o.run_id), m.cli_argv_json);
    (void)std::fflush(stdout);
}

void emit_gen(const double* f, const u64* u, const WeightDiagOut& w, u64 dg, bool sv) {
    auto dv = [](double a, double d) noexcept {
        return (d > 0.0) ? (a / d) : 0.0;
    };
    const double aw = f[kRlMetActiveWeight];
    const double ar = f[kRlMetActorRows];
    const double cw = f[kRlMetCriticWeight];
    const auto sd = static_cast<double>(u[2]);
    const auto bd = static_cast<double>(u[1]);
    std::print(R"({{"event":"ppo_gen","arch":"v7.1","generation":{},"updates":{})", dg, u[2]);
    std::print(R"(,"done_generations":{},"eff_lr":{:.8g},"saved_ckpt":{})", dg, f[37], sv);
    std::print(R"(,"lambda":{:.3f},"lambda_sp":{:.3f},"lambda_lg":{:.3f})", f[35], f[35], f[36]);
    std::print(R"(,"ep0_init_kl":{:.6e},"ep0_pre_opt_kl":{:.6e})", f[38], f[38]);
    jf("policy_loss", dv(f[0], aw), "value_loss", dv(f[1], cw), "exact_anchor_kl", dv(f[2], aw));
    jf("anchor_kl_rev", dv(f[2], aw), "anchor_kl_fwd", dv(f[30], aw));
    jf("anchor_kl_jsd", dv(f[31], aw), "adamw_l2_snr", f[55]);
    jf("exact_ema_kl", dv(f[4], aw), "exact_anchor_kl_gt05", dv(f[3], ar), "grad_norm", f[41]);
    jf("clip_fraction", dv(f[6], ar), "clip_hi_frac", dv(f[7], ar), "clip_lo_frac", dv(f[8], ar));
    jf("ent_disc", dv(f[11], f[12]), "ent_call", dv(f[13], f[14]), "ent_riichi", dv(f[15], f[16]));
    jf("ent_kan", dv(f[28], f[29]), "ent_alpha_disc", f[57], "ent_alpha_call", f[58]);
    jf("ent_alpha_riichi", f[59], "grad_clip_frac", dv(static_cast<double>(u[0]), sd));
    jf("critic_ev", f[44], "critic_ev_east", f[45], "critic_ev_s4", f[46], "critic_bias", f[47]);
    jf("score_net_win_cos", w.score_net_win_cos, "crn_beta_sp1", f[53], "crn_beta_lg1", f[54]);
    jf("crn_beta_sp", f[53], "crn_beta_lg", f[54], "ratio_min", f[39]);
    jf("ratio_max", f[40], "grad_norm_max", f[43], "g1_min_head_std", f[50], "elapsed_ms", f[56]);
    jf("sp_critic_bias", f[48], "lg_critic_bias", f[49], "critic_ce_loss", f[51]);
    jf("b1_loss", dv(f[32], bd), "b2a_loss", dv(f[33], bd), "b2b_loss", dv(f[34], bd));
    jf("enc_win_cos", w.enc_win_cos, "ent_alpha_kan", f[60], "score3_w_norm", w.score3_w_norm);
    jf("critic_hl_loss", f[52], "grad_norm_mean", dv(f[42], sd));
    jf("win_choice_prob", dv(f[17], f[18]), "enc_l2_snr", w.enc_l2_snr);
    std::print(R"(,"g1_dead_heads":{},"nonfinite_skips":{},"sp_games":{})", u[3], u[7], u[4]);
    std::print(R"(,"cand_cap_overflow_dec":{},"cand_cap_max_cands":{})", u[8], u[16]);
    std::print(R"(,"decisions":{},"lg_games":{})", u[6], u[5]);
    std::print(R"(,"opt_step":{},"archive_overflow":{},"grp_samples":{})", u[9], u[15], u[11]);
    std::print(R"(,"critic_steps":{},"critic_skips":{},"pfsp_pool_size":{})", u[13], u[14], u[10]);
    std::println(R"(,"critic_only":{}}})", u[12] != 0U);
    std::print(
        R"({{"event":"ppo_weight_diag","arch":"v7.1","generation":{},"done_generations":{},"opt_step":{})",
        dg,
        dg,
        u[9]
    );
    jf("enc_l2_snr", w.enc_l2_snr, "enc_win_cos", w.enc_win_cos, "enc_rel_drift", w.enc_rel_drift);
    jf("enc_win_step", w.enc_win_step, "score_net_win_cos", w.score_net_win_cos);
    jf("score3_w_norm", w.score3_w_norm, "ln_gamma_min", w.ln_gamma_min);
    jf("ln_gamma_max", w.ln_gamma_max, "attnres_q_max_abs", w.attnres_q_max_abs);
    jf("w2d_rms", w.w2d_rms, "w2d_max_rms", w.w2d_max_rms, "w2d_enc_l2", w.w2d_enc_l2);
    jf("w2d_scorer_l2", w.w2d_scorer_l2, "w2d_critic_l2", w.w2d_critic_l2);
    jf("w2d_belief_l2", w.w2d_belief_l2);
    std::println(R"(,"adamw_l2_snr":{:.6f}}})", f[55]);
    (void)std::fflush(stdout);
}

void emit_eval(
    std::string_view t,
    u64 dg,
    u64 os,
    const ER& ev,
    bool ib,
    bool has_best,
    const double* m3
) {
    const EvalResult& c = ev.core;
    const double orc = ev.cand_opp_riichi_call_rate;
    const double ro = ev.ref_opp_riichi_call_rate;
    auto ja4 = [](const char* k, const std::array<double, 4>& v) {
        std::print(R"(,"{}":[{:.6f},{:.6f},{:.6f},{:.6f}])", k, v[0], v[1], v[2], v[3]);
    };
    std::print(
        R"({{"event":"ppo_eval","arch":"v7.1","tier":"{}","generation":{},"done_generations":{})",
        t,
        dg,
        dg
    );
    std::print(R"(,"wall_blocks":{},"completed_hanchan":{})", c.wall_blocks, c.completed_hanchan);
    std::print(R"(,"opt_step":{},"ci_95":[{:.6f},{:.6f}])", os, c.ci_low, c.ci_high);
    std::print(
        R"(,"pt10_ci_95":[{:.6f},{:.6f}],"is_best":{},"promoted":{})",
        c.pt10_ci_low,
        c.pt10_ci_high,
        ib,
        ib
    );
    jf("rank_delta", c.rank_delta, "d_star_phoenix", c.d_star_phoenix, "dWin", ev.d_win);
    jf("delta_pt_7d", c.delta_pt_7d, "delta_pt_9d", c.delta_pt_9d, "dHoujuu", ev.d_houjuu);
    jf("candidate_mean_rank", c.candidate_mean_rank, "delta_pt_10d", c.delta_pt_10d);
    jf("prev_best_delta_pt_10d", m3[1], "fixed_vs_rotated_gap", m3[2]);
    if (has_best) {
        jf("best_delta_pt_10d", m3[0]);
    } else {
        std::print(R"(,"best_delta_pt_10d":null)");
    }
    ja4("cand_fuuro_by_round", ev.cand_fuuro_by_round);
    ja4("ref_fuuro_by_round", ev.ref_fuuro_by_round);
    std::print(R"(,"combat":{{"cand_win_per_game":{:.6f})", ev.cand_win_per_game);
    jf("ref_win_per_game", ev.ref_win_per_game, "cand_houjuu_per_game", c.cand_houjuu_per_game);
    jf("ref_houjuu_per_game", c.ref_houjuu_per_game, "cand_riichi_rate", c.cand_riichi_rate);
    jf("cand_call_rate", c.cand_call_rate, "cand_opp_riichi_call_rate", orc);
    std::println(R"(,"ref_opp_riichi_call_rate":{:.6f}}},"elapsed_ms":{:.2f}}})", ro, c.elapsed_ms);
    (void)std::fflush(stdout);
}

}  // namespace

extern "C" void h3_v71_critic_diag(const float* ov, const void* up, int n, float lam, double* f) {
    const auto nd = static_cast<sz>(n);
    const auto* u8p = static_cast<const std::uint8_t*>(up);
    std::array<std::array<double, 5>, 6> a{};
    const float lam_lg = (f[36] > 0.0) ? static_cast<float>(f[36]) : lam;
    for (sz d = 0U; d < nd; ++d) {
        if (const auto wt = double{ov[nd * 8U + d]}; wt > 0.0) {
            const float* po = ov + d * 4U;
            const float* pr = ov + (nd + d) * 4U;
            const bool is_lg = (u8p[nd * 2U + d] & kStepFlagIsLeague) != 0U;
            const float ld = is_lg ? lam_lg : lam;
            const double t = double{GM::centered_utility({pr[0], pr[1], pr[2], pr[3]}, ld)};
            const double e = double{GM::centered_utility({po[0], po[1], po[2], po[3]}, ld)} - t;
            const std::array<double, 5> dv{wt, wt * t, wt * t * t, wt * e, wt * e * e};
            const sz rb = (u8p[nd + d] < 4U) ? 1U : ((u8p[nd + d] >= 7U) ? 2U : 5U);
            for (const sz i : {sz{0U}, is_lg ? sz{4U} : sz{3U}, rb}) {
                for (sz k = 0U; k < 5U; ++k) {
                    a[i][k] += dv[k];
                }
            }
        }
    }
    for (sz i = 0U; i < 3U; ++i) {
        if (const double w = a[i][0]; w > 1.0e-9) {
            const double vt = std::max(a[i][2] / w - (a[i][1] / w) * (a[i][1] / w), 1.0e-12);
            f[44U + i] = 1.0 - std::max(a[i][4] / w - (a[i][3] / w) * (a[i][3] / w), 0.0) / vt;
        }
        const auto& b = a[(i == 0U) ? 0U : (i + 2U)];
        f[47U + i] = (b[0] > 0.0) ? (b[3] / b[0]) : 0.0;
    }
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
        if (a == "--arch") {
            const auto val = req(args, i, a);
            if (val != "v7.1") {
                throw std::invalid_argument(
                    "unsupported --arch for v7.1 ppo (expected v7.1): " + std::string(val)
                );
            }
            continue;
        }
        if (a == "--v71" || a == "--arch=v7.1" || match_opt(args, i, o)) {
            continue;
        }
        if (a == "--tables" || a == "--run-id") {
            (a == "--tables" ? o.tables_dir : o.run_id) = std::string(req(args, i, a));
        } else if (a == "--val-bc-dirs") {
            o.val_bc_dirs_csv = std::string(req(args, i, a));
        } else if (a == "--total-generations") {
            o.total_generations = pnum<int>(req(args, i, a), a);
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
    if (o.chord_coef > 0.0F) {
        throw std::invalid_argument(
            "--chord-coef > 0 is not yet implemented in v7.1 PPO (would be a silent no-op)"
        );
    }
    const mahcu::TableSet tb = cli::load_mahcu_tables(o.tables_dir);
    cudaStream_t raw_s = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&raw_s, cudaStreamNonBlocking), "ppo stream");
    const std::unique_ptr<CUstream_st, decltype(&del_stream)> sg(raw_s, &del_stream);
    const V71CheckpointMeta imeta = read_v71_checkpoint_meta(o.init_path);
    const u64 sgen = (o.reset_opt || !imeta.bc_state_json.empty()) ? 0ULL : imeta.updates;
    const std::string isha = compute_file_sha256(o.init_path);
    const std::string asha = o.anchor_ckpt.empty() ? isha : compute_file_sha256(o.anchor_ckpt);
    PP act(imeta.config, o.precision);
    V71OptimState ao(act);
    load_v71_checkpoint(o.init_path, act, o.reset_opt ? nullptr : &ao, nullptr, raw_s);
    auto ld = [&](const Path& p, bool ok) {
        return ok ? load_v71_checkpoint_new(p, o.precision, nullptr, raw_s) : clone_p(act, raw_s);
    };
    auto anc = ld(o.anchor_ckpt, !o.anchor_ckpt.empty());
    auto ema = clone_p(act, raw_s);
    std::array<std::unique_ptr<PP>, 2> pr{};
    std::unique_ptr<V71OptimState> po;
    if (o.enable_priv_critic) {
        V71ModelConfig pc = act.config();
        tie(pc.is_priv_critic, pc.enable_belief_heads) = tuple{true, false};
        pr[0] = std::make_unique<PP>(pc, o.precision);
        warm_priv(act, *pr[0], derive_seed(o.seed, "v71/priv", 0U), raw_s);
        pr[1] = clone_p(*pr[0], raw_s);
        po = std::make_unique<V71OptimState>(*pr[0]);
    }
    // Syncs `raw_s` before po/pr/ema/anc/ao/act destroy if setup throws before `final_sync`.
    const StreamSyncGuard setup_sync(raw_s);
    V71CrnEmaState crn_ema{};
    V71AdaptiveEntropyState ent{};
    ent.init_from_options(o);
    V71CriticReplayFifo cfifo(o.critic_replay_gens);
    const V71PpoCompanionRefs crefs{ema.get(), pr[0].get(), pr[1].get(), po.get(), &crn_ema, &ent};
    (void)load_v71_ppo_companions(o.init_path, crefs, o.reset_opt, raw_s);
    GM grp;
    if (!o.grp_path.empty()) {
        grp.load_h3grp1(o.grp_path);
    }
    const Path lstats = o.league_dir.empty() ? Path{} : (o.league_dir / "league_stats.json");
    V71PfspPool pl(o.league_dir, o.precision);
    pl.register_anchor(o.anchor_ckpt.empty() ? o.init_path : o.anchor_ckpt, anc.get());
    pl.scan_directory();
    pl.load_stats_json(lstats);
    const int crn = std::max(1, o.crn_group);
    int lg = std::clamp(static_cast<int>(std::lround(double{o.league_frac} * o.games)), 0, o.games);
    const int rem = o.games - lg;
    const int sp =
        (rem >= crn) ? ((rem / crn) * crn) : ((o.league_frac < 1.0F && o.games >= crn) ? crn : 0);
    lg = o.games - sp;
    Run run;
    std::array<void*, 13> pt{&act, anc.get(), ema.get(), pr[0].get(), pr[1].get(), &ao, po.get()};
    tie(pt[7], pt[8], pt[9], pt[10], pt[11], pt[12]) =
        tuple{&grp, &pl, &run, &crn_ema, &ent, &cfifo};
    using CtxP = std::unique_ptr<void, decltype(&h3_v71_ppo_del)>;
    const CtxP ctx(h3_v71_ppo_new(&o, &tb.view, raw_s, sp, lg, pt.data()), &h3_v71_ppo_del);
    std::string avj = "[";
    for (sz i = 0U; i < o.raw_argv.size(); ++i) {
        avj += (i > 0U ? "," : "") + json_escape(o.raw_argv[i]);
    }
    V71CheckpointMeta bm{};
    tie(bm.config, bm.has_rng, bm.rng_seed) = tuple{act.config(), true, o.seed};
    tie(bm.run_id, bm.phase_idx, bm.cli_argv_json) = tuple{o.run_id, o.phase_idx, avj + ']'};
    bm.lineage_json = append_resume_lineage_json(imeta.lineage_json, o.phase_idx, sgen, isha);
    tie(bm.parent_ckpt_path, bm.parent_ckpt_sha256) = tuple{o.init_path.string(), isha};
    tie(bm.anchor_ckpt_sha256, bm.precision) = tuple{asha, precision_mode_name(o.precision)};
    WeightDyn wdyn;
    emit_start(o, bm, act.total_numel(), wdyn.init(act, raw_s), sgen, ao.step());
    auto save_m = [&](const Path& p, u64 dg, bool ho) {
        tie(bm.updates, bm.opt_step, bm.has_optimizer) = tuple{dg, ao.step(), ho};
        save_v71_checkpoint(p, act, ho ? &ao : nullptr, bm, raw_s);
        if (ho) {
            save_v71_ppo_companions(p, crefs, bm, raw_s);
            pl.save_stats_json(lstats);
        }
    };
    const bool loaded_best = !o.best_out.empty() && is_v71_checkpoint(o.best_out);
    auto pbest = ld(o.best_out, loaded_best);
    // Declared AFTER all device-owning objects so `raw_s` ALWAYS syncs before any GpuArena /
    // CublasLtContext destructor runs on normal return or exception unwind.
    const StreamSyncGuard final_sync(raw_s);
    double best_pt = -1.0e30;
    bool has_best = loaded_best;
    bool best_pt_ready = !loaded_best;
    auto do_eval = [&](std::string_view tr, int en, int blk, int g1, u64 dg, const char* tag) {
        if (blk > 0 && en > 0 && g1 % en == 0) {
            const auto ep = o.eval_precision;
            const int cb = o.eval_cohort_blocks;
            auto evf = [&](const PP& cand, const PP& ref, const char* tg2, u64 k) {
                const u64 sd = derive_seed(o.seed, tg2, k);
                return evaluate_v71_paired_gpu(tb.view, cand, ref, run, blk, sd, ep, cb, raw_s);
            };
            if (has_best && !best_pt_ready) {
                best_pt = evf(*pbest, *anc, "v71/eval/resumed_best", sgen).core.delta_pt_10d;
                best_pt_ready = true;
            }
            const auto ev = evf(act, *anc, tag, dg);
            std::array<double, 3> m3{has_best ? best_pt : 0.0, 0.0, 0.0};
            if (tr == "tier2_audit") {
                m3[1] = evf(act, *pbest, "v71/eval/prev_best", dg).core.delta_pt_10d;
                m3[2] =
                    evf(act, *anc, "v71/eval/fixed", 0U).core.delta_pt_10d - ev.core.delta_pt_10d;
            }
            const bool sig = ev.core.has_ci ? (ev.core.ci_high < 0.0) : (ev.core.rank_delta < 0.0);
            // ci_high < 0 => cand > anchor
            const bool ib = sig && (!has_best || ev.core.delta_pt_10d > best_pt);
            if (ib) {
                has_best = true;
                best_pt_ready = true;
                tie(best_pt, m3[0]) = tuple{ev.core.delta_pt_10d, ev.core.delta_pt_10d};
                pbest = clone_p(act, raw_s);
                if (!o.best_out.empty()) {
                    save_m(o.best_out, dg, true);
                }
            }
            emit_eval(tr, dg, ao.step(), ev, ib, has_best, m3.data());
        }
    };
#ifdef HYDRA3_HAS_BC_RUST
    const auto vm = open_val_bc_manifest(o);
    run_val_bc(vm.get(), o, act, run, {sgen, ao.step(), 0U}, raw_s);
#endif
    do_eval("tier1_anchor", o.eval_at_start ? 1 : 0, o.eval_tier1_blocks, 0, sgen, "v71/eval/t1");
    const u64 tg = std::max(
        sgen + static_cast<u64>(std::max(1, o.generations)),
        static_cast<u64>(std::max(0, o.total_generations))
    );
    std::array<double, 64> f64{};
    std::array<u64, 17> u64v{};
    for (int gi = 0; gi < o.generations; ++gi) {
        const int g1 = gi + 1;
        const std::array<u64, 2> gr{sgen + static_cast<u64>(gi), tg};
        const u64 dg = gr[0] + 1U;
        const auto t0 = cli::Clock::now();
        HardwareSampler hw(dg, o.telemetry);
        h3_v71_ppo_run(ctx.get(), gi, gr.data(), f64.data(), u64v.data());
        hw.stop();
        const auto ws = wdyn.update(act, raw_s);
        f64[55] = compute_v71_adamw_momentum_snr(act, ao, raw_s);
        f64[56] = cli::elapsed_ms(t0, cli::Clock::now());
        std::copy_n(ent.alpha.begin(), 4U, f64.data() + 57U);
        const bool sv = (g1 == o.generations) || (o.save_every > 0 && g1 % o.save_every == 0);
        if (sv) {
            save_m(o.out_path, dg, true);
        }
        if (!o.league_dir.empty() && o.snapshot_every > 0 && g1 % o.snapshot_every == 0) {
            std::filesystem::create_directories(o.league_dir);
            const bool is_ms = (dg % 50U == 0U) || (g1 % (o.snapshot_every * 5) == 0);
            const auto fname = is_ms ? std::format("ms_gen_{:05d}.safetensors", dg)
                                     : std::format("gen_{:05d}.safetensors", dg);
            const auto spp = o.league_dir / fname;
            save_m(spp, dg, false);
            pl.register_snapshot(spp, dg, is_ms);
            pl.save_stats_json(lstats);
        }
        emit_gen(f64.data(), u64v.data(), ws, dg, sv);
#ifdef HYDRA3_HAS_BC_RUST
        run_val_bc(vm.get(), o, act, run, {dg, ao.step(), static_cast<u64>(g1)}, raw_s);
#endif
        do_eval("tier1_anchor", o.eval_every, o.eval_tier1_blocks, g1, dg, "v71/eval/t1");
        do_eval("tier2_audit", o.eval_tier2_every, o.eval_tier2_blocks, g1, dg, "v71/eval/t2");
    }
    return 0;
}

}  // namespace hydra3::v71
