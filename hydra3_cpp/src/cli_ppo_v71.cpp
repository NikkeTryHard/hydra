#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <format>
#include <limits>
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
#include "hydra3/device_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "v71_ppo_internal.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71 {

namespace {

using O = V71PpoOptions;
using PP = V71PolicyParams;
using Run = V71PolicyRunner;
using GM = V71GrpMarkovTable;
using sz = std::size_t;
using u64 = std::uint64_t;
using U3 = std::array<u64, 3>;
using Path = std::filesystem::path;
using cli::json_escape;
using ppo_detail::V71PpoGenMetrics;
using ppo_detail::V71PpoStepRefs;
using ppo_detail::V71PpoStepRunner;
using ppo_detail::V71PpoWeightDiag;
using std::tie;
using std::tuple;

constexpr auto kD2D = cudaMemcpyDeviceToDevice;

#ifdef HYDRA3_HAS_BC_RUST
template <class... Ts>
void jf(const char* k, double v, Ts... r) {
    std::print(R"(,"{}":{:.6f})", k, v);
    if constexpr (sizeof...(r) > 0U) {
        jf(r...);
    }
}
#endif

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

void fill_weight_health(const PP& p, const float* ep, V71PpoWeightDiag& out) noexcept {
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

    V71PpoWeightDiag update(const PP& p, cudaStream_t s) {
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
        V71PpoWeightDiag out{};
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

[[nodiscard]] V71CheckpointMeta build_ppo_base_meta(
    const V71PpoOptions& o,
    const V71CheckpointMeta& imeta,
    const V71ModelConfig& cfg,
    u64 sgen,
    const std::string& isha,
    const std::string& asha
) {
    std::string avj = "[";
    for (sz i = 0U; i < o.raw_argv.size(); ++i) {
        avj += (i > 0U ? "," : "") + json_escape(o.raw_argv[i]);
    }
    V71CheckpointMeta bm{};
    tie(bm.config, bm.has_rng, bm.rng_seed) = tuple{cfg, true, o.seed};
    tie(bm.run_id, bm.phase_idx, bm.cli_argv_json) = tuple{o.run_id, o.phase_idx, avj + ']'};
    bm.lineage_json = append_resume_lineage_json(imeta.lineage_json, o.phase_idx, sgen, isha);
    tie(bm.parent_ckpt_path, bm.parent_ckpt_sha256) = tuple{o.init_path.string(), isha};
    tie(bm.anchor_ckpt_sha256, bm.precision) = tuple{asha, precision_mode_name(o.precision)};
    return bm;
}

struct PpoEvalTracker {
    double best_pt = -1.0e30;
    bool has_best = false;
    bool best_pt_ready = true;
    std::unique_ptr<PP> pbest;
};

struct PpoEvalTierSpec {
    std::string_view tier;
    int every = 0;
    int blocks = 0;
    bool is_start = false;
    u64 dg = 0ULL;
    const char* tag = "";
};

template <class SaveFn>
void run_ppo_eval_tier(
    const V71PpoOptions& o,
    const mahcu::Tables& tbv,
    const PP& act,
    const PP& eval_ref,
    const V71OptimState& ao,
    Run& run,
    cudaStream_t raw_s,
    PpoEvalTracker& trk,
    const SaveFn& save_m,
    const PpoEvalTierSpec& sp
) {
    const bool due =
        sp.is_start ? (sp.every > 0) : (sp.every > 0 && (sp.dg % static_cast<u64>(sp.every) == 0U));
    if (sp.blocks <= 0 || !due) {
        return;
    }
    auto evf = [&](const PP& cand, const PP& ref, const char* tg2, u64 k) {
        return evaluate_v71_paired_gpu(
            tbv,
            cand,
            ref,
            run,
            sp.blocks,
            derive_seed(o.seed, tg2, k),
            o.eval_precision,
            o.eval_cohort_blocks,
            raw_s
        );
    };
    const auto ev = evf(act, eval_ref, sp.tag, sp.dg);
    if (trk.has_best && !trk.best_pt_ready) {
        // Evaluate the resumed best checkpoint on the exact same wall set as `act` (and also on
        // the fixed anchor walls) so a single unlucky fresh-wall roll cannot artificially lower
        // the promotion bar and let a weaker post-resume checkpoint overwrite best.safetensors.
        const double same_pt = evf(*trk.pbest, eval_ref, sp.tag, sp.dg).core.delta_pt_10d;
        const double fixed_pt = (std::string_view(sp.tag) == "v71/eval/fixed")
            ? same_pt
            : evf(*trk.pbest, eval_ref, "v71/eval/fixed", 0U).core.delta_pt_10d;
        trk.best_pt = std::max(same_pt, fixed_pt);
        trk.best_pt_ready = true;
    }
    std::array<double, 3> m3{trk.has_best ? trk.best_pt : 0.0, 0.0, 0.0};
    if (sp.tier == "tier2_audit") {
        m3[1] = evf(act, *trk.pbest, "v71/eval/prev_best", sp.dg).core.delta_pt_10d;
        m3[2] = evf(act, eval_ref, "v71/eval/fixed", 0U).core.delta_pt_10d - ev.core.delta_pt_10d;
    }
    const bool sig = ev.core.has_ci ? (ev.core.ci_high < 0.0) : (ev.core.rank_delta < 0.0);
    const bool ib = sig && (!trk.has_best || ev.core.delta_pt_10d > trk.best_pt);
    if (ib) {
        trk.has_best = true;
        trk.best_pt_ready = true;
        tie(trk.best_pt, m3[0]) = tuple{ev.core.delta_pt_10d, ev.core.delta_pt_10d};
        trk.pbest = clone_p(act, raw_s);
        if (!o.best_out.empty()) {
            save_m(o.best_out, sp.dg, true);
        }
    }
    ppo_detail::emit_ppo_eval_json(sp.tier, sp.dg, ao.step(), ev, ib, trk.has_best, m3);
}

void init_ppo_league_pool(
    V71PfspPool& pl,
    const V71PpoOptions& o,
    const PP* anc,
    const Path& lstats
) {
    pl.set_no_anchor_slot(o.pfsp_no_anchor_slot);
    if (!o.pfsp_no_anchor_slot) {
        pl.register_anchor(o.anchor_ckpt.empty() ? o.init_path : o.anchor_ckpt, anc);
    }
    pl.scan_directory();
    if (!o.opponent_weights_json.empty()) {
        pl.load_opponent_weights_json(o.opponent_weights_json);
    }
    pl.load_stats_json(lstats);
}

template <class SaveFn>
void maybe_update_ppo_league(
    const V71PpoOptions& o,
    V71PfspPool& pl,
    const Path& lstats,
    u64 dg,
    const SaveFn& save_m
) {
    if (!o.league_readonly && !o.league_dir.empty() && o.snapshot_every > 0 &&
        dg % static_cast<u64>(o.snapshot_every) == 0U) {
        std::filesystem::create_directories(o.league_dir);
        const bool is_ms = (dg % 50U == 0U) || (dg % static_cast<u64>(o.snapshot_every * 5) == 0U);
        const auto fname = is_ms ? std::format("ms_gen_{:05d}.safetensors", dg)
                                 : std::format("gen_{:05d}.safetensors", dg);
        const auto spp = o.league_dir / fname;
        save_m(spp, dg, false);
        pl.register_snapshot(spp, dg, is_ms);
        pl.save_stats_json(lstats);
    }
    if (!o.league_dir.empty() && o.league_rescan_every > 0 &&
        dg % static_cast<u64>(o.league_rescan_every) == 0U) {
        pl.scan_directory();
    }
}

}  // namespace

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
    if (o.num_gpus > 1) {
        return ppo_detail::cmd_ppo_v71_ddp(o);
    }
    ppo_detail::reset_v71_ppo_stop_flag();
    ppo_detail::install_v71_ppo_signal_handlers();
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
    auto eval_ref_own =
        !o.eval_ref_ckpt.empty() ? ld(o.eval_ref_ckpt, true) : std::unique_ptr<PP>{};
    const PP& eval_ref = eval_ref_own ? *eval_ref_own : *anc;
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
    const int crn = std::max(1, o.crn_group);
    int lg = std::clamp(static_cast<int>(std::lround(double{o.league_frac} * o.games)), 0, o.games);
    const int rem = o.games - lg;
    const int sp =
        (rem >= crn) ? ((rem / crn) * crn) : ((o.league_frac < 1.0F && o.games >= crn) ? crn : 0);
    lg = o.games - sp;
    std::unique_ptr<V71VrpoQHeadTrainer> vrpo;
    if (o.enable_vrpo) {
        const auto cd_vrpo = static_cast<std::uint32_t>(std::max(4096, sp * 1024 + lg * 256));
        vrpo = std::make_unique<V71VrpoQHeadTrainer>(
            o.vrpo_rank,
            cd_vrpo,
            cd_vrpo * 14U,
            derive_seed(o.seed, "v71/vrpo", 0U),
            raw_s
        );
    }
    // Syncs `raw_s` before po/pr/ema/anc/ao/act destroy if setup throws before `final_sync`.
    const StreamSyncGuard setup_sync(raw_s);
    V71CrnEmaState crn_ema{};
    V71AdaptiveEntropyState ent{};
    ent.init_from_options(o);
    V71CriticReplayFifo cfifo(o.critic_replay_gens);
    const V71PpoCompanionRefs crefs{
        ema.get(),
        pr[0].get(),
        pr[1].get(),
        po.get(),
        &crn_ema,
        o.adaptive_entropy ? &ent : nullptr,
        vrpo.get(),
    };
    (void)load_v71_ppo_companions(o.init_path, crefs, o.reset_opt, raw_s, imeta.updates);
    GM grp;
    if (!o.grp_path.empty()) {
        grp.load_h3grp1(o.grp_path);
    }
    const Path lstats = o.league_dir.empty() ? Path{} : (o.league_dir / "league_stats.json");
    V71PfspPool pl(o.league_dir, o.precision);
    init_ppo_league_pool(pl, o, anc.get(), lstats);
    Run run(query_device_profile().cublas_ws_bytes);
    const V71PpoStepRefs step_refs{
        &act,
        anc.get(),
        ema.get(),
        pr[0].get(),
        pr[1].get(),
        &ao,
        po.get(),
        &grp,
        &pl,
        &run,
        &crn_ema,
        &ent,
        &cfifo,
        vrpo.get(),
    };
    V71PpoStepRunner step_runner(o, tb.view, raw_s, sp, lg, step_refs);

    V71CheckpointMeta bm = build_ppo_base_meta(o, imeta, act.config(), sgen, isha, asha);
    WeightDyn wdyn;
    ppo_detail::emit_ppo_start_json(
        o,
        bm,
        act.total_numel(),
        wdyn.init(act, raw_s),
        sgen,
        ao.step()
    );
    auto save_m = [&](const Path& p, u64 dg, bool ho) {
        tie(bm.updates, bm.opt_step, bm.has_optimizer) = tuple{dg, ao.step(), ho};
        // Commit companions FIRST and main checkpoint LAST so latest.safetensors is an atomic barrier.
        if (ho) {
            save_v71_ppo_companions(p, crefs, bm, raw_s);
            if (!o.league_readonly) {
                pl.save_stats_json(lstats);
            }
        }
        save_v71_checkpoint(p, act, ho ? &ao : nullptr, bm, raw_s);
    };
    const bool loaded_best = !o.best_out.empty() && is_v71_checkpoint(o.best_out);
    PpoEvalTracker ev_trk{-1.0e30, loaded_best, !loaded_best, ld(o.best_out, loaded_best)};
    // Declared AFTER all device-owning objects so `raw_s` ALWAYS syncs before any GpuArena /
    // CublasLtContext destructor runs on normal return or exception unwind.
    const StreamSyncGuard final_sync(raw_s);
    auto do_eval =
        [&](std::string_view tr, int en, int blk, bool is_start, u64 dg, const char* tag) {
            run_ppo_eval_tier(
                o,
                tb.view,
                act,
                eval_ref,
                ao,
                run,
                raw_s,
                ev_trk,
                save_m,
                {tr, en, blk, is_start, dg, tag}
            );
        };
#ifdef HYDRA3_HAS_BC_RUST
    const auto vm = open_val_bc_manifest(o);
    run_val_bc(vm.get(), o, act, run, {sgen, ao.step(), 0U}, raw_s);
#endif
    do_eval(
        "tier1_anchor",
        o.eval_at_start ? 1 : 0,
        o.eval_tier1_blocks,
        true,
        sgen,
        "v71/eval/t1"
    );
    const u64 tg = std::max(
        sgen + static_cast<u64>(std::max(1, o.generations)),
        static_cast<u64>(std::max(0, o.total_generations))
    );
    u64 last_dg = sgen;
    bool stopped_by_signal = false;
    for (int gi = 0; gi < o.generations; ++gi) {
        if (ppo_detail::v71_ppo_stop_requested()) {
            stopped_by_signal = true;
            ppo_detail::emit_ppo_done_json(
                last_dg,
                ao.step(),
                "signal",
                ppo_detail::v71_ppo_stop_signal()
            );
            break;
        }
        const int g1 = gi + 1;
        const u64 cur_gen = sgen + static_cast<u64>(gi);
        const u64 dg = cur_gen + 1U;
        last_dg = dg;
        const auto t0 = cli::Clock::now();
        HardwareSampler hw(dg, o.telemetry);
        V71PpoGenMetrics metrics{};
        step_runner.run_generation(gi, cur_gen, tg, metrics);
        hw.stop();
        const V71PpoWeightDiag ws = wdyn.update(act, raw_s);
        metrics.adamw_l2_snr = compute_v71_adamw_momentum_snr(act, ao, raw_s);
        metrics.elapsed_ms = cli::elapsed_ms(t0, cli::Clock::now());
        for (sz k = 0U; k < 4U; ++k) {
            metrics.ent_alpha[k] = double{ent.alpha[k]};
        }
        const bool stop_now = ppo_detail::v71_ppo_stop_requested();
        const bool sv = stop_now || (g1 == o.generations) ||
            (o.save_every > 0 && dg % static_cast<u64>(o.save_every) == 0U);
        if (sv) {
            save_m(o.out_path, dg, true);
        }
        maybe_update_ppo_league(o, pl, lstats, dg, save_m);
        ppo_detail::emit_ppo_gen_json(metrics, ws, dg, sv);
        if (stop_now) {
            stopped_by_signal = true;
            ppo_detail::emit_ppo_done_json(
                dg,
                ao.step(),
                "signal",
                ppo_detail::v71_ppo_stop_signal()
            );
            break;
        }
#ifdef HYDRA3_HAS_BC_RUST
        run_val_bc(vm.get(), o, act, run, {dg, ao.step(), dg}, raw_s);
#endif
        do_eval("tier1_anchor", o.eval_every, o.eval_tier1_blocks, false, dg, "v71/eval/t1");
        do_eval("tier2_audit", o.eval_tier2_every, o.eval_tier2_blocks, false, dg, "v71/eval/t2");
    }
    if (!stopped_by_signal) {
        ppo_detail::emit_ppo_done_json(last_dg, ao.step(), "completed", 0);
    }
    return 0;
}

}  // namespace hydra3::v71
