#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "ppo_v71_ddp_state.hpp"
#include "v71_ppo_internal.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71 {

namespace ppo_detail {

namespace {

using O = V71PpoOptions;
using PP = V71PolicyParams;
using GM = V71GrpMarkovTable;
using sz = std::size_t;
using u64 = std::uint64_t;
using Path = std::filesystem::path;
using cli::json_escape;
using std::tie;
using std::tuple;

constexpr auto kD2D = cudaMemcpyDeviceToDevice;

int parse_env_int(const char* name, int fallback, int lo, int hi) noexcept {
    const char* const raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return fallback;
    }
    int val = fallback;
    const std::string_view sv(raw);
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
        return fallback;
    }
    return std::clamp(val, lo, hi);
}

struct ReservedSmGuard {
    int prev = 0;

    explicit ReservedSmGuard(int reserve_sms) noexcept : prev(query_h100_ddp_reserved_sms()) {
        set_h100_ddp_reserved_sms(reserve_sms);
    }

    ~ReservedSmGuard() noexcept {
        set_h100_ddp_reserved_sms(prev);
    }

    ReservedSmGuard(const ReservedSmGuard&) = delete;
    ReservedSmGuard& operator=(const ReservedSmGuard&) = delete;
    ReservedSmGuard(ReservedSmGuard&&) = delete;
    ReservedSmGuard& operator=(ReservedSmGuard&&) = delete;
};

struct ScopedPpoDevice {
    int prev = 0;
    bool active = false;

    ScopedPpoDevice() noexcept {
        if (cudaGetDevice(&prev) == cudaSuccess) {
            active = true;
        } else {
            (void)cudaGetLastError();
        }
    }

    ~ScopedPpoDevice() noexcept {
        if (active) {
            (void)cudaSetDevice(prev);
        }
    }

    ScopedPpoDevice(const ScopedPpoDevice&) = delete;
    ScopedPpoDevice& operator=(const ScopedPpoDevice&) = delete;
    ScopedPpoDevice(ScopedPpoDevice&&) = delete;
    ScopedPpoDevice& operator=(ScopedPpoDevice&&) = delete;
};

void shard_ppo_games(
    int total_games,
    float league_frac,
    int crn_group,
    int world,
    std::vector<int>& sp_out,
    std::vector<int>& lg_out
) {
    const int crn = std::max(1, crn_group);
    int lg_tot = std::clamp(
        static_cast<int>(std::lround(double{league_frac} * total_games)),
        0,
        total_games
    );
    const int rem = total_games - lg_tot;
    const int sp_tot =
        (rem >= crn) ? ((rem / crn) * crn) : ((league_frac < 1.0F && total_games >= crn) ? crn : 0);
    lg_tot = total_games - sp_tot;

    const auto wu = static_cast<sz>(world);
    sp_out.assign(wu, 0);
    lg_out.assign(wu, 0);
    // Shard self-play in integer CRN-group units so no CRN twin group splits across GPUs.
    const int sp_blocks = sp_tot / crn;
    for (sz r = 0U; r < wu; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const int b0 = static_cast<int>((static_cast<sz>(sp_blocks) * ru) / wu);
        const int b1 = static_cast<int>((static_cast<sz>(sp_blocks) * (ru + 1U)) / wu);
        sp_out[r] = (b1 - b0) * crn;
    }
    const int lg_blocks = lg_tot / crn;
    const int lg_rem = lg_tot - lg_blocks * crn;
    for (sz r = 0U; r < wu; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const int b0 = static_cast<int>((static_cast<sz>(lg_blocks) * ru) / wu);
        const int b1 = static_cast<int>((static_cast<sz>(lg_blocks) * (ru + 1U)) / wu);
        lg_out[r] = (b1 - b0) * crn + ((r == 0U) ? lg_rem : 0);
    }
}

void warm_priv_ddp(const PP& act, PP& pr, u64 sd, cudaStream_t s) {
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

void copy_param_d2d(PP& dst, const PP& src, cudaStream_t s) {
    cuda_check(
        cudaMemcpyAsync(dst.f32_base(), src.f32_base(), src.total_numel() * 4U, kD2D, s),
        "ppo ddp cp param"
    );
    if (dst.precision() == PrecisionMode::Bf16Sr) {
        dst.sync_bf16_from_f32(false, 0ULL, 0U, s);
    }
}

void fill_weight_health_ddp(const PP& p, const float* ep, V71PpoWeightDiag& out) noexcept {
    const auto& specs = p.specs();
    const sz n_specs = specs.size();
    const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
    const sz n_th = (p.total_numel() >= 1048576U) ? std::min<sz>(static_cast<sz>(hw), 8U) : 1U;

    struct Part {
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
    };

    auto eval_range = [&](sz b, sz e, Part& pt) noexcept {
        for (sz si = b; si < e; ++si) {
            const auto& sp = specs[si];
            const float* ptr = ep + sp.offset_elems;
            if ((sp.name.contains("norm") || sp.name.contains("ln")) &&
                sp.name.ends_with(".weight")) {
                for (sz i = 0U; i < sp.numel; ++i) {
                    const auto v = double{ptr[i]};
                    pt.ln_min = std::min(pt.ln_min, v);
                    pt.ln_max = std::max(pt.ln_max, v);
                    pt.has_ln = true;
                }
            }
            if (sp.name == "encoder.attn_res.query" || sp.name.contains("attn_res.query")) {
                for (sz i = 0U; i < sp.numel; ++i) {
                    pt.ar_max = std::max(pt.ar_max, std::fabs(double{ptr[i]}));
                }
            }
            if (sp.apply_wd && sp.shape.size() == 2U && sp.shape[0] >= 32U && sp.shape[1] >= 32U) {
                double sq = 0.0;
                for (sz i = 0U; i < sp.numel; ++i) {
                    const auto v = double{ptr[i]};
                    sq += v * v;
                }
                pt.tot_sq += sq;
                pt.tot_n += sp.numel;
                if (sp.numel > 0U) {
                    pt.max_rms =
                        std::max(pt.max_rms, std::sqrt(sq / static_cast<double>(sp.numel)));
                }
                if (sp.name.starts_with("belief.")) {
                    pt.bel_sq += sq;
                } else if (sp.lr_group == LrGroup::Encoder) {
                    pt.enc_sq += sq;
                } else if (sp.lr_group == LrGroup::Scorer) {
                    pt.scr_sq += sq;
                } else {
                    pt.crt_sq += sq;
                }
            }
        }
    };
    Part agg{};
    if (n_th <= 1U || n_specs < n_th) {
        eval_range(0U, n_specs, agg);
    } else {
        std::vector<Part> parts(n_th);
        {
            std::vector<std::jthread> pool;
            pool.reserve(n_th - 1U);
            for (sz t = 1U; t < n_th; ++t) {
                const sz b = (t * n_specs) / n_th;
                const sz e = ((t + 1U) * n_specs) / n_th;
                pool.emplace_back([&, b, e, t] {
                    eval_range(b, e, parts[t]);
                });
            }
            eval_range(0U, n_specs / n_th, parts[0]);
        }
        for (const Part& pt : parts) {
            if (pt.has_ln) {
                agg.ln_min = std::min(agg.ln_min, pt.ln_min);
                agg.ln_max = std::max(agg.ln_max, pt.ln_max);
                agg.has_ln = true;
            }
            agg.ar_max = std::max(agg.ar_max, pt.ar_max);
            agg.tot_sq += pt.tot_sq;
            agg.tot_n += pt.tot_n;
            agg.max_rms = std::max(agg.max_rms, pt.max_rms);
            agg.enc_sq += pt.enc_sq;
            agg.scr_sq += pt.scr_sq;
            agg.crt_sq += pt.crt_sq;
            agg.bel_sq += pt.bel_sq;
        }
    }
    out.ln_gamma_min = agg.has_ln ? agg.ln_min : 0.0;
    out.ln_gamma_max = agg.has_ln ? agg.ln_max : 0.0;
    out.attnres_q_max_abs = agg.ar_max;
    out.w2d_rms = (agg.tot_n > 0U) ? std::sqrt(agg.tot_sq / static_cast<double>(agg.tot_n)) : 0.0;
    out.w2d_max_rms = agg.max_rms;
    out.w2d_enc_l2 = std::sqrt(agg.enc_sq);
    out.w2d_scorer_l2 = std::sqrt(agg.scr_sq);
    out.w2d_critic_l2 = std::sqrt(agg.crt_sq);
    out.w2d_belief_l2 = std::sqrt(agg.bel_sq);
}

struct DdpWeightDyn {
    sz en = 0U, so = 0U, sn = 0U, s3o = 0U, s3n = 0U;
    std::vector<float> e0, sprev, ped, psd;
    std::unique_ptr<cli::PinnedBuffer<float>> h_pin;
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

    const float* copy_weights_pinned(const PP& p, cudaStream_t s) {
        const sz n = p.total_numel();
        if (!h_pin || h_pin->size() < n) {
            h_pin = std::make_unique<cli::PinnedBuffer<float>>(n);
        }
        cuda_check(
            cudaMemcpyAsync(
                h_pin->data(),
                p.f32_base(),
                n * sizeof(float),
                cudaMemcpyDeviceToHost,
                s
            ),
            "ppo ddp wdyn d2h"
        );
        cuda_check(cudaStreamSynchronize(s), "ppo ddp wdyn sync");
        return h_pin->data();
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
        const float* ep = copy_weights_pinned(p, s);
        e0.assign(ep, ep + en);
        sprev.assign(ep + so, ep + so + sn);
        e0n = std::max(l2(e0.data(), nullptr, en), 1.0e-12);
        eh.push_back(e0);
        return l2(ep + s3o, nullptr, s3n);
    }

    V71PpoWeightDiag update(const PP& p, cudaStream_t s) {
        const float* ep = copy_weights_pinned(p, s);
        ped.resize(en, 0.0F);
        const float* prev_e = eh.back().data();
        const float* win0_e = eh.front().data();
        const float* e0_ptr = e0.data();
        const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
        const sz n_th = (en >= 262144U) ? std::min<sz>(static_cast<sz>(hw), 8U) : 1U;
        std::vector<std::array<double, 5>> accs(n_th);
        auto enc_worker = [&](sz b, sz e, sz t) noexcept {
            double a0 = 0.0;
            double a1 = 0.0;
            double a2 = 0.0;
            double d0_sq = 0.0;
            double dw_sq = 0.0;
            for (sz i = b; i < e; ++i) {
                const auto ci = double{ep[i]};
                const double d = ci - double{prev_e[i]};
                const auto y = double{ped[i]};
                ped[i] = static_cast<float>(d);
                a0 += d * y;
                a1 += d * d;
                a2 += y * y;
                const double de0 = ci - double{e0_ptr[i]};
                const double dew = ci - double{win0_e[i]};
                d0_sq += de0 * de0;
                dw_sq += dew * dew;
            }
            accs[t] = {a0, a1, a2, d0_sq, dw_sq};
        };
        if (n_th <= 1U) {
            enc_worker(0U, en, 0U);
        } else {
            std::vector<std::jthread> pool;
            pool.reserve(n_th - 1U);
            const sz chunk = (en + n_th - 1U) / n_th;
            for (sz t = 1U; t < n_th; ++t) {
                const sz b = std::min(t * chunk, en);
                const sz e = std::min(b + chunk, en);
                if (b < e) {
                    pool.emplace_back(enc_worker, b, e, t);
                }
            }
            enc_worker(0U, std::min(chunk, en), 0U);
        }
        std::array<double, 5> tot{};
        for (const auto& a : accs) {
            for (sz k = 0U; k < 5U; ++k) {
                tot[k] += a[k];
            }
        }
        const double c0 = (tot[1] * tot[2] > 1.0e-36) ? (tot[0] / std::sqrt(tot[1] * tot[2])) : 0.0;
        snorm.push_back(std::sqrt(tot[1]));
        double s2 = 0.0;
        const double c1 = scos(ep + so, sprev.data(), psd, sn, s2);
        sprev.assign(ep + so, ep + so + sn);
        eh.emplace_back(ep, ep + en);
        if (snorm.size() > 10U) {
            eh.pop_front();
            snorm.pop_front();
        }
        const double pt = std::accumulate(snorm.begin(), snorm.end(), 0.0);
        const double w0 = (pt > 1e-12) ? (std::sqrt(tot[4]) / pt) : 1.0;
        V71PpoWeightDiag out{};
        out.enc_l2_snr = w0;
        out.enc_win_cos = c0;
        out.enc_rel_drift = std::sqrt(tot[3]) / e0n;
        out.enc_win_step = snorm.back();
        out.score_net_win_cos = c1;
        out.score3_w_norm = l2(ep + s3o, nullptr, s3n);
        fill_weight_health_ddp(p, ep, out);
        return out;
    }
};

#ifdef HYDRA3_HAS_BC_RUST
template <class... Ts>
void jf_ddp(const char* k, double v, Ts... r) {
    std::print(R"(,"{}":{:.6f})", k, v);
    if constexpr (sizeof...(r) > 0U) {
        jf_ddp(r...);
    }
}

std::unique_ptr<H3BcManifest, decltype(&h3_bc_manifest_free)> open_val_bc_ddp(const O& o) {
    std::unique_ptr<H3BcManifest, decltype(&h3_bc_manifest_free)> vm(nullptr, h3_bc_manifest_free);
    const bool want =
        !o.val_bc_dir.empty() || !o.val_bc_dirs_csv.empty() || !o.val_bc_manifest.empty();
    if (!want || (o.val_bc_every <= 0 && !o.eval_at_start)) {
        return vm;
    }
    const Path vdir = o.val_bc_dir.empty() ? o.chord_bc_dir : o.val_bc_dir;
    const Path vman = o.val_bc_manifest.empty() ? o.chord_manifest : o.val_bc_manifest;
    const std::string vdir_s = vdir.string();
    const std::string vman_s = vman.string();
    const char* mp = vman_s.empty() ? nullptr : vman_s.c_str();
    const char* vdirs = o.val_bc_dirs_csv.empty() ? nullptr : o.val_bc_dirs_csv.c_str();
    sz val_games = 0U;
    if (vdirs == nullptr) {
        const sz hdr_val = vman.empty() ? 0U : cli::read_manifest_val_count(vman);
        val_games = (hdr_val > 0U) ? hdr_val : 1000000U;
    }
    H3BcManifestSummary sm{};
    vm.reset(
        h3_bc_index_corpus_filtered(vdir_s.c_str(), o.seed, val_games, mp, nullptr, vdirs, 0, &sm)
    );
    if (!vm || sm.val_count == 0U) {
        throw std::runtime_error(
            std::string("ppo_ddp val_bc index failed: ") + (vm ? "0 val games" : h3_bc_last_error())
        );
    }
    return vm;
}

void run_val_bc_ddp(
    const H3BcManifest* m,
    const O& o,
    const PpoDdpShared& sh,
    std::array<u64, 3> g
) {
    const bool ev = o.val_bc_every > 0 && g[2] % static_cast<u64>(o.val_bc_every) == 0U;
    if (m == nullptr || !(g[2] == 0U ? o.eval_at_start : ev)) {
        return;
    }
    V71BcOptions vo{};
    tie(vo.assets_dir, vo.eval_precision, vo.seed, vo.val_decisions) =
        tuple{o.tables_dir, o.eval_precision, o.seed, 65536U};
    const char* const fast_env = std::getenv("HYDRA3_H100_BC_EVAL_FAST");
    const bool use_multi_h100 =
        sh.all_h100 && (sh.ranks.size() > 1U) && (fast_env == nullptr || fast_env[0] != '0');
    V71BcEvalResult vr{};
    if (use_multi_h100) {
        const sz world = sh.ranks.size();
        const sz numel = sh.ranks[0]->act->total_numel();
        sh.coll->broadcast_bytes(sh.act_f32_ptrs, numel * sizeof(float), 0, sh.train_streams);
        std::vector<const PP*> act_ptrs(world);
        std::vector<V71PolicyRunner*> runners(world);
        for (sz r = 0U; r < world; ++r) {
            cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp val_bc sync dev");
            if (sh.ranks[r]->act->bf16_base() != nullptr) {
                sh.ranks[r]->act->sync_bf16_from_f32(false, 0ULL, 0U, sh.ranks[r]->train_s);
            }
            cuda_check(cudaStreamSynchronize(sh.ranks[r]->train_s), "ppo ddp val_bc sync");
            act_ptrs[r] = sh.ranks[r]->act.get();
            runners[r] = sh.ranks[r]->runner.get();
        }
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp val_bc restore r0");
        vr = run_v71_bc_validation_mjai_h100_multi_gpu(
            m,
            act_ptrs,
            runners,
            sh.devs,
            vo,
            sh.train_streams
        );
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp val_bc restore r0 post");
    } else {
        vr = run_v71_bc_validation_mjai(
            m,
            *sh.ranks[0]->act,
            *sh.ranks[0]->runner,
            vo,
            sh.ranks[0]->train_s
        );
    }
    std::print(
        R"({{"event":"ppo_val_bc","arch":"v7.1","generation":{},"done_generations":{})",
        g[0],
        g[0]
    );
    std::print(R"(,"opt_step":{})", g[1]);
    jf_ddp("val_ce", vr.ce_loss, "val_top1", vr.top1_acc, "val_top3", vr.top3_acc);
    jf_ddp("val_entropy", vr.entropy, "val_discard_top1", vr.discard_top1);
    jf_ddp("val_call_f1", vr.call_f1, "val_riichi_f1", vr.riichi_f1);
    jf_ddp("val_value_loss", vr.value_loss, "val_brier", vr.value_brier);
    jf_ddp("val_overconf", vr.overconf, "val_logit_max_abs", vr.logit_max_abs);
    jf_ddp("val_b1_loss", vr.b1_loss, "val_b2a_loss", vr.b2a_loss, "val_b2b_loss", vr.b2b_loss);
    jf_ddp("g1_min_head_std", vr.g1_min_head_std, "g1_min_head_mean", vr.g1_min_head_mean);
    jf_ddp("g1_max_head_mean", vr.g1_max_head_mean);
    std::println(R"(,"g1_dead_heads":{},"elapsed_ms":{:.2f}}})", vr.g1_dead_heads, vr.elapsed_ms);
    (void)std::fflush(stdout);
}
#endif

void init_all_ranks_parallel(
    PpoDdpShared& sh,
    const V71ModelConfig& act_cfg,
    const V71ModelConfig* priv_cfg,
    const std::vector<int>& sp_g,
    const std::vector<int>& lg_g
) {
    const sz world = sh.devs.size();
    sh.ranks.resize(world);
    std::vector<std::exception_ptr> errs(world);
    {
        std::vector<std::jthread> ths;
        ths.reserve(world);
        for (sz r = 0U; r < world; ++r) {
            ths.emplace_back([&, r] {
                try {
                    init_ppo_ddp_rank(sh, static_cast<int>(r), act_cfg, priv_cfg, sp_g[r], lg_g[r]);
                } catch (...) {
                    errs[r] = std::current_exception();
                }
            });
        }
    }
    for (const auto& ep : errs) {
        if (ep) {
            std::rethrow_exception(ep);
        }
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp init restore r0");
}

void print_ppo_ddp_init_json(
    const V71DdpCollective& coll,
    const std::vector<int>& sp_g,
    const std::vector<int>& lg_g,
    int split_stages
) {
    auto fmt_vec = [](std::span<const int> xs) {
        std::string out = "[";
        for (sz i = 0U; i < xs.size(); ++i) {
            if (i > 0U) {
                out.push_back(',');
            }
            out += std::to_string(xs[i]);
        }
        out.push_back(']');
        return out;
    };
    std::println(
        R"({{"event":"ppo_ddp_init","world_size":{},"backend":"{}","nccl_version":{},"devices":{},"sp_games_per_rank":{},"lg_games_per_rank":{},"split_stages":{}}})",
        coll.world_size(),
        coll.backend_name(),
        coll.nccl_version(),
        fmt_vec(coll.device_ids()),
        fmt_vec(sp_g),
        fmt_vec(lg_g),
        split_stages
    );
    (void)std::fflush(stdout);
}

V71EvalResult run_ddp_paired_eval(
    const PpoDdpShared& sh,
    const std::vector<const PP*>& cands,
    const std::vector<const PP*>& refs,
    int blocks,
    u64 seed,
    PrecisionMode eval_prec,
    int cohort_blocks
) {
    std::vector<V71PolicyRunner*> runners(sh.ranks.size());
    for (sz r = 0U; r < sh.ranks.size(); ++r) {
        runners[r] = sh.ranks[r]->runner.get();
    }
    return evaluate_v71_paired_multi_gpu(
        *sh.tables,
        cands,
        refs,
        runners,
        sh.devs,
        blocks,
        seed,
        eval_prec,
        cohort_blocks,
        sh.train_streams
    );
}

[[nodiscard]] float max_param_diff_across_ranks(
    const PpoDdpShared& sh,
    const std::vector<const PP*>& params
) {
    if (params.size() < 2U || params[0] == nullptr) {
        return 0.0F;
    }
    std::vector<float> h0;
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp diff r0");
    params[0]->copy_f32_to_host(h0, sh.ranks[0]->train_s);
    float mx = 0.0F;
    std::vector<float> hr;
    for (sz r = 1U; r < params.size(); ++r) {
        if (params[r] == nullptr) {
            continue;
        }
        cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp diff rr");
        params[r]->copy_f32_to_host(hr, sh.ranks[r]->train_s);
        const sz n = std::min(h0.size(), hr.size());
        for (sz i = 0U; i < n; ++i) {
            mx = std::max(mx, std::fabs(h0[i] - hr[i]));
        }
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp diff restore r0");
    return mx;
}

void load_r0_and_init_ddp_state(
    const O& o,
    PpoDdpShared& sh,
    V71CrnEmaState& crn_ema,
    V71AdaptiveEntropyState& ent,
    const Path& lstats,
    u64 expected_updates
) {
    const sz world = sh.ranks.size();
    PpoDdpRankState& r0 = *sh.ranks[0];
    cudaStream_t s0 = r0.train_s;
    load_v71_checkpoint(o.init_path, *r0.act, o.reset_opt ? nullptr : r0.ao.get(), nullptr, s0);
    if (!o.anchor_ckpt.empty()) {
        load_v71_checkpoint(o.anchor_ckpt, *r0.anc, nullptr, nullptr, s0);
    } else {
        copy_param_d2d(*r0.anc, *r0.act, s0);
    }
    copy_param_d2d(*r0.ema, *r0.act, s0);
    if (o.enable_priv_critic) {
        warm_priv_ddp(*r0.act, *r0.pr[0], derive_seed(o.seed, "v71/priv", 0U), s0);
        copy_param_d2d(*r0.pr[1], *r0.pr[0], s0);
    }
    const V71PpoCompanionRefs crefs{
        r0.ema.get(),
        r0.pr[0].get(),
        r0.pr[1].get(),
        r0.po.get(),
        &crn_ema,
        o.adaptive_entropy ? &ent : nullptr,
        r0.vrpo.get(),
    };
    (void)load_v71_ppo_companions(o.init_path, crefs, o.reset_opt, s0, expected_updates);
    cuda_check(cudaStreamSynchronize(s0), "ppo ddp r0 load sync");
    setup_ppo_ddp_pointers_and_broadcast(
        sh,
        r0.ao->step(),
        (r0.po != nullptr) ? r0.po->step() : 0U
    );

    const Path anc_path = o.anchor_ckpt.empty() ? o.init_path : o.anchor_ckpt;
    const bool loaded_best = !o.best_out.empty() && is_v71_checkpoint(o.best_out);
    for (sz r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp pool/best dev");
        sh.ranks[r]->pool->set_no_anchor_slot(o.pfsp_no_anchor_slot);
        if (!o.pfsp_no_anchor_slot) {
            sh.ranks[r]->pool->register_anchor(anc_path, sh.ranks[r]->anc.get());
        }
        sh.ranks[r]->pool->scan_directory();
        if (!o.opponent_weights_json.empty()) {
            sh.ranks[r]->pool->load_opponent_weights_json(o.opponent_weights_json);
        }
        sh.ranks[r]->pool->load_stats_json(lstats);
        if (!o.eval_ref_ckpt.empty()) {
            sh.ranks[r]->eval_ref = load_v71_checkpoint_new(
                o.eval_ref_ckpt,
                o.precision,
                nullptr,
                sh.ranks[r]->train_s
            );
        }
        sh.ranks[r]->pbest = loaded_best
            ? load_v71_checkpoint_new(o.best_out, o.precision, nullptr, sh.ranks[r]->train_s)
            : std::make_unique<PP>(r0.act->config(), o.precision);
        if (!loaded_best) {
            copy_param_d2d(*sh.ranks[r]->pbest, *sh.ranks[r]->act, sh.ranks[r]->train_s);
        }
        cuda_check(cudaStreamSynchronize(sh.ranks[r]->train_s), "ppo ddp pbest sync");
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp pool restore r0");
}

[[nodiscard]] V71CheckpointMeta build_ddp_base_meta(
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

struct DdpEvalState {
    double best_pt = -1.0e30;
    bool has_best = false;
    bool best_pt_ready = true;
    std::vector<const PP*> act_ptrs;
    std::vector<const PP*> ref_ptrs;
    std::vector<const PP*> best_ptrs;
};

struct DdpEvalTierSpec {
    std::string_view tier;
    int every = 0;
    int blocks = 0;
    bool is_start = false;
    u64 dg = 0ULL;
    const char* tag = "";
};

template <class SaveFn>
void run_ddp_eval_tier(
    const V71PpoOptions& o,
    PpoDdpShared& sh,
    DdpEvalState& evs,
    const SaveFn& save_m,
    const DdpEvalTierSpec& sp
) {
    const bool due =
        sp.is_start ? (sp.every > 0) : (sp.every > 0 && (sp.dg % static_cast<u64>(sp.every) == 0U));
    if (sp.blocks <= 0 || !due) {
        return;
    }
    auto evf = [&](const std::vector<const PP*>& c,
                   const std::vector<const PP*>& r,
                   const char* tg2,
                   u64 k) {
        return run_ddp_paired_eval(
            sh,
            c,
            r,
            sp.blocks,
            derive_seed(o.seed, tg2, k),
            o.eval_precision,
            o.eval_cohort_blocks
        );
    };
    const auto ev = evf(evs.act_ptrs, evs.ref_ptrs, sp.tag, sp.dg);
    if (evs.has_best && !evs.best_pt_ready) {
        // Evaluate resumed best checkpoint on the same wall set as `act` and fixed anchor walls
        // so a single unlucky roll after resume cannot lower the promotion bar.
        const double same_pt = evf(evs.best_ptrs, evs.ref_ptrs, sp.tag, sp.dg).core.delta_pt_10d;
        const double fixed_pt = (std::string_view(sp.tag) == "v71/eval/fixed")
            ? same_pt
            : evf(evs.best_ptrs, evs.ref_ptrs, "v71/eval/fixed", 0U).core.delta_pt_10d;
        evs.best_pt = std::max(same_pt, fixed_pt);
        evs.best_pt_ready = true;
    }
    std::array<double, 3> m3{evs.has_best ? evs.best_pt : 0.0, 0.0, 0.0};
    if (sp.tier == "tier2_audit") {
        m3[1] = evf(evs.act_ptrs, evs.best_ptrs, "v71/eval/prev_best", sp.dg).core.delta_pt_10d;
        m3[2] = evf(evs.act_ptrs, evs.ref_ptrs, "v71/eval/fixed", 0U).core.delta_pt_10d -
            ev.core.delta_pt_10d;
    }
    const bool sig = ev.core.has_ci ? (ev.core.ci_high < 0.0) : (ev.core.rank_delta < 0.0);
    const bool ib = sig && (!evs.has_best || ev.core.delta_pt_10d > evs.best_pt);
    if (ib) {
        evs.has_best = true;
        evs.best_pt_ready = true;
        tie(evs.best_pt, m3[0]) = tuple{ev.core.delta_pt_10d, ev.core.delta_pt_10d};
        for (sz r = 0U; r < sh.devs.size(); ++r) {
            cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp promote best dev");
            copy_param_d2d(*sh.ranks[r]->pbest, *sh.ranks[r]->act, sh.ranks[r]->train_s);
            cuda_check(cudaStreamSynchronize(sh.ranks[r]->train_s), "ppo ddp best sync");
        }
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp promote restore r0");
        if (!o.best_out.empty()) {
            save_m(o.best_out, sp.dg, true);
        }
    }
    emit_ppo_eval_json(sp.tier, sp.dg, sh.ranks[0]->ao->step(), ev, ib, evs.has_best, m3);
}

}  // namespace

int cmd_ppo_v71_ddp(const V71PpoOptions& o) {
    reset_v71_ppo_stop_flag();
    install_v71_ppo_signal_handlers();
    int dev_count = 0;
    cuda_check(cudaGetDeviceCount(&dev_count), "ppo ddp dev count");
    if (o.num_gpus < 2 || o.num_gpus > dev_count) {
        throw std::invalid_argument(
            "v7.1 ppo --gpus " + std::to_string(o.num_gpus) +
            " requires 2 <= gpus <= visible CUDA devices (" + std::to_string(dev_count) + ")"
        );
    }
    const ScopedPpoDevice restore_dev;
    const auto world = static_cast<sz>(o.num_gpus);
    std::vector<int> devs(world);
    std::ranges::iota(devs, 0);
    cuda_check(cudaSetDevice(devs[0]), "ppo ddp set dev 0");

    const bool is_h100 = query_device_profile().is_h100;
    const int nccl_ctas = parse_env_int("HYDRA3_NCCL_CTAS", is_h100 ? 2 : 0, 0, 32);
    const char* nccl_lib_env = std::getenv("HYDRA3_NCCL_LIB");
    const std::string_view nccl_lib = (nccl_lib_env != nullptr) ? nccl_lib_env : std::string_view{};

    V71DdpCollective coll;
    coll.init(devs, nccl_lib, nccl_ctas);
    const int default_reserve_sms = (is_h100 && coll.uses_nccl() && nccl_ctas > 0) ? nccl_ctas : 0;
    const int reserve_sms =
        is_h100 ? parse_env_int("HYDRA3_H100_DDP_RESERVE_SMS", default_reserve_sms, 0, 32) : 0;
    const ReservedSmGuard sm_guard(reserve_sms);

    const mahcu::TableSet tb = cli::load_mahcu_tables(o.tables_dir);
    const V71CheckpointMeta imeta = read_v71_checkpoint_meta(o.init_path);
    const u64 sgen = (o.reset_opt || !imeta.bc_state_json.empty()) ? 0ULL : imeta.updates;
    const std::string isha = compute_file_sha256(o.init_path);
    const std::string asha = o.anchor_ckpt.empty() ? isha : compute_file_sha256(o.anchor_ckpt);

    std::vector<int> sp_g;
    std::vector<int> lg_g;
    shard_ppo_games(o.games, o.league_frac, o.crn_group, o.num_gpus, sp_g, lg_g);

    V71ModelConfig priv_cfg = imeta.config;
    tie(priv_cfg.is_priv_critic, priv_cfg.enable_belief_heads) = tuple{true, false};
    const V71ModelConfig* priv_cfg_ptr = o.enable_priv_critic ? &priv_cfg : nullptr;

    GM grp;
    if (!o.grp_path.empty()) {
        grp.load_h3grp1(o.grp_path);
    }
    V71CrnEmaState crn_ema{};
    V71AdaptiveEntropyState ent{};
    ent.init_from_options(o);

    PpoDdpShared sh{};
    sh.opt = &o;
    sh.tables = &tb.view;
    sh.coll = &coll;
    sh.grp = &grp;
    sh.crn_ema = &crn_ema;
    sh.ent = &ent;
    sh.devs = devs;
    init_all_ranks_parallel(sh, imeta.config, priv_cfg_ptr, sp_g, lg_g);

    const Path lstats = o.league_dir.empty() ? Path{} : (o.league_dir / "league_stats.json");
    load_r0_and_init_ddp_state(o, sh, crn_ema, ent, lstats, imeta.updates);
    PpoDdpRankState& r0 = *sh.ranks[0];
    cudaStream_t s0 = r0.train_s;
    const V71PpoCompanionRefs crefs{
        r0.ema.get(),
        r0.pr[0].get(),
        r0.pr[1].get(),
        r0.po.get(),
        &crn_ema,
        &ent,
        r0.vrpo.get(),
    };
    print_ppo_ddp_init_json(coll, sp_g, lg_g, sh.stage_plan.num_stages);

    V71CheckpointMeta bm = build_ddp_base_meta(o, imeta, r0.act->config(), sgen, isha, asha);
    DdpWeightDyn wdyn;
    emit_ppo_start_json(o, bm, r0.act->total_numel(), wdyn.init(*r0.act, s0), sgen, r0.ao->step());
    const bool loaded_best = !o.best_out.empty() && is_v71_checkpoint(o.best_out);

    auto save_m = [&](const Path& p, u64 dg, bool ho) {
        tie(bm.updates, bm.opt_step, bm.has_optimizer) = tuple{dg, r0.ao->step(), ho};
        // Commit companions FIRST and main checkpoint LAST so latest.safetensors is an atomic barrier.
        if (ho) {
            save_v71_ppo_companions(p, crefs, bm, s0);
            if (!o.league_readonly) {
                r0.pool->save_stats_json(lstats);
            }
        }
        save_v71_checkpoint(p, *r0.act, ho ? r0.ao.get() : nullptr, bm, s0);
    };

    DdpEvalState ev_st{-1.0e30, loaded_best, !loaded_best, {}, {}, {}};
    ev_st.act_ptrs.resize(world);
    ev_st.ref_ptrs.resize(world);
    ev_st.best_ptrs.resize(world);
    for (sz r = 0U; r < world; ++r) {
        ev_st.act_ptrs[r] = sh.ranks[r]->act.get();
        ev_st.ref_ptrs[r] = (sh.ranks[r]->eval_ref != nullptr) ? sh.ranks[r]->eval_ref.get()
                                                               : sh.ranks[r]->anc.get();
        ev_st.best_ptrs[r] = sh.ranks[r]->pbest.get();
    }
    auto do_eval =
        [&](std::string_view tr, int en, int blk, bool is_start, u64 dg, const char* tag) {
            run_ddp_eval_tier(o, sh, ev_st, save_m, {tr, en, blk, is_start, dg, tag});
        };

#ifdef HYDRA3_HAS_BC_RUST
    const auto vm = open_val_bc_ddp(o);
    run_val_bc_ddp(vm.get(), o, sh, {sgen, r0.ao->step(), 0U});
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
        if (v71_ppo_stop_requested()) {
            stopped_by_signal = true;
            emit_ppo_done_json(last_dg, r0.ao->step(), "signal", v71_ppo_stop_signal());
            break;
        }
        const int g1 = gi + 1;
        const u64 cur_gen = sgen + static_cast<u64>(gi);
        const u64 dg = cur_gen + 1U;
        last_dg = dg;
        const auto t0 = cli::Clock::now();
        HardwareSampler hw(dg, o.telemetry);
        V71PpoGenMetrics metrics{};
        run_ppo_ddp_generation_parallel(sh, gi, cur_gen, tg, metrics);
        hw.stop();
        const V71PpoWeightDiag ws = wdyn.update(*r0.act, s0);
        metrics.adamw_l2_snr = compute_v71_adamw_momentum_snr(*r0.act, *r0.ao, s0);
        metrics.elapsed_ms = cli::elapsed_ms(t0, cli::Clock::now());
        for (sz k = 0U; k < 4U; ++k) {
            metrics.ent_alpha[k] = double{ent.alpha[k]};
        }
        const bool stop_now = v71_ppo_stop_requested();
        const bool sv = stop_now || (g1 == o.generations) ||
            (o.save_every > 0 && dg % static_cast<u64>(o.save_every) == 0U);
        if (sv) {
            save_m(o.out_path, dg, true);
        }
        if (!o.league_readonly && !o.league_dir.empty() && o.snapshot_every > 0 &&
            dg % static_cast<u64>(o.snapshot_every) == 0U) {
            std::filesystem::create_directories(o.league_dir);
            const bool is_ms =
                (dg % 50U == 0U) || (dg % static_cast<u64>(o.snapshot_every * 5) == 0U);
            const auto fname = is_ms ? std::format("ms_gen_{:05d}.safetensors", dg)
                                     : std::format("gen_{:05d}.safetensors", dg);
            const auto spp = o.league_dir / fname;
            save_m(spp, dg, false);
            for (const auto& rp : sh.ranks) {
                rp->pool->register_snapshot(spp, dg, is_ms);
            }
            r0.pool->save_stats_json(lstats);
        }
        if (!o.league_dir.empty() && o.league_rescan_every > 0 &&
            dg % static_cast<u64>(o.league_rescan_every) == 0U) {
            for (const auto& rp : sh.ranks) {
                rp->pool->scan_directory();
            }
        }
        emit_ppo_gen_json(metrics, ws, dg, sv);
        if (stop_now) {
            stopped_by_signal = true;
            emit_ppo_done_json(dg, r0.ao->step(), "signal", v71_ppo_stop_signal());
            break;
        }
#ifdef HYDRA3_HAS_BC_RUST
        run_val_bc_ddp(vm.get(), o, sh, {dg, r0.ao->step(), dg});
#endif
        do_eval("tier1_anchor", o.eval_every, o.eval_tier1_blocks, false, dg, "v71/eval/t1");
        do_eval("tier2_audit", o.eval_tier2_every, o.eval_tier2_blocks, false, dg, "v71/eval/t2");
    }
    if (!stopped_by_signal) {
        emit_ppo_done_json(last_dg, r0.ao->step(), "completed", 0);
    }
    return 0;
}

}  // namespace ppo_detail

V71PpoDdpTestSummary run_v71_ppo_ddp_test_generation(
    const V71PpoOptions& opt,
    const mahcu::Tables& tables,
    const V71ModelConfig& cfg,
    int world_size,
    bool use_host_only_comm
) {
    if (world_size < 2) {
        throw std::invalid_argument("run_v71_ppo_ddp_test_generation requires world_size >= 2");
    }
    const ppo_detail::ScopedPpoDevice restore_dev;
    const auto wu = static_cast<std::size_t>(world_size);
    std::vector<int> devs(wu, 0);
    if (!use_host_only_comm) {
        std::ranges::iota(devs, 0);
    }
    V71DdpCollective coll;
    if (use_host_only_comm) {
        coll.init_test_host_only(devs);
    } else {
        coll.init(devs);
    }

    std::vector<int> sp_g;
    std::vector<int> lg_g;
    ppo_detail::shard_ppo_games(opt.games, opt.league_frac, opt.crn_group, world_size, sp_g, lg_g);

    V71ModelConfig priv_cfg = cfg;
    priv_cfg.is_priv_critic = true;
    priv_cfg.enable_belief_heads = false;
    const V71ModelConfig* priv_ptr = opt.enable_priv_critic ? &priv_cfg : nullptr;

    V71GrpMarkovTable grp;
    V71CrnEmaState crn_ema{};
    V71AdaptiveEntropyState ent{};
    ent.init_from_options(opt);

    ppo_detail::PpoDdpShared sh{};
    sh.opt = &opt;
    sh.tables = &tables;
    sh.coll = &coll;
    sh.grp = &grp;
    sh.crn_ema = &crn_ema;
    sh.ent = &ent;
    sh.devs = devs;
    ppo_detail::init_all_ranks_parallel(sh, cfg, priv_ptr, sp_g, lg_g);

    ppo_detail::PpoDdpRankState& r0 = *sh.ranks[0];
    r0.act->init_seeded(derive_seed(opt.seed, "v71/ddp/test_act", 0U), r0.train_s);
    ppo_detail::copy_param_d2d(*r0.anc, *r0.act, r0.train_s);
    ppo_detail::copy_param_d2d(*r0.ema, *r0.act, r0.train_s);
    if (opt.enable_priv_critic) {
        ppo_detail::warm_priv_ddp(
            *r0.act,
            *r0.pr[0],
            derive_seed(opt.seed, "v71/ddp/test_priv", 0U),
            r0.train_s
        );
        ppo_detail::copy_param_d2d(*r0.pr[1], *r0.pr[0], r0.train_s);
    }
    cuda_check(cudaStreamSynchronize(r0.train_s), "ppo ddp test init sync");
    ppo_detail::setup_ppo_ddp_pointers_and_broadcast(sh, 0U, 0U);
    for (std::size_t r = 0U; r < wu; ++r) {
        sh.ranks[r]->pool->register_anchor("anchor_test", sh.ranks[r]->anc.get());
    }

    ppo_detail::V71PpoGenMetrics m{};
    ppo_detail::run_ppo_ddp_generation_parallel(sh, 0, 0U, 4U, m);

    std::vector<const V71PolicyParams*> act_p(wu);
    std::vector<const V71PolicyParams*> ema_p(wu);
    std::vector<const V71PolicyParams*> pr_p(wu, nullptr);
    std::vector<const V71PolicyParams*> pe_p(wu, nullptr);
    for (std::size_t r = 0U; r < wu; ++r) {
        act_p[r] = sh.ranks[r]->act.get();
        ema_p[r] = sh.ranks[r]->ema.get();
        if (sh.ranks[r]->pr[0] != nullptr) {
            pr_p[r] = sh.ranks[r]->pr[0].get();
            pe_p[r] = sh.ranks[r]->pr[1].get();
        }
    }
    V71PpoDdpTestSummary out{};
    out.decisions = m.decisions;
    out.updates = m.updates;
    out.critic_steps = m.critic_steps;
    out.max_actor_weight_diff = ppo_detail::max_param_diff_across_ranks(sh, act_p);
    out.max_ema_weight_diff = ppo_detail::max_param_diff_across_ranks(sh, ema_p);
    if (opt.enable_priv_critic) {
        out.max_priv_weight_diff = ppo_detail::max_param_diff_across_ranks(sh, pr_p);
        out.max_priv_ema_weight_diff = ppo_detail::max_param_diff_across_ranks(sh, pe_p);
    }
    return out;
}

}  // namespace hydra3::v71
