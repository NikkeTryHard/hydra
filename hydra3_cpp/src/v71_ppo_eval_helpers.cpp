#include "v71_ppo_eval_helpers.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "v71_host_common.hpp"

namespace hydra3::v71::ppo_detail {
namespace {

using sz = std::size_t;

[[nodiscard]] double vec_l2(const float* a, const float* b, sz n) noexcept {
    double s = 0.0;
    for (sz i = 0U; i < n; ++i) {
        const double d = double{a[i]} - ((b != nullptr) ? double{b[i]} : 0.0);
        s += d * d;
    }
    return std::sqrt(s);
}

[[nodiscard]] double step_cos(
    const float* c,
    const float* p,
    std::vector<float>& pd,
    sz n,
    double& s2
) {
    pd.resize(n, 0.0F);
    std::array<double, 3> a{};
    for (sz i = 0U; i < n; ++i) {
        const double d = double{c[i]} - double{p[i]};
        const auto y = double{pd[i]};
        pd[i] = static_cast<float>(d);
        a[0] += d * y;
        a[1] += d * d;
        a[2] += y * y;
    }
    s2 = a[1];
    return (a[1] * a[2] > 1.0e-36) ? (a[0] / std::sqrt(a[1] * a[2])) : 0.0;
}

#ifdef HYDRA3_HAS_BC_RUST
template <class... Ts>
void print_jf(const char* k, double v, Ts... rest) {
    std::print(R"(,"{}":{:.6f})", k, v);
    if constexpr (sizeof...(rest) > 0U) {
        print_jf(rest...);
    }
}
#endif

}  // namespace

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

    const auto wu = static_cast<sz>(std::max(1, world));
    sp_out.assign(wu, 0);
    lg_out.assign(wu, 0);
    // Shard self-play in integer CRN-group units so no CRN twin group splits across GPUs.
    const int sp_blocks = sp_tot / crn;
    for (sz r = 0U; r < wu; ++r) {
        const int b0 = static_cast<int>((static_cast<sz>(sp_blocks) * r) / wu);
        const int b1 = static_cast<int>((static_cast<sz>(sp_blocks) * (r + 1U)) / wu);
        sp_out[r] = (b1 - b0) * crn;
    }
    const int lg_blocks = lg_tot / crn;
    const int lg_rem = lg_tot - lg_blocks * crn;
    for (sz r = 0U; r < wu; ++r) {
        const int b0 = static_cast<int>((static_cast<sz>(lg_blocks) * r) / wu);
        const int b1 = static_cast<int>((static_cast<sz>(lg_blocks) * (r + 1U)) / wu);
        lg_out[r] = (b1 - b0) * crn + ((r == 0U) ? lg_rem : 0);
    }
}

void copy_ppo_param_d2d(V71PolicyParams& dst, const V71PolicyParams& src, cudaStream_t stream) {
    cuda_check(
        cudaMemcpyAsync(
            dst.f32_base(),
            src.f32_base(),
            src.total_numel() * sizeof(float),
            cudaMemcpyDeviceToDevice,
            stream
        ),
        "ppo cp param"
    );
    if (dst.precision() == PrecisionMode::Bf16Sr) {
        dst.sync_bf16_from_f32(false, 0ULL, 0U, stream);
    }
}

std::unique_ptr<V71PolicyParams> clone_ppo_param(const V71PolicyParams& src, cudaStream_t stream) {
    auto out = std::make_unique<V71PolicyParams>(src.config(), src.precision());
    StreamSyncGuard unwind_sync(stream);
    copy_ppo_param_d2d(*out, src, stream);
    unwind_sync.disarm();
    return out;
}

void warm_priv_from_actor(
    const V71PolicyParams& actor,
    V71PolicyParams& priv,
    std::uint64_t seed,
    cudaStream_t stream
) {
    priv.init_seeded(seed, stream);
    std::array<std::vector<float>, 2> hv;
    actor.copy_f32_to_host(hv[0], stream);
    priv.copy_f32_to_host(hv[1], stream);
    const auto& as = actor.specs();
    for (const auto& sp : priv.specs()) {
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
    priv.copy_f32_from_host(hv[1], stream);
    if (priv.precision() == PrecisionMode::Bf16Sr) {
        priv.sync_bf16_from_f32(false, 0ULL, 0U, stream);
    }
}

V71CheckpointMeta build_ppo_base_meta(
    const V71PpoOptions& opt,
    const V71CheckpointMeta& init_meta,
    const V71ModelConfig& cfg,
    std::uint64_t start_gen,
    const std::string& init_sha,
    const std::string& anchor_sha
) {
    std::string avj = "[";
    for (sz i = 0U; i < opt.raw_argv.size(); ++i) {
        avj += (i > 0U ? "," : "") + cli::json_escape(opt.raw_argv[i]);
    }
    V71CheckpointMeta bm{};
    bm.config = cfg;
    bm.has_rng = true;
    bm.rng_seed = opt.seed;
    bm.run_id = opt.run_id;
    bm.phase_idx = opt.phase_idx;
    bm.cli_argv_json = avj + ']';
    bm.lineage_json =
        append_resume_lineage_json(init_meta.lineage_json, opt.phase_idx, start_gen, init_sha);
    bm.parent_ckpt_path = opt.init_path.string();
    bm.parent_ckpt_sha256 = init_sha;
    bm.anchor_ckpt_sha256 = anchor_sha;
    bm.precision = precision_mode_name(opt.precision);
    return bm;
}

void fill_ppo_weight_health(
    const V71PolicyParams& params,
    const float* host_weights,
    V71PpoWeightDiag& out
) noexcept {
    const auto& specs = params.specs();
    const sz n_specs = specs.size();
    const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
    const sz n_th = (params.total_numel() >= 1048576U) ? std::min<sz>(static_cast<sz>(hw), 8U) : 1U;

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
            const float* ptr = host_weights + sp.offset_elems;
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

const float* PpoWeightDyn::copy_weights_pinned(const V71PolicyParams& params, cudaStream_t stream) {
    const sz n = params.total_numel();
    if (!h_pin || h_pin->size() < n) {
        h_pin = std::make_unique<cli::PinnedBuffer<float>>(n);
    }
    cuda_check(
        cudaMemcpyAsync(
            h_pin->data(),
            params.f32_base(),
            n * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "ppo wdyn d2h"
    );
    cuda_check(cudaStreamSynchronize(stream), "ppo wdyn sync");
    return h_pin->data();
}

double PpoWeightDyn::init(const V71PolicyParams& params, cudaStream_t stream) {
    const auto& sp = params.specs();
    const auto& id = params.ids();
    if (id.final_norm >= 0 && id.score1_w >= 0 && id.score3_w >= 0) {
        const auto& fn = sp[static_cast<sz>(id.final_norm)];
        const auto& s1 = sp[static_cast<sz>(id.score1_w)];
        const auto& s3 = sp[static_cast<sz>(id.score3_w)];
        en = fn.offset_elems + fn.numel;
        so = s1.offset_elems;
        sn = s3.offset_elems + s3.numel - s1.offset_elems;
        s3o = s3.offset_elems;
        s3n = s3.numel;
    }
    const float* ep = copy_weights_pinned(params, stream);
    e0.assign(ep, ep + en);
    sprev.assign(ep + so, ep + so + sn);
    e0n = std::max(vec_l2(e0.data(), nullptr, en), 1.0e-12);
    eh.push_back(e0);
    return vec_l2(ep + s3o, nullptr, s3n);
}

V71PpoWeightDiag PpoWeightDyn::update(const V71PolicyParams& params, cudaStream_t stream) {
    const float* ep = copy_weights_pinned(params, stream);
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
    const double c1 = step_cos(ep + so, sprev.data(), psd, sn, s2);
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
    out.score3_w_norm = vec_l2(ep + s3o, nullptr, s3n);
    fill_ppo_weight_health(params, ep, out);
    return out;
}

#ifdef HYDRA3_HAS_BC_RUST
BcManifestPtr open_ppo_val_bc_manifest(const V71PpoOptions& opt) {
    BcManifestPtr vm(nullptr, h3_bc_manifest_free);
    const bool want =
        !opt.val_bc_dir.empty() || !opt.val_bc_dirs_csv.empty() || !opt.val_bc_manifest.empty();
    if (!want || (opt.val_bc_every <= 0 && !opt.eval_at_start)) {
        return vm;
    }
    const std::filesystem::path vdir = opt.val_bc_dir.empty() ? opt.chord_bc_dir : opt.val_bc_dir;
    const std::filesystem::path vman =
        opt.val_bc_manifest.empty() ? opt.chord_manifest : opt.val_bc_manifest;
    const std::string vdir_s = vdir.string();
    const std::string vman_s = vman.string();
    const char* mp = vman_s.empty() ? nullptr : vman_s.c_str();
    const char* vdirs = opt.val_bc_dirs_csv.empty() ? nullptr : opt.val_bc_dirs_csv.c_str();
    sz val_games = 0U;
    if (vdirs == nullptr) {
        const sz hdr_val = vman.empty() ? 0U : cli::read_manifest_val_count(vman);
        val_games = (hdr_val > 0U) ? hdr_val : 1000000U;
    }
    H3BcManifestSummary sm{};
    vm.reset(
        h3_bc_index_corpus_filtered(vdir_s.c_str(), opt.seed, val_games, mp, nullptr, vdirs, 0, &sm)
    );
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

void emit_ppo_val_bc_json(
    std::uint64_t generation,
    std::uint64_t opt_step,
    const V71BcEvalResult& vr
) {
    std::print(
        R"({{"event":"ppo_val_bc","arch":"v7.1","generation":{},"done_generations":{})",
        generation,
        generation
    );
    std::print(R"(,"opt_step":{})", opt_step);
    print_jf("val_ce", vr.ce_loss, "val_top1", vr.top1_acc, "val_top3", vr.top3_acc);
    print_jf("val_entropy", vr.entropy, "val_discard_top1", vr.discard_top1);
    print_jf("val_call_f1", vr.call_f1, "val_riichi_f1", vr.riichi_f1);
    print_jf("val_value_loss", vr.value_loss, "val_brier", vr.value_brier);
    print_jf("val_overconf", vr.overconf, "val_logit_max_abs", vr.logit_max_abs);
    print_jf("val_b1_loss", vr.b1_loss, "val_b2a_loss", vr.b2a_loss, "val_b2b_loss", vr.b2b_loss);
    print_jf("g1_min_head_std", vr.g1_min_head_std, "g1_min_head_mean", vr.g1_min_head_mean);
    print_jf("g1_max_head_mean", vr.g1_max_head_mean);
    std::println(R"(,"g1_dead_heads":{},"elapsed_ms":{:.2f}}})", vr.g1_dead_heads, vr.elapsed_ms);
    (void)std::fflush(stdout);
}
#endif

}  // namespace hydra3::v71::ppo_detail
