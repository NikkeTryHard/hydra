#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <print>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "cli_common.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli {

void record_ppo_generation(
    const std::filesystem::path& record_path,
    std::uint64_t generation,
    int total_generations,
    int games,
    const std::vector<std::uint64_t>& lane_seeds,
    mahcu::CudaBatch& batch,
    const RolloutArchiveBuffers& arch,
    std::uint64_t total_decisions,
    std::uint64_t total_candidates,
    cudaStream_t train_stream
) {
    std::vector<std::int32_t> h_sc(static_cast<std::size_t>(games) * 4U);
    std::vector<std::uint8_t> h_rk(static_cast<std::size_t>(games) * 4U);
    batch.download_outcomes(h_sc.data(), h_rk.data());
    std::vector<hydra3::H3CorpGameRecord> recs(static_cast<std::size_t>(games));
    for (int g = 0; g < games; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        recs[gu].seed = lane_seeds[gu];
        for (int s = 0; s < 4; ++s) {
            recs[gu].scores[s] = h_sc[gu * 4U + static_cast<std::size_t>(s)];
            recs[gu].ranks[s] = h_rk[gu * 4U + static_cast<std::size_t>(s)];
        }
    }
    const auto rec_dst = generation_record_path(record_path, generation, total_generations);
    hydra3::write_h3corp_from_gpu(
        rec_dst,
        arch.corp,
        total_decisions,
        total_candidates,
        recs,
        train_stream
    );
}

namespace {

struct Span {
    std::size_t begin = 0U;
    std::size_t end = 0U;
};

struct GroupStats {
    double rel_drift = 0.0;
    double win_step = 0.0;
    double win_cos = 0.0;
    double cur_norm = 0.0;
};

struct TensorEntry {
    std::string name;
    Span sp{};
    bool is_critic = false;
};

struct TensorDrift {
    std::string name;
    double rel_drift = 0.0;
    double win_step = 0.0;
    double win_cos = 0.0;
    double cur_norm = 0.0;
};

void download_params_f32(
    const hydra3::PolicyParams& params,
    std::vector<float>& dst,
    cudaStream_t stream
) {
    const std::size_t n = params.padded_numel();
    dst.resize(n);
    hydra3::cuda_check(
        cudaMemcpyAsync(
            dst.data(),
            params.fp32_base(),
            n * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "weight_diag params D2H"
    );
    hydra3::cuda_check(cudaStreamSynchronize(stream), "weight_diag params sync");
}

GroupStats compute_group_stats(
    std::span<const Span> spans,
    const std::vector<float>& anch_w,
    const std::vector<float>& prev_w,
    const std::vector<float>& prev_delta,
    const std::vector<float>& cur_w,
    bool has_prev_delta
) noexcept {
    double n0_sq = 0.0;
    double d_anch_sq = 0.0;
    double d_win_sq = 0.0;
    double d_prev_sq = 0.0;
    double dot = 0.0;
    double cur_sq = 0.0;

    for (const Span& sp : spans) {
        for (std::size_t k = sp.begin; k < sp.end; ++k) {
            const auto w0 = static_cast<double>(anch_w[k]);
            const auto wp = static_cast<double>(prev_w[k]);
            const auto wc = static_cast<double>(cur_w[k]);
            const double da = wc - w0;
            const double dw = wc - wp;
            n0_sq += w0 * w0;
            cur_sq += wc * wc;
            d_anch_sq += da * da;
            d_win_sq += dw * dw;
            if (has_prev_delta) {
                const auto dp = static_cast<double>(prev_delta[k]);
                d_prev_sq += dp * dp;
                dot += dw * dp;
            }
        }
    }

    GroupStats out{};
    const double denom_n0 = (n0_sq > 1e-12) ? std::sqrt(n0_sq) : 1.0;
    out.rel_drift = std::sqrt(d_anch_sq) / denom_n0;
    out.win_step = std::sqrt(d_win_sq) / denom_n0;
    out.cur_norm = std::sqrt(cur_sq);
    if (has_prev_delta && d_win_sq > 1e-24 && d_prev_sq > 1e-24) {
        out.win_cos = dot / std::sqrt(d_win_sq * d_prev_sq);
    }
    return out;
}

int parse_encoder_block_idx(std::string_view name) noexcept {
    constexpr std::string_view kPrefix = "encoder.blocks.";
    if (!name.starts_with(kPrefix)) {
        return -1;
    }
    const std::string_view rest = name.substr(kPrefix.size());
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0U) {
        return -1;
    }
    int idx = 0;
    for (const char ch : rest.substr(0U, dot)) {
        if (ch < '0' || ch > '9') {
            return -1;
        }
        idx = idx * 10 + (ch - '0');
        if (idx > 64) {
            return -1;
        }
    }
    return idx;
}

}  // namespace

struct PpoWeightDiagTracker::Impl {
    std::size_t numel = 0U;
    std::vector<float> anch_w;
    std::vector<float> prev_w;
    std::vector<float> prev_delta;
    std::vector<float> cur_w;
    bool has_prev_delta = false;

    std::vector<Span> enc_spans;
    std::vector<Span> attn_res_spans;
    std::vector<Span> scorer_spans;
    std::vector<Span> score_net_spans;
    std::vector<Span> score3_w_spans;
    std::vector<Span> critic_spans;
    std::vector<Span> weights_2d_spans;
    std::vector<Span> biases_spans;
    std::vector<Span> norms_spans;
    std::vector<Span> emb_spans;
    std::vector<std::vector<Span>> enc_block_spans;
    std::vector<TensorEntry> tensors;

    Impl(
        const hydra3::PolicyParams& init_params,
        const hydra3::PolicyParams& anchor_params,
        cudaStream_t stream
    )
        : numel(init_params.padded_numel()),
          enc_block_spans(static_cast<std::size_t>(std::max(init_params.config().depth, 0))) {
        if (anchor_params.padded_numel() != numel) {
            throw std::invalid_argument("PpoWeightDiagTracker anchor parameter count mismatch");
        }
        download_params_f32(anchor_params, anch_w, stream);
        if (init_params.fp32_base() == anchor_params.fp32_base()) {
            prev_w = anch_w;
        } else {
            download_params_f32(init_params, prev_w, stream);
        }
        prev_delta.assign(numel, 0.0F);
        cur_w.resize(numel);

        for (const auto& spec : init_params.specs()) {
            const Span sp{spec.offset_elems, spec.offset_elems + spec.numel};
            const std::string_view n = spec.name;
            const bool is_critic = n.starts_with("critic.net.");
            tensors.push_back(TensorEntry{spec.name, sp, is_critic});
            if (n == "encoder.attn_res.query") {
                attn_res_spans.push_back(sp);
            } else if (n.starts_with("encoder.")) {
                enc_spans.push_back(sp);
                const int blk = parse_encoder_block_idx(n);
                if (blk >= 0 && std::cmp_less(blk, enc_block_spans.size())) {
                    enc_block_spans[static_cast<std::size_t>(blk)].push_back(sp);
                }
            } else if (n.starts_with("scorer.")) {
                scorer_spans.push_back(sp);
            } else if (n.starts_with("score.net.")) {
                score_net_spans.push_back(sp);
                if (n == "score.net.3.weight") {
                    score3_w_spans.push_back(sp);
                }
            } else if (is_critic) {
                critic_spans.push_back(sp);
            }

            if (!is_critic) {
                const bool is_bias = n.ends_with(".bias");
                const bool is_norm = !is_bias &&
                    (n.contains("norm_") || n.contains(".fuse.0.") || n.contains("score.net.0."));
                const bool is_emb = !is_bias &&
                    (n.contains("encoder.roles.") || n == "scorer.descriptor.kind.weight" ||
                     n == "encoder.attn_res.query" || n == "scorer.descriptor.null_seat" ||
                     n == "scorer.descriptor.null_tile");
                if (is_bias) {
                    biases_spans.push_back(sp);
                } else if (is_norm) {
                    norms_spans.push_back(sp);
                } else if (is_emb) {
                    emb_spans.push_back(sp);
                } else if (spec.shape.size() >= 2U) {
                    weights_2d_spans.push_back(sp);
                }
            }
        }
    }
};

PpoWeightDiagTracker::PpoWeightDiagTracker(
    const hydra3::PolicyParams& init_params,
    const hydra3::PolicyParams& anchor_params,
    cudaStream_t stream
)
    : impl_(std::make_unique<Impl>(init_params, anchor_params, stream)) {}

PpoWeightDiagTracker::~PpoWeightDiagTracker() = default;

void PpoWeightDiagTracker::report(
    const hydra3::PolicyParams& params,
    std::uint64_t done_gens,
    std::uint32_t opt_step,
    cudaStream_t stream
) {
    if (params.padded_numel() != impl_->numel) {
        return;
    }
    download_params_f32(params, impl_->cur_w, stream);
    auto stats = [&](const std::vector<Span>& sp) {
        return compute_group_stats(
            sp,
            impl_->anch_w,
            impl_->prev_w,
            impl_->prev_delta,
            impl_->cur_w,
            impl_->has_prev_delta
        );
    };
    const GroupStats enc = stats(impl_->enc_spans);
    const GroupStats ares = stats(impl_->attn_res_spans);
    const GroupStats sc = stats(impl_->scorer_spans);
    const GroupStats snet = stats(impl_->score_net_spans);
    const GroupStats s3 = stats(impl_->score3_w_spans);
    const GroupStats crt = stats(impl_->critic_spans);
    const GroupStats w2d = stats(impl_->weights_2d_spans);
    const GroupStats b_st = stats(impl_->biases_spans);
    const GroupStats n_st = stats(impl_->norms_spans);
    const GroupStats e_st = stats(impl_->emb_spans);

    double enc_blk_max = 0.0;
    int enc_blk_max_idx = -1;
    for (std::size_t blk = 0U; blk < impl_->enc_block_spans.size(); ++blk) {
        const GroupStats bs = stats(impl_->enc_block_spans[blk]);
        if (bs.rel_drift > enc_blk_max) {
            enc_blk_max = bs.rel_drift;
            enc_blk_max_idx = static_cast<int>(blk);
        }
    }

    std::vector<TensorDrift> top_drifts;
    top_drifts.reserve(impl_->tensors.size());
    for (const auto& t : impl_->tensors) {
        if (t.is_critic) {
            continue;
        }
        const GroupStats ts = compute_group_stats(
            std::span<const Span>(&t.sp, 1U),
            impl_->anch_w,
            impl_->prev_w,
            impl_->prev_delta,
            impl_->cur_w,
            impl_->has_prev_delta
        );
        top_drifts.push_back(
            TensorDrift{t.name, ts.rel_drift, ts.win_step, ts.win_cos, ts.cur_norm}
        );
    }
    const std::size_t keep_n = std::min<std::size_t>(top_drifts.size(), 5U);
    std::ranges::partial_sort(
        top_drifts,
        top_drifts.begin() + static_cast<std::ptrdiff_t>(keep_n),
        [](const TensorDrift& a, const TensorDrift& b) {
            return a.rel_drift > b.rel_drift;
        }
    );

    for (std::size_t k = 0U; k < impl_->numel; ++k) {
        impl_->prev_delta[k] = impl_->cur_w[k] - impl_->prev_w[k];
        impl_->prev_w[k] = impl_->cur_w[k];
    }
    impl_->has_prev_delta = true;

    std::print(
        R"({{"event":"ppo_weight_diag","ts_unix":{},"generation":{},"opt_step":{},"enc_rel_drift":{:.6f},"enc_win_step":{:.6f},"enc_win_cos":{:.6f},"attn_res_rel_drift":{:.6f},"attn_res_win_cos":{:.6f},"scorer_rel_drift":{:.6f},"scorer_win_cos":{:.6f},"score_net_rel_drift":{:.6f},"score_net_win_cos":{:.6f},"score3_w_norm":{:.6f},"critic_rel_drift":{:.6f},"critic_win_cos":{:.6f},"weights_2d_rel_drift":{:.6f},"biases_rel_drift":{:.6f},"norms_rel_drift":{:.6f},"embeddings_rel_drift":{:.6f},"enc_block_max_rel_drift":{:.6f},"enc_block_max_idx":{},"top5_policy_drift":[)",
        unix_epoch_seconds(),
        done_gens,
        opt_step,
        enc.rel_drift,
        enc.win_step,
        enc.win_cos,
        ares.rel_drift,
        ares.win_cos,
        sc.rel_drift,
        sc.win_cos,
        snet.rel_drift,
        snet.win_cos,
        s3.cur_norm,
        crt.rel_drift,
        crt.win_cos,
        w2d.rel_drift,
        b_st.rel_drift,
        n_st.rel_drift,
        e_st.rel_drift,
        enc_blk_max,
        enc_blk_max_idx
    );
    for (std::size_t idx = 0U; idx < keep_n; ++idx) {
        const auto& td = top_drifts[idx];
        std::print(
            R"({}{{"name":{},"rel_drift":{:.6f},"win_step":{:.6f},"win_cos":{:.6f},"norm":{:.6f}}})",
            (idx > 0U) ? "," : "",
            json_escape(td.name),
            td.rel_drift,
            td.win_step,
            td.win_cos,
            td.cur_norm
        );
    }
    std::println("]}}");
    (void)std::fflush(stdout);
}

Fp8DiagMetrics collect_fp8_diag(
    const hydra3::kernels::Fp8DelayedScaleState& trainer_sc,
    const hydra3::kernels::Fp8DelayedScaleState* rollout_sc,
    cudaStream_t stream
) {
    Fp8DiagMetrics out{};
    if (trainer_sc.total_slots <= 0 || trainer_sc.scale == nullptr ||
        trainer_sc.amax_hist == nullptr) {
        return out;
    }
    const auto n_tot = static_cast<std::size_t>(trainer_sc.total_slots);
    const auto hist_len = static_cast<std::size_t>(hydra3::kernels::kFp8AmaxHistLen);
    std::vector<float> h_sc(n_tot, 0.0F);
    std::vector<float> h_hist(n_tot * hist_len, 0.0F);
    hydra3::cuda_check(
        cudaMemcpyAsync(
            h_sc.data(),
            trainer_sc.scale,
            n_tot * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "fp8 diag scale D2H"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(
            h_hist.data(),
            trainer_sc.amax_hist,
            n_tot * hist_len * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "fp8 diag hist D2H"
    );
    std::vector<float> h_rsc;
    const bool has_roll =
        (rollout_sc != nullptr && rollout_sc->scale != nullptr && trainer_sc.num_e4m3 > 0 &&
         rollout_sc->num_e4m3 >= trainer_sc.num_e4m3);
    if (has_roll) {
        const auto n_e4 = static_cast<std::size_t>(trainer_sc.num_e4m3);
        h_rsc.resize(n_e4, 0.0F);
        hydra3::cuda_check(
            cudaMemcpyAsync(
                h_rsc.data(),
                rollout_sc->scale,
                n_e4 * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "fp8 diag roll scale D2H"
        );
    }
    hydra3::cuda_check(cudaStreamSynchronize(stream), "fp8 diag sync");

    double e4_min = std::numeric_limits<double>::infinity();
    double e5_min = std::numeric_limits<double>::infinity();
    for (int i = 0; i < trainer_sc.total_slots; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const float sc_f = h_sc[iu];
        float max_h = 0.0F;
        bool bad_hist = false;
        for (std::size_t h = 0U; h < hist_len; ++h) {
            const float hv = h_hist[iu * hist_len + h];
            if (!std::isfinite(hv)) {
                bad_hist = true;
            } else {
                max_h = std::max(max_h, hv);
            }
        }
        if (!std::isfinite(sc_f) || sc_f <= 0.0F || bad_hist) {
            ++out.nonfinite_slots;
            continue;
        }
        if (max_h <= 0.0F) {
            continue;
        }
        const auto sc = static_cast<double>(sc_f);
        if (i < trainer_sc.num_e4m3) {
            ++out.e4m3_active_slots;
            e4_min = std::min(e4_min, sc);
            out.e4m3_scale_max = std::max(out.e4m3_scale_max, sc);
            const double sat = static_cast<double>(max_h) / (sc * 448.0);
            out.e4m3_sat_ratio_max = std::max(out.e4m3_sat_ratio_max, sat);
            if (sat > 1.0) {
                ++out.e4m3_sat_slots;
            }
            if (has_roll) {
                const float rsc_f = h_rsc[iu];
                if (!std::isfinite(rsc_f) || rsc_f <= 0.0F) {
                    ++out.nonfinite_slots;
                } else {
                    const double rel =
                        std::fabs(static_cast<double>(rsc_f) - sc) / std::max(sc, 1e-12);
                    out.rollout_scale_rel_diff_max = std::max(out.rollout_scale_rel_diff_max, rel);
                }
            }
        } else {
            ++out.e5m2_active_slots;
            e5_min = std::min(e5_min, sc);
            out.e5m2_scale_max = std::max(out.e5m2_scale_max, sc);
            const double sat = static_cast<double>(max_h) / (sc * 57344.0);
            out.e5m2_sat_ratio_max = std::max(out.e5m2_sat_ratio_max, sat);
        }
    }
    out.e4m3_scale_min = (out.e4m3_active_slots > 0) ? e4_min : 0.0;
    out.e5m2_scale_min = (out.e5m2_active_slots > 0) ? e5_min : 0.0;
    out.valid = (out.e4m3_active_slots > 0 || out.e5m2_active_slots > 0 || out.nonfinite_slots > 0);
    return out;
}

int compute_league_games(int total_games, float league_frac) noexcept {
    if (league_frac <= 0.0F || total_games <= 0) {
        return 0;
    }
    const int want = static_cast<int>(
        std::lround(static_cast<double>(total_games) * static_cast<double>(league_frac))
    );
    const int max_b = std::max(1, total_games / 4);
    const int lg_b = std::clamp((want + 2) / 4, 1, max_b);
    return lg_b * 4;
}

#ifdef HYDRA3_HAS_BC_RUST
void PpoValManifestDeleter::operator()(H3BcManifest* m) const noexcept {
    if (m != nullptr) {
        h3_bc_manifest_free(m);
    }
}

PpoValManifestPtr open_ppo_val_manifest(const PpoOptions& opt) {
    if (opt.val_bc_every <= 0 && (!opt.eval_at_start || opt.val_bc_dir.empty())) {
        return {};
    }
    const std::filesystem::path vdir = opt.val_bc_dir.empty() ? opt.chord_bc_dir : opt.val_bc_dir;
    if (vdir.empty()) {
        return {};
    }
    const std::filesystem::path vman =
        opt.val_bc_manifest.empty() ? opt.chord_manifest : opt.val_bc_manifest;
    const std::string vdir_str = vdir.string();
    const std::string vman_str = vman.string();
    const std::size_t val_games_hint =
        opt.val_bc_dirs_csv.empty() ? read_manifest_val_count(vman) : 0U;
    H3BcManifestSummary vmsum{};
    PpoValManifestPtr ptr(h3_bc_index_corpus_filtered(
        vdir_str.c_str(),
        opt.seed,
        val_games_hint,
        vman.empty() ? nullptr : vman_str.c_str(),
        nullptr,
        opt.val_bc_dirs_csv.empty() ? nullptr : opt.val_bc_dirs_csv.c_str(),
        opt.val_bc_tenhou_00a9_only ? 1 : 0,
        &vmsum
    ));
    if (ptr == nullptr) {
        throw std::runtime_error(
            std::string("val_bc h3_bc_index_corpus_filtered failed: ") + h3_bc_last_error()
        );
    }
    if (vmsum.val_count == 0U) {
        throw std::runtime_error(
            "val_bc manifest has 0 validation games (pass --val-bc-dirs or a manifest with "
            "val_paths)"
        );
    }
    return ptr;
}
#endif

}  // namespace hydra3::cli
