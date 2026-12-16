#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl.hpp"
#include "v71_ppo_internal.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71::ppo_detail {

// Shards total_games into self-play (integer CRN-group units) and league games across `world`
// ranks. For single-GPU runs (`world == 1`), sp_out[0] and lg_out[0] give the exact split.
void shard_ppo_games(
    int total_games,
    float league_frac,
    int crn_group,
    int world,
    std::vector<int>& sp_out,
    std::vector<int>& lg_out
);

void copy_ppo_param_d2d(V71PolicyParams& dst, const V71PolicyParams& src, cudaStream_t stream);

[[nodiscard]] std::unique_ptr<V71PolicyParams> clone_ppo_param(
    const V71PolicyParams& src,
    cudaStream_t stream
);

void warm_priv_from_actor(
    const V71PolicyParams& actor,
    V71PolicyParams& priv,
    std::uint64_t seed,
    cudaStream_t stream
);

[[nodiscard]] V71CheckpointMeta build_ppo_base_meta(
    const V71PpoOptions& opt,
    const V71CheckpointMeta& init_meta,
    const V71ModelConfig& cfg,
    std::uint64_t start_gen,
    const std::string& init_sha,
    const std::string& anchor_sha
);

void fill_ppo_weight_health(
    const V71PolicyParams& params,
    const float* host_weights,
    V71PpoWeightDiag& out
) noexcept;

// Tracks sliding-window encoder/scorer drift, cosine alignment, and layer-norm / weight health.
struct PpoWeightDyn {
    std::size_t en = 0U, so = 0U, sn = 0U, s3o = 0U, s3n = 0U;
    std::vector<float> e0, sprev, ped, psd;
    std::unique_ptr<cli::PinnedBuffer<float>> h_pin;
    std::deque<std::vector<float>> eh;
    std::deque<double> snorm;
    double e0n = 1.0;

    [[nodiscard]] double init(const V71PolicyParams& params, cudaStream_t stream);
    [[nodiscard]] V71PpoWeightDiag update(const V71PolicyParams& params, cudaStream_t stream);

private:
    [[nodiscard]] const float* copy_weights_pinned(
        const V71PolicyParams& params,
        cudaStream_t stream
    );
};

struct PpoEvalBestState {
    double best_pt = -1.0e30;
    bool has_best = false;
    bool best_pt_ready = true;
};

struct PpoEvalTierSpec {
    std::string_view tier;
    int every = 0;
    int blocks = 0;
    bool is_start = false;
    std::uint64_t dg = 0ULL;
    const char* tag = "";
};

template <class EvalPairFn, class OnPromoteFn>
void run_ppo_eval_tier_common(
    std::uint64_t opt_step,
    PpoEvalBestState& best,
    const PpoEvalTierSpec& sp,
    const EvalPairFn& eval_pair,
    const OnPromoteFn& on_promote
) {
    const bool due = sp.is_start
        ? (sp.every > 0)
        : (sp.every > 0 && (sp.dg % static_cast<std::uint64_t>(sp.every) == 0U));
    if (sp.blocks <= 0 || !due) {
        return;
    }
    const V71EvalResult ev =
        eval_pair(/*cand_is_best=*/false, /*ref_is_best=*/false, sp.tag, sp.dg);
    if (best.has_best && !best.best_pt_ready) {
        // Evaluate the resumed best checkpoint on the exact same wall set as `act` (and also on
        // the fixed anchor walls) so a single unlucky fresh-wall roll cannot artificially lower
        // the promotion bar and let a weaker post-resume checkpoint overwrite best.safetensors.
        const double same_pt = eval_pair(true, false, sp.tag, sp.dg).core.delta_pt_10d;
        const double fixed_pt = (std::string_view(sp.tag) == "v71/eval/fixed")
            ? same_pt
            : eval_pair(true, false, "v71/eval/fixed", 0ULL).core.delta_pt_10d;
        best.best_pt = std::max(same_pt, fixed_pt);
        best.best_pt_ready = true;
    }
    std::array<double, 3> m3{best.has_best ? best.best_pt : 0.0, 0.0, 0.0};
    if (sp.tier == "tier2_audit") {
        m3[1] = eval_pair(false, true, "v71/eval/prev_best", sp.dg).core.delta_pt_10d;
        m3[2] = eval_pair(false, false, "v71/eval/fixed", 0ULL).core.delta_pt_10d -
            ev.core.delta_pt_10d;
    }
    const bool sig = ev.core.has_ci ? (ev.core.ci_high < 0.0) : (ev.core.rank_delta < 0.0);
    const bool is_best = sig && (!best.has_best || ev.core.delta_pt_10d > best.best_pt);
    if (is_best) {
        best.has_best = true;
        best.best_pt_ready = true;
        best.best_pt = ev.core.delta_pt_10d;
        m3[0] = ev.core.delta_pt_10d;
        on_promote(sp.dg);
    }
    emit_ppo_eval_json(sp.tier, sp.dg, opt_step, ev, is_best, best.has_best, m3);
}

#ifdef HYDRA3_HAS_BC_RUST
using BcManifestPtr = std::unique_ptr<H3BcManifest, decltype(&h3_bc_manifest_free)>;

[[nodiscard]] BcManifestPtr open_ppo_val_bc_manifest(const V71PpoOptions& opt);

void emit_ppo_val_bc_json(
    std::uint64_t generation,
    std::uint64_t opt_step,
    const V71BcEvalResult& vr
);
#endif

}  // namespace hydra3::v71::ppo_detail
