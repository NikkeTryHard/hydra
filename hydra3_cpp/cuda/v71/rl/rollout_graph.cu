#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string_view>

#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"

namespace hydra3::v71 {

namespace {

constexpr std::size_t kStageAlignBytes = 256U;
constexpr std::size_t kArenaAlignBytes = 256U;
constexpr std::size_t kFieldAlignBytes = 64U;
constexpr std::size_t kDefaultCublasWsBytes = 32ULL * 1024ULL * 1024ULL;

struct StagingLayout {
    std::size_t off_tokens = 0U;
    std::size_t off_desc = 0U;
    std::size_t off_offsets = 0U;
    std::size_t off_lc = 0U;
    std::size_t off_priv = 0U;
    std::size_t off_logits = 0U;
    std::size_t off_v4 = 0U;
    std::size_t off_vhl = 0U;
    std::size_t total_bytes = 0U;
};

[[nodiscard]] StagingLayout plan_staging_layout(
    const V71ModelConfig& cfg,
    int max_batch,
    int max_cands,
    bool support_priv_critic
) noexcept {
    const auto b = static_cast<std::size_t>(max_batch);
    const auto mc = static_cast<std::size_t>(max_cands);
    const auto tw = static_cast<std::size_t>(cfg.token_width);
    const auto tok_elems = b * static_cast<std::size_t>(kTokenCount) * tw;
    const auto c_classes = static_cast<std::size_t>(cfg.critic_classes);
    const auto hl_bins = static_cast<std::size_t>(cfg.hl_gauss_bins);
    const auto priv_dim = static_cast<std::size_t>(cfg.priv_feat_dim);

    ArenaPlanner planner;
    StagingLayout layout{};
    layout.off_tokens = planner.reserve<float>(tok_elems, kStageAlignBytes);
    if (mc > 0U) {
        layout.off_desc = planner.reserve<std::int8_t>(
            mc * static_cast<std::size_t>(kActionWidth),
            kStageAlignBytes
        );
    }
    layout.off_offsets = planner.reserve<std::uint32_t>(b, kStageAlignBytes);
    layout.off_lc = planner.reserve<std::uint8_t>(b, kStageAlignBytes);
    if (support_priv_critic) {
        layout.off_priv = planner.reserve<float>(b * priv_dim, kStageAlignBytes);
    }
    if (mc > 0U) {
        layout.off_logits = planner.reserve<float>(mc, kStageAlignBytes);
    }
    layout.off_v4 = planner.reserve<float>(b * c_classes, kStageAlignBytes);
    layout.off_vhl = planner.reserve<float>(b * hl_bins, kStageAlignBytes);
    layout.total_bytes = planner.total_bytes(kArenaAlignBytes);
    return layout;
}

[[nodiscard]] std::size_t plan_priv_proj_bytes(
    const V71ModelConfig& cfg,
    int max_batch,
    bool support_priv_critic
) noexcept {
    if (!support_priv_critic) {
        return 0U;
    }
    const auto b = static_cast<std::size_t>(max_batch);
    const auto cols = static_cast<std::size_t>(std::max(cfg.width, cfg.critic_classes));
    ArenaPlanner planner;
    (void)planner.reserve<float>(b * cols, kStageAlignBytes);
    return planner.total_bytes(kArenaAlignBytes);
}

[[nodiscard]] std::size_t plan_param_set_bytes(const V71ModelConfig& cfg, PrecisionMode precision) {
    const std::size_t numel = cfg.parameter_count();
    const std::size_t f32_bytes = align_up(numel * sizeof(float), kArenaAlignBytes);
    const std::size_t bf16_bytes = (precision == PrecisionMode::Bf16Sr)
        ? align_up(numel * sizeof(__nv_bfloat16), kArenaAlignBytes)
        : 0U;
    ArenaPlanner meta_planner;
    (void)meta_planner.reserve<std::uint8_t>(numel, kFieldAlignBytes);
    (void)meta_planner.reserve<std::uint8_t>(numel, kFieldAlignBytes);
    const std::size_t meta_bytes = meta_planner.total_bytes(kArenaAlignBytes);
    return f32_bytes + bf16_bytes + meta_bytes;
}

[[nodiscard]] std::size_t plan_fwd_ws_bytes(
    const V71ModelConfig& actor_cfg,
    int max_batch,
    int max_cands,
    PrecisionMode precision,
    bool support_priv_critic
) noexcept {
    const auto b = static_cast<std::size_t>(max_batch);
    const auto bt = b * static_cast<std::size_t>(kTokenCount);
    const auto w = static_cast<std::size_t>(actor_cfg.width);
    const auto h = static_cast<std::size_t>(actor_cfg.heads);
    const auto f = static_cast<std::size_t>(actor_cfg.ff);
    const auto q_ar = static_cast<std::size_t>(actor_cfg.attnres_queries());
    const auto mc = static_cast<std::size_t>(max_cands);
    const auto ps = static_cast<std::size_t>(actor_cfg.pma_seeds);

    ArenaPlanner p;
    auto reserve_f32 = [&](std::initializer_list<std::size_t> counts) noexcept {
        for (const std::size_t n : counts) {
            (void)p.reserve<float>(n, kFieldAlignBytes);
        }
    };

    reserve_f32({
        q_ar * bt * w,
        bt * w,
        bt,
        bt * 4U * w,
        bt * w,
        bt * w,
        bt * h,
        bt * h,
        bt * w,
        bt * w,
        bt * f,
        bt * f,
        bt * w,
    });

    const bool has_scorer = (!actor_cfg.is_priv_critic && mc > 0U);
    if (has_scorer) {
        reserve_f32({
            mc * 6U * w,
            mc * w,
            mc * w,
            mc * 4U * w,
            mc * w,
            mc * w,
            mc * w,
            mc,
            mc,
        });
    }

    reserve_f32({bt * w, bt * w, b * ps * w, b * w, b * w, b * w, b * w});
    if (actor_cfg.is_priv_critic) {
        (void)p.reserve<float>(b * w, kFieldAlignBytes);
    }

    std::size_t bf16_bytes = 0U;
    if (precision == PrecisionMode::Bf16Sr) {
        const auto tw = static_cast<std::size_t>(actor_cfg.token_width);
        const std::size_t enc_max = bt * std::max({tw, w, f});
        const std::size_t sc_max = has_scorer ? (mc * 6U * w) : 0U;
        ArenaPlanner bp;
        (void)bp.reserve<__nv_bfloat16>(std::max(enc_max, sc_max), kFieldAlignBytes);
        bf16_bytes = bp.total_bytes(kArenaAlignBytes);
    }

    return p.total_bytes(kArenaAlignBytes) + bf16_bytes +
        plan_priv_proj_bytes(actor_cfg, max_batch, support_priv_critic);
}

[[nodiscard]] std::size_t plan_train_ws_bytes(
    const V71ModelConfig& actor_cfg,
    int max_batch,
    int max_cands,
    PrecisionMode precision
) noexcept {
    const auto b = static_cast<std::size_t>(max_batch);
    const auto t = static_cast<std::size_t>(kTokenCount);
    const auto bt = b * t;
    const auto w = static_cast<std::size_t>(actor_cfg.width);
    const auto h = static_cast<std::size_t>(actor_cfg.heads);
    const auto f = static_cast<std::size_t>(actor_cfg.ff);
    const auto d = static_cast<std::size_t>(actor_cfg.depth);
    const auto q_ar = static_cast<std::size_t>(actor_cfg.attnres_queries());
    const auto mc = static_cast<std::size_t>(max_cands);
    const auto ps = static_cast<std::size_t>(actor_cfg.pma_seeds);
    const auto c = static_cast<std::size_t>(actor_cfg.critic_classes);
    const auto hb = static_cast<std::size_t>(actor_cfg.hl_gauss_bins);
    const auto r = static_cast<std::size_t>(actor_cfg.belief_rank);
    const auto bo = static_cast<std::size_t>(actor_cfg.b3_outcome_classes);

    const bool has_scorer = (!actor_cfg.is_priv_critic && mc > 0U);
    const bool has_belief = (!actor_cfg.is_priv_critic && actor_cfg.enable_belief_heads);

    ArenaPlanner p;
    auto reserve_f32 = [&](std::initializer_list<std::size_t> counts) noexcept {
        for (const std::size_t n : counts) {
            (void)p.reserve<float>(n, kFieldAlignBytes);
        }
    };

    reserve_f32(
        {bt * w, bt, q_ar * bt * w, q_ar * bt * q_ar, q_ar * bt * q_ar, bt * w, bt, bt * w}
    );

    for (std::size_t l = 0U; l < d; ++l) {
        reserve_f32({
            bt * w, bt * w, bt, bt * 4U * w, bt * w, bt * w, bt * h, bt * h, bt * w, b * h * t,
            bt * w, bt * w, bt, bt * w,      bt * w, bt,     bt * f, bt * f, bt * w, bt,
        });
    }

    if (has_scorer) {
        reserve_f32({
            mc * 6U * w,
            mc * w,
            mc * w,
            mc * 4U * w,
            mc * w,
            mc * w,
            mc,
            mc * w,
            mc * w,
            mc,
            mc,
            mc,
        });
    }

    reserve_f32({
        bt * w,
        bt * w,
        b * h * ps * t,
        b * ps * w,
        b * w,
        b * w,
        b * w,
        b * w,
        b,
        b * w,
        b * c,
        b * hb,
    });

    if (has_belief) {
        reserve_f32({
            b * 34U * r,
            b * 4U * r,
            b * 34U * 4U,
            b * 3U,
            b * 34U * r,
            b * 3U * r,
            b * 3U * 34U,
            b * 2U * w,
            b * 256U,
            b * 256U,
            b * hb,
            b * bo,
        });
    }

    const std::size_t dx_tmp_elems = std::max(bt * w, b * 256U);
    const std::size_t dqgkv_elems =
        std::max(bt * 4U * w, has_belief ? (b * 75U * r) : std::size_t{0U});
    reserve_f32({
        q_ar * bt * w,
        q_ar * bt * w,
        q_ar * bt,
        dx_tmp_elems,
        dx_tmp_elems,
        dqgkv_elems,
        bt * w,
        bt * w,
        bt * f,
    });
    if (has_scorer) {
        reserve_f32({mc * 6U * w, mc * 4U * w, mc * w, mc * w});
    }
    reserve_f32({bt * w, b * ps * w, b * w, b * w});

    std::size_t bf16_bytes = 0U;
    if (precision == PrecisionMode::Bf16Sr) {
        const auto tw = static_cast<std::size_t>(actor_cfg.token_width);
        const std::size_t need_a = std::max(bt * std::max(4U * w, f), has_scorer ? (mc * w) : 0U);
        const std::size_t need_b =
            std::max(bt * std::max({tw, w, f}), has_scorer ? (mc * 6U * w) : 0U);
        ArenaPlanner bp;
        (void)bp.reserve<__nv_bfloat16>(need_a, kFieldAlignBytes);
        (void)bp.reserve<__nv_bfloat16>(need_b, kFieldAlignBytes);
        bf16_bytes = bp.total_bytes(kArenaAlignBytes);
    }

    return p.total_bytes(kArenaAlignBytes) + bf16_bytes;
}

[[nodiscard]] std::size_t plan_optim_state_bytes(const V71ModelConfig& cfg) {
    const std::size_t numel = cfg.parameter_count();
    const auto w = static_cast<std::size_t>(cfg.width);
    const auto f = static_cast<std::size_t>(cfg.ff);
    const auto ps = static_cast<std::size_t>(cfg.pma_seeds);

    auto muon_need = [](std::size_t rows, std::size_t cols) noexcept -> std::size_t {
        const std::size_t s_dim = std::min(rows, cols);
        return 2U * rows * cols + s_dim * s_dim;
    };
    std::size_t muon_scratch = 256U;
    muon_scratch = std::max(muon_scratch, muon_need(4U * w, w));
    muon_scratch = std::max(muon_scratch, muon_need(f, w));
    muon_scratch = std::max(muon_scratch, muon_need(w, ps * w));
    if (!cfg.is_priv_critic) {
        muon_scratch = std::max(muon_scratch, muon_need(w, 6U * w));
    }

    ArenaPlanner p;
    (void)p.reserve<float>(numel, kFieldAlignBytes);
    (void)p.reserve<float>(numel, kFieldAlignBytes);
    (void)p.reserve<float>(numel, kFieldAlignBytes);
    (void)p.reserve<float>(1U, kFieldAlignBytes);
    (void)p.reserve<std::uint32_t>(1U, kFieldAlignBytes);
    (void)p.reserve<float>(muon_scratch, kFieldAlignBytes);
    return p.total_bytes(kArenaAlignBytes);
}

[[nodiscard]] bool rollout_graphs_disabled_by_env() noexcept {
    const char* const env = std::getenv("HYDRA3_DISABLE_ROLLOUT_GRAPHS");
    return (env != nullptr) && (std::string_view(env) == "1");
}

// Hopper-only finer batch & candidate tiers eliminate padding waste on Stage-2 RL
// self-play (164 -> 168), PFSP sub-cohorts (23 -> 24), and B=512 ref scoring (3800 -> 4096).
[[nodiscard]] constexpr int h100_rollout_tier_for_batch(int batch) noexcept {
    constexpr std::array<int, 17> kTiers = {
        1,
        2,
        4,
        8,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        168,
        192,
        256,
        512,
        768,
        1024,
    };
    if (batch <= 0) {
        return -1;
    }
    for (std::size_t i = 0U; i < kTiers.size(); ++i) {
        if (batch <= kTiers[i]) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

[[nodiscard]] constexpr int h100_rollout_bucket_batch(int tier) noexcept {
    constexpr std::array<int, 17> kTiers = {
        1,
        2,
        4,
        8,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        168,
        192,
        256,
        512,
        768,
        1024,
    };
    if (tier < 0 || tier >= static_cast<int>(kTiers.size())) {
        return 0;
    }
    return kTiers[static_cast<std::size_t>(tier)];
}

[[nodiscard]] constexpr int h100_rollout_bucket_cands(int total_cands, int max_cands) noexcept {
    constexpr std::array<int, 12> kCands = {
        128,
        256,
        512,
        1024,
        1536,
        2048,
        3072,
        5120,
        6144,
        8192,
        10240,
        12288,
    };
    if (total_cands < 0 || max_cands <= 0 || total_cands > max_cands) {
        return 0;
    }
    const int need = std::max(total_cands, kMaxLegalCandsV71);
    for (const int c : kCands) {
        if (need <= c) {
            return std::min(c, max_cands);
        }
    }
    return max_cands;
}

template <typename EntryT>
void destroy_graph_entry(EntryT& entry) noexcept {
    if (entry.exec != nullptr) {
        (void)cudaGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
    }
}

template <typename MapT>
void destroy_graph_cache(MapT& cache) noexcept {
    for (auto& kv : cache) {
        destroy_graph_entry(kv.second);
    }
    cache.clear();
}

struct GraphEntryGuard {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    ~GraphEntryGuard() {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
        if (graph != nullptr) {
            (void)cudaGraphDestroy(graph);
        }
    }

    GraphEntryGuard() = default;
    GraphEntryGuard(const GraphEntryGuard&) = delete;
    GraphEntryGuard& operator=(const GraphEntryGuard&) = delete;
    GraphEntryGuard(GraphEntryGuard&&) = delete;
    GraphEntryGuard& operator=(GraphEntryGuard&&) = delete;
};

void stage_rollout_inputs(
    V71SharedForwardWorkspace& shared_ws,
    const V71ModelConfig& cfg,
    const V71ForwardInputs& in,
    int bucket_b,
    bool is_priv,
    cudaStream_t stream
) {
    const auto batch_sz = static_cast<std::size_t>(in.batch);
    const auto pad_b_sz = static_cast<std::size_t>(bucket_b - in.batch);
    const auto tok_row_elems =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(cfg.token_width);

    if (in.tokens_f32 != shared_ws.stage_tokens_f32()) {
        cuda_check(
            cudaMemcpyAsync(
                shared_ws.stage_tokens_f32(),
                in.tokens_f32,
                batch_sz * tok_row_elems * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "V71RolloutGraphRunner stage tokens"
        );
    }
    if (pad_b_sz > 0U) {
        cuda_check(
            cudaMemsetAsync(
                shared_ws.stage_tokens_f32() + batch_sz * tok_row_elems,
                0,
                pad_b_sz * tok_row_elems * sizeof(float),
                stream
            ),
            "V71RolloutGraphRunner zero pad tokens"
        );
    }

    if (!is_priv) {
        if (in.offsets != shared_ws.stage_offsets()) {
            cuda_check(
                cudaMemcpyAsync(
                    shared_ws.stage_offsets(),
                    in.offsets,
                    batch_sz * sizeof(std::uint32_t),
                    cudaMemcpyDeviceToDevice,
                    stream
                ),
                "V71RolloutGraphRunner stage offsets"
            );
        }
        if (in.legal_count != shared_ws.stage_legal_count()) {
            cuda_check(
                cudaMemcpyAsync(
                    shared_ws.stage_legal_count(),
                    in.legal_count,
                    batch_sz * sizeof(std::uint8_t),
                    cudaMemcpyDeviceToDevice,
                    stream
                ),
                "V71RolloutGraphRunner stage legal_count"
            );
        }
        if (pad_b_sz > 0U) {
            cuda_check(
                cudaMemsetAsync(
                    shared_ws.stage_offsets() + batch_sz,
                    0,
                    pad_b_sz * sizeof(std::uint32_t),
                    stream
                ),
                "V71RolloutGraphRunner zero pad offsets"
            );
            cuda_check(
                cudaMemsetAsync(
                    shared_ws.stage_legal_count() + batch_sz,
                    0,
                    pad_b_sz * sizeof(std::uint8_t),
                    stream
                ),
                "V71RolloutGraphRunner zero pad legal_count"
            );
        }
        if (in.total_cands > 0 && in.desc_i8 != shared_ws.stage_desc_i8()) {
            const std::size_t desc_bytes = static_cast<std::size_t>(in.total_cands) *
                static_cast<std::size_t>(kActionWidth) * sizeof(std::int8_t);
            cuda_check(
                cudaMemcpyAsync(
                    shared_ws.stage_desc_i8(),
                    in.desc_i8,
                    desc_bytes,
                    cudaMemcpyDeviceToDevice,
                    stream
                ),
                "V71RolloutGraphRunner stage desc_i8"
            );
        }
    } else {
        const auto priv_dim_sz = static_cast<std::size_t>(cfg.priv_feat_dim);
        if (in.priv_feats_f32 != shared_ws.stage_priv_f32()) {
            cuda_check(
                cudaMemcpyAsync(
                    shared_ws.stage_priv_f32(),
                    in.priv_feats_f32,
                    batch_sz * priv_dim_sz * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ),
                "V71RolloutGraphRunner stage priv_feats"
            );
        }
        if (pad_b_sz > 0U) {
            cuda_check(
                cudaMemsetAsync(
                    shared_ws.stage_priv_f32() + batch_sz * priv_dim_sz,
                    0,
                    pad_b_sz * priv_dim_sz * sizeof(float),
                    stream
                ),
                "V71RolloutGraphRunner zero pad priv_feats"
            );
        }
    }
}

void unstage_rollout_outputs(
    V71SharedForwardWorkspace& shared_ws,
    const V71ModelConfig& cfg,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out,
    bool is_priv,
    cudaStream_t stream
) {
    const auto batch_sz = static_cast<std::size_t>(in.batch);

    if (!is_priv && out.logits_out != nullptr) {
        if (in.total_cands > 0 && out.logits_out != shared_ws.stage_logits_out()) {
            cuda_check(
                cudaMemcpyAsync(
                    out.logits_out,
                    shared_ws.stage_logits_out(),
                    static_cast<std::size_t>(in.total_cands) * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ),
                "V71RolloutGraphRunner unstage logits"
            );
        }
        if (in.cand_cap > in.total_cands) {
            const auto pad_cands = static_cast<std::size_t>(in.cand_cap - in.total_cands);
            cuda_check(
                cudaMemsetAsync(
                    out.logits_out + static_cast<std::size_t>(in.total_cands),
                    0,
                    pad_cands * sizeof(float),
                    stream
                ),
                "V71RolloutGraphRunner zero pad logits"
            );
        }
    }
    if (out.value_4c_out != nullptr && out.value_4c_out != shared_ws.stage_value_4c_out()) {
        cuda_check(
            cudaMemcpyAsync(
                out.value_4c_out,
                shared_ws.stage_value_4c_out(),
                batch_sz * static_cast<std::size_t>(cfg.critic_classes) * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "V71RolloutGraphRunner unstage value_4c"
        );
    }
    if (out.value_hl_out != nullptr && out.value_hl_out != shared_ws.stage_value_hl_out()) {
        cuda_check(
            cudaMemcpyAsync(
                out.value_hl_out,
                shared_ws.stage_value_hl_out(),
                batch_sz * static_cast<std::size_t>(cfg.hl_gauss_bins) * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "V71RolloutGraphRunner unstage value_hl"
        );
    }
}

}  // namespace

V71VramBudgetBreakdown estimate_v71_rtx5070_rl_vram(
    const V71ModelConfig& cfg,
    int max_rollout_batch,
    int train_minibatch,
    int league_loaded_opps,
    PrecisionMode precision
) {
    cfg.validate();
    if (max_rollout_batch <= 0) {
        throw std::invalid_argument(
            "estimate_v71_rtx5070_rl_vram max_rollout_batch must be positive"
        );
    }
    if (train_minibatch <= 0) {
        throw std::invalid_argument(
            "estimate_v71_rtx5070_rl_vram train_minibatch must be positive"
        );
    }
    if (league_loaded_opps < 0) {
        throw std::invalid_argument(
            "estimate_v71_rtx5070_rl_vram league_loaded_opps must be non-negative"
        );
    }

    V71ModelConfig actor_cfg = cfg;
    actor_cfg.is_priv_critic = false;
    actor_cfg.validate();

    V71ModelConfig priv_cfg = cfg;
    priv_cfg.is_priv_critic = true;
    priv_cfg.enable_belief_heads = false;
    priv_cfg.validate();

    const int rollout_cands =
        std::max(max_rollout_batch * kV71GraphCandsPerDecision, kMaxLegalCandsV71);
    const int train_cands =
        std::max(train_minibatch * kV71GraphCandsPerDecision, kMaxLegalCandsV71);

    // Stage-2 RL resident parameter sets:
    //   actor + actor_ema + bc_anchor + league_loaded_opps (actor-shaped)
    //   + priv_critic + priv_ema (privileged-critic-shaped).
    const std::size_t actor_param_sets = 3U + static_cast<std::size_t>(league_loaded_opps);
    const std::size_t actor_one_bytes = plan_param_set_bytes(actor_cfg, precision);
    const std::size_t priv_one_bytes = plan_param_set_bytes(priv_cfg, precision);

    V71VramBudgetBreakdown out{};
    out.param_sets_bytes = actor_param_sets * actor_one_bytes + 2U * priv_one_bytes;
    out.shared_fwd_ws_bytes =
        plan_fwd_ws_bytes(actor_cfg, max_rollout_batch, rollout_cands, precision, true);
    out.rollout_staging_bytes =
        plan_staging_layout(actor_cfg, max_rollout_batch, rollout_cands, true).total_bytes;
    out.train_ws_bytes = plan_train_ws_bytes(actor_cfg, train_minibatch, train_cands, precision);
    out.optim_state_bytes = plan_optim_state_bytes(actor_cfg) + plan_optim_state_bytes(priv_cfg);
    out.cublas_ws_bytes = kDefaultCublasWsBytes;
    return out;
}

V71SharedForwardWorkspace::V71SharedForwardWorkspace(
    V71ModelConfig cfg,
    int max_batch,
    int max_cands,
    PrecisionMode precision,
    bool support_priv_critic,
    bool prefer_bf16_vbank_inference
)
    : cfg_(cfg),
      precision_(precision),
      max_batch_(max_batch),
      max_cands_(max_cands),
      support_priv_critic_(support_priv_critic) {
    cfg_.validate();
    if (max_batch_ <= 0) {
        throw std::invalid_argument("V71SharedForwardWorkspace max_batch must be positive");
    }
    if (max_cands_ < 0) {
        throw std::invalid_argument("V71SharedForwardWorkspace max_cands must be non-negative");
    }
    if (support_priv_critic_ && cfg_.priv_feat_dim <= 0) {
        throw std::invalid_argument("V71SharedForwardWorkspace priv_feat_dim must be positive");
    }

    V71ModelConfig actor_cfg = cfg_;
    actor_cfg.is_priv_critic = false;
    ws_ = std::make_unique<V71ForwardWorkspace>(
        actor_cfg,
        max_batch_,
        max_cands_,
        precision_,
        prefer_bf16_vbank_inference
    );

    if (support_priv_critic_) {
        priv_proj_arena_.allocate(plan_priv_proj_bytes(cfg_, max_batch_, true));
        priv_proj_buf_ = priv_proj_arena_.at<float>(0U);
    }

    const StagingLayout layout =
        plan_staging_layout(cfg_, max_batch_, max_cands_, support_priv_critic_);
    stage_arena_.allocate(layout.total_bytes);

    stg_tokens_ = stage_arena_.at<float>(layout.off_tokens);
    stg_desc_ = (max_cands_ > 0) ? stage_arena_.at<std::int8_t>(layout.off_desc) : nullptr;
    stg_offsets_ = stage_arena_.at<std::uint32_t>(layout.off_offsets);
    stg_lc_ = stage_arena_.at<std::uint8_t>(layout.off_lc);
    stg_priv_ = support_priv_critic_ ? stage_arena_.at<float>(layout.off_priv) : nullptr;
    stg_logits_ = (max_cands_ > 0) ? stage_arena_.at<float>(layout.off_logits) : nullptr;
    stg_v4_ = stage_arena_.at<float>(layout.off_v4);
    stg_vhl_ = stage_arena_.at<float>(layout.off_vhl);

    // Zero all arenas once at construction so padded graph-tier rows never expose
    // uninitialized device memory to cuBLASLt GEMMs or compute-sanitizer initcheck.
    ws_->f32_arena.zero_async(nullptr);
    ws_->bf16_arena.zero_async(nullptr);
    priv_proj_arena_.zero_async(nullptr);
    stage_arena_.zero_async(nullptr);
    cuda_check(cudaStreamSynchronize(nullptr), "V71SharedForwardWorkspace init zero sync");
}

void V71SharedForwardWorkspace::bind_for(const V71PolicyParams& params) {
    if (params.precision() != precision_) {
        throw std::invalid_argument("V71SharedForwardWorkspace::bind_for precision mismatch");
    }
    const V71ModelConfig& pc = params.config();
    if (pc.width != cfg_.width || pc.depth != cfg_.depth || pc.heads != cfg_.heads ||
        pc.ff != cfg_.ff || pc.token_width != cfg_.token_width || pc.pma_seeds != cfg_.pma_seeds ||
        pc.critic_classes != cfg_.critic_classes || pc.hl_gauss_bins != cfg_.hl_gauss_bins) {
        throw std::invalid_argument("V71SharedForwardWorkspace::bind_for model config mismatch");
    }
    if (pc.is_priv_critic) {
        if (!support_priv_critic_ || priv_proj_buf_ == nullptr) {
            throw std::invalid_argument(
                "V71SharedForwardWorkspace::bind_for privileged critic support is disabled"
            );
        }
        if (pc.priv_feat_dim != cfg_.priv_feat_dim) {
            throw std::invalid_argument(
                "V71SharedForwardWorkspace::bind_for priv_feat_dim mismatch"
            );
        }
    }

    ws_->cfg.is_priv_critic = pc.is_priv_critic;
    ws_->cfg.priv_feat_dim = pc.priv_feat_dim;
    ws_->cfg.logit_softcap = pc.logit_softcap;
    ws_->cfg.rms_eps = pc.rms_eps;
    ws_->cfg.enable_belief_heads = pc.enable_belief_heads;
    ws_->priv_proj_out = pc.is_priv_critic ? priv_proj_buf_ : nullptr;
}

V71RolloutGraphRunner::V71RolloutGraphRunner(bool enable_graphs)
    : enable_graphs_(enable_graphs && !rollout_graphs_disabled_by_env()) {}

V71RolloutGraphRunner::~V71RolloutGraphRunner() {
    destroy_graph_cache(cache_);
}

void V71RolloutGraphRunner::invalidate_all() {
    destroy_graph_cache(cache_);
}

void V71RolloutGraphRunner::invalidate_params(const V71PolicyParams& params) {
    const auto f32_addr = reinterpret_cast<std::uintptr_t>(params.f32_base());
    const auto bf16_addr = reinterpret_cast<std::uintptr_t>(params.bf16_base());
    for (auto it = cache_.begin(); it != cache_.end();) {
        const CacheKey& k = it->first;
        const bool f32_match = (f32_addr != 0U) && (k.params_ptr == f32_addr);
        const bool bf16_match = (bf16_addr != 0U) && (k.params_bf16_ptr == bf16_addr);
        if (f32_match || bf16_match) {
            destroy_graph_entry(it->second);
            it = cache_.erase(it);
        } else {
            ++it;
        }
    }
}

void V71RolloutGraphRunner::forward(
    V71PolicyRunner& runner,
    const V71PolicyParams& params,
    V71SharedForwardWorkspace& shared_ws,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out,
    cudaStream_t stream
) {
    shared_ws.bind_for(params);

    const V71ModelConfig& cfg = params.config();
    const bool is_priv = cfg.is_priv_critic;
    const bool h100_fine = query_device_profile().is_h100 && (shared_ws.max_batch() >= 32);
    const int tier =
        h100_fine ? h100_rollout_tier_for_batch(in.batch) : rollout_graph_tier_for_batch(in.batch);
    const int bucket_b =
        h100_fine ? h100_rollout_bucket_batch(tier) : rollout_graph_bucket_batch(tier);
    const int bucket_cands = is_priv
        ? 0
        : (h100_fine ? h100_rollout_bucket_cands(in.total_cands, shared_ws.max_cands())
                     : rollout_graph_bucket_cands(tier));

    const bool alias_cand_bufs = !is_priv &&
        ((in.desc_i8 != nullptr && in.desc_i8 == shared_ws.stage_desc_i8()) ||
         (out.logits_out != nullptr && out.logits_out == shared_ws.stage_logits_out()));
    const bool actor_cand_exceeded = !is_priv &&
        (bucket_cands <= 0 || bucket_cands > shared_ws.max_cands() || in.total_cands < 0 ||
         in.cand_cap < 0 || in.total_cands > in.cand_cap || in.total_cands > bucket_cands ||
         (alias_cand_bufs && in.cand_cap > shared_ws.max_cands()) || in.offsets == nullptr ||
         in.legal_count == nullptr || (in.total_cands > 0 && in.desc_i8 == nullptr));

    const bool fallback = !enable_graphs_ || stream == nullptr || stream == cudaStreamLegacy ||
        tier < 0 || bucket_b > shared_ws.max_batch() || in.tokens_f32 == nullptr ||
        actor_cand_exceeded || out.enc_final_out != nullptr ||
        (is_priv && in.priv_feats_f32 == nullptr);

    if (fallback) {
        runner.forward(params, shared_ws.workspace(), in, out, stream);
        ++stats_.eager_fallbacks;
        return;
    }

    stage_rollout_inputs(shared_ws, cfg, in, bucket_b, is_priv, stream);

    int device_id = 0;
    cuda_check(cudaGetDevice(&device_id), "V71RolloutGraphRunner get device");
    const bool want_hl = (out.value_hl_out != nullptr);
    const bool want_v4 = (out.value_4c_out != nullptr);
    const auto prec_bits =
        static_cast<std::uint8_t>(static_cast<std::uint8_t>(params.precision()) & 7U);
    const auto flags = static_cast<std::uint8_t>(
        (is_priv ? 1U : 0U) | (want_hl ? 2U : 0U) | (want_v4 ? 4U : 0U) | (prec_bits << 3U)
    );
    const CacheKey key{
        reinterpret_cast<std::uintptr_t>(params.f32_base()),
        reinterpret_cast<std::uintptr_t>(params.bf16_base()),
        reinterpret_cast<std::uintptr_t>(&runner.cublas()),
        reinterpret_cast<std::uintptr_t>(&shared_ws),
        reinterpret_cast<std::uintptr_t>(shared_ws.stage_tokens_f32()),
        reinterpret_cast<std::uintptr_t>(shared_ws.workspace().v_bank),
        device_id,
        tier,
        bucket_cands,
        std::bit_cast<std::uint32_t>(cfg.logit_softcap),
        std::bit_cast<std::uint32_t>(cfg.rms_eps),
        flags
    };

    cudaGraphExec_t exec = nullptr;
    const auto it = cache_.find(key);
    if (it != cache_.end()) {
        exec = it->second.exec;
    } else {
        V71ForwardInputs staged_in{};
        staged_in.tokens_f32 = shared_ws.stage_tokens_f32();
        staged_in.desc_i8 = is_priv ? nullptr : shared_ws.stage_desc_i8();
        staged_in.offsets = is_priv ? nullptr : shared_ws.stage_offsets();
        staged_in.legal_count = is_priv ? nullptr : shared_ws.stage_legal_count();
        staged_in.priv_feats_f32 = is_priv ? shared_ws.stage_priv_f32() : nullptr;
        staged_in.batch = bucket_b;
        staged_in.total_cands = bucket_cands;
        staged_in.cand_cap = bucket_cands;

        V71ForwardOutputs staged_out{};
        staged_out.logits_out = is_priv ? nullptr : shared_ws.stage_logits_out();
        staged_out.value_4c_out = want_v4 ? shared_ws.stage_value_4c_out() : nullptr;
        staged_out.value_hl_out = want_hl ? shared_ws.stage_value_hl_out() : nullptr;
        staged_out.enc_final_out = nullptr;

        // Warm up once outside capture so cuBLASLt descriptors and heuristic plans
        // are initialized and cached before cudaStreamBeginCapture.
        runner.forward(params, shared_ws.workspace(), staged_in, staged_out, stream);
        cuda_check(cudaStreamSynchronize(stream), "V71RolloutGraphRunner warmup sync");

        GraphEntryGuard guard;
        cuda_check(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "V71RolloutGraphRunner begin capture"
        );
        try {
            runner.forward(params, shared_ws.workspace(), staged_in, staged_out, stream);
        } catch (...) {
            cudaGraph_t aborted_graph = nullptr;
            (void)cudaStreamEndCapture(stream, &aborted_graph);
            if (aborted_graph != nullptr) {
                (void)cudaGraphDestroy(aborted_graph);
            }
            throw;
        }
        cuda_check(cudaStreamEndCapture(stream, &guard.graph), "V71RolloutGraphRunner end capture");
        cuda_check(
            cudaGraphInstantiate(&guard.exec, guard.graph, 0),
            "V71RolloutGraphRunner instantiate"
        );
        // Destroy raw cudaGraph_t immediately; only cudaGraphExec_t is needed for replay.
        (void)cudaGraphDestroy(guard.graph);
        guard.graph = nullptr;

        const GraphEntry entry{guard.exec};
        cache_.emplace(key, entry);
        guard.exec = nullptr;
        exec = entry.exec;
        ++stats_.graph_captures;
    }

    cuda_check(cudaGraphLaunch(exec, stream), "V71RolloutGraphRunner launch");
    ++stats_.graph_replays;

    unstage_rollout_outputs(shared_ws, cfg, in, out, is_priv, stream);
}

}  // namespace hydra3::v71
