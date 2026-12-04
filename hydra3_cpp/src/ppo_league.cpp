#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <numbers>
#include <numeric>
#include <print>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli {

float cosine_decay_scalar(float hi, float lo, int gi, int generations) noexcept {
    if (generations <= 1 || gi <= 0) {
        return hi;
    }
    if (gi >= generations - 1) {
        return lo;
    }
    const double prog = static_cast<double>(gi) / static_cast<double>(generations - 1);
    const double weight = 0.5 * (1.0 + std::cos(std::numbers::pi * prog));
    return lo + (hi - lo) * static_cast<float>(weight);
}

void fill_generation_seeds(
    std::vector<std::uint64_t>& lane_seeds,
    std::uint64_t gen_seed,
    const char* tag,
    int crn_group
) {
    const int n = static_cast<int>(lane_seeds.size());
    for (int g = 0; g < n; ++g) {
        const int key_idx = (crn_group == 4) ? (g / 4) : g;
        lane_seeds[static_cast<std::size_t>(g)] =
            hydra3::derive_seed(gen_seed, tag, static_cast<std::uint64_t>(key_idx));
    }
}

LeaguePool::LeaguePool(std::filesystem::path dir) : dir_(std::move(dir)) {
    rescan();
}

LeaguePool::~LeaguePool() = default;

void LeaguePool::rescan() {
    snapshots_.clear();
    anchor_path_.clear();
    has_anchor_ = false;
    if (dir_.empty() || !std::filesystem::exists(dir_) || !std::filesystem::is_directory(dir_)) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir_)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::filesystem::path& p = entry.path();
        if (p.extension() != ".safetensors") {
            continue;
        }
        if (p.filename() == "bc_anchor.safetensors") {
            anchor_path_ = p;
            has_anchor_ = true;
        } else {
            snapshots_.push_back(p);
        }
    }
    std::ranges::sort(snapshots_);
}

bool LeaguePool::empty() const noexcept {
    return !has_anchor_ && snapshots_.empty();
}

const hydra3::PolicyParams* LeaguePool::pick_opponent(
    std::uint64_t seed,
    std::string& chosen_name_out
) {
    if (empty()) {
        chosen_name_out.clear();
        return nullptr;
    }
    std::filesystem::path target;
    if (has_anchor_ && !snapshots_.empty()) {
        const std::uint64_t r = hydra3::derive_seed(seed, "league/pick_anchor", 0ULL);
        if ((r % 100ULL) < 30ULL) {
            target = anchor_path_;
        } else {
            const std::uint64_t idx =
                hydra3::derive_seed(seed, "league/pick_snap", 0ULL) % snapshots_.size();
            target = snapshots_[static_cast<std::size_t>(idx)];
        }
    } else if (has_anchor_) {
        target = anchor_path_;
    } else {
        const std::uint64_t idx =
            hydra3::derive_seed(seed, "league/pick_snap", 0ULL) % snapshots_.size();
        target = snapshots_[static_cast<std::size_t>(idx)];
    }

    chosen_name_out = target.filename().string();
    if (cached_params_ != nullptr && cached_path_ == target) {
        return cached_params_.get();
    }
    cached_params_ = hydra3::load_checkpoint_v2_new(target);
    cached_path_ = std::move(target);
    return cached_params_.get();
}

AnchorLogpCache::~AnchorLogpCache() {
    destroy_graphs();
}

void AnchorLogpCache::destroy_graphs() noexcept {
    for (const auto& kv : fwd_graphs) {
        if (kv.second != nullptr) {
            (void)cudaGraphExecDestroy(kv.second);
        }
    }
    fwd_graphs.clear();
}

namespace {

struct AnchorScratchViews {
    hydra3::kernels::MinibatchDst mb{};
    std::uint32_t* d_idx = nullptr;
    float* d_logits = nullptr;
};

AnchorScratchViews prepare_anchor_scratch(
    AnchorLogpCache& cache,
    const hydra3::PolicyParams& anchor_params,
    bool use_fp8,
    int n_dec,
    cudaStream_t stream
) {
    constexpr int kChunkB = AnchorLogpCache::kChunkB;
    constexpr int kCandCap = AnchorLogpCache::kCandCap;
    const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
        static_cast<std::size_t>(hydra3::kTokenWidth);
    const auto cb_u = static_cast<std::size_t>(kChunkB);
    const auto cc_u = static_cast<std::size_t>(kCandCap);
    const int need_cap = std::max(n_dec, 1);

    hydra3::ArenaPlanner p;
    const std::size_t o_tok = p.reserve<std::uint16_t>(cb_u * tok_elems);
    const std::size_t o_desc = p.reserve<std::int8_t>(cc_u * hydra3::kActionWidth);
    const std::size_t o_off = p.reserve<std::uint32_t>(cb_u);
    const std::size_t o_lc = p.reserve<std::uint8_t>(cb_u);
    const std::size_t o_ch = p.reserve<std::uint8_t>(cb_u);
    const std::size_t o_cnt = p.reserve<std::uint32_t>(1U);
    const std::size_t o_log = p.reserve<float>(cc_u);

    const int alloc_cap = (cache.cap_dec < need_cap)
        ? std::max({need_cap, cache.cap_dec * 2, 262144})
        : cache.cap_dec;
    const std::size_t o_idx = p.reserve<std::uint32_t>(static_cast<std::size_t>(alloc_cap));

    if (cache.cap_dec < need_cap) {
        cache.destroy_graphs();
        cache.scratch.allocate(p.total_bytes(256U));
        cache.scratch.zero_async(stream);
        cache.h_idx =
            std::make_unique<PinnedBuffer<std::uint32_t>>(static_cast<std::size_t>(alloc_cap));
        std::iota(
            cache.h_idx->data(),
            cache.h_idx->data() + static_cast<std::size_t>(alloc_cap),
            0U
        );
        cache.cap_dec = alloc_cap;
    }

    AnchorScratchViews v{};
    v.mb.tokens = cache.scratch.at<std::uint16_t>(o_tok);
    v.mb.desc_i8 = cache.scratch.at<std::int8_t>(o_desc);
    v.mb.offsets = cache.scratch.at<std::uint32_t>(o_off);
    v.mb.legal_count = cache.scratch.at<std::uint8_t>(o_lc);
    v.mb.chosen_idx = cache.scratch.at<std::uint8_t>(o_ch);
    v.mb.d_total_cands = cache.scratch.at<std::uint32_t>(o_cnt);
    v.d_logits = cache.scratch.at<float>(o_log);
    v.d_idx = cache.scratch.at<std::uint32_t>(o_idx);

    if (cache.ws_anchor == nullptr || cache.cap_params != anchor_params.bf16_base() ||
        cache.cap_fp8 != use_fp8 || cache.cap_tok != v.mb.tokens) {
        cache.destroy_graphs();
        cache.ws_anchor = std::make_unique<hydra3::PolicyForwardWorkspace>(
            anchor_params.config(),
            kChunkB,
            kCandCap,
            false
        );
        hydra3::cuda_check(cudaStreamSynchronize(nullptr), "anchor ws init sync");
        cache.cap_params = anchor_params.bf16_base();
        cache.cap_fp8 = use_fp8;
        cache.cap_tok = v.mb.tokens;
    }
    return v;
}

void run_anchor_fwd_buck(
    AnchorLogpCache& cache,
    const hydra3::PolicyParams& anchor_params,
    hydra3::PolicyRunner& runner,
    const hydra3::kernels::MinibatchDst& mb,
    float* d_logits,
    int b_pad,
    int a_buck,
    cudaStream_t stream
) {
    if (b_pad != AnchorLogpCache::kChunkB) {
        runner.prepare_bf16(anchor_params.config(), b_pad, a_buck, stream);
        runner.forward_ragged_bf16(
            anchor_params,
            *cache.ws_anchor,
            reinterpret_cast<const __nv_bfloat16*>(mb.tokens),
            mb.desc_i8,
            mb.offsets,
            mb.legal_count,
            b_pad,
            a_buck,
            d_logits,
            nullptr,
            stream
        );
        return;
    }
    cudaGraphExec_t exec = nullptr;
    for (const auto& kv : cache.fwd_graphs) {
        if (kv.first == a_buck) {
            exec = kv.second;
            break;
        }
    }
    if (exec == nullptr) {
        runner.prepare_bf16(anchor_params.config(), b_pad, a_buck, stream);
        cudaGraph_t g = nullptr;
        hydra3::cuda_check(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "anchor fwd capture begin"
        );
        runner.forward_ragged_bf16(
            anchor_params,
            *cache.ws_anchor,
            reinterpret_cast<const __nv_bfloat16*>(mb.tokens),
            mb.desc_i8,
            mb.offsets,
            mb.legal_count,
            b_pad,
            a_buck,
            d_logits,
            nullptr,
            stream
        );
        hydra3::cuda_check(cudaStreamEndCapture(stream, &g), "anchor fwd capture end");
        hydra3::cuda_check(cudaGraphInstantiate(&exec, g, 0), "anchor fwd instantiate");
        (void)cudaGraphDestroy(g);
        cache.fwd_graphs.emplace_back(a_buck, exec);
    }
    hydra3::cuda_check(cudaGraphLaunch(exec, stream), "anchor fwd launch");
}

}  // namespace

void compute_archive_anchor_logp(
    const hydra3::PolicyParams& anchor_params,
    hydra3::PolicyRunner& runner,
    const hydra3::kernels::ArchiveGatherSrc& gather,
    const std::uint8_t* h_legal_count,
    int n_dec,
    float* d_anchor_logp_out,
    cudaStream_t stream,
    AnchorLogpCache* cache
) {
    if (n_dec <= 0 || d_anchor_logp_out == nullptr) {
        return;
    }
    AnchorLogpCache local_cache;
    AnchorLogpCache& c = (cache != nullptr) ? *cache : local_cache;
    const AnchorScratchViews v =
        prepare_anchor_scratch(c, anchor_params, runner.use_fp8(), n_dec, stream);

    hydra3::cuda_check(
        cudaMemcpyAsync(
            v.d_idx,
            c.h_idx->data(),
            static_cast<std::size_t>(n_dec) * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            stream
        ),
        "anchor idx H2D"
    );

    for (int pos = 0; pos < n_dec;) {
        const int n_sub = std::min(AnchorLogpCache::kChunkB, n_dec - pos);
        int sum_a = AnchorLogpCache::kCandCap;
        if (h_legal_count != nullptr) {
            sum_a = 0;
            for (int j = 0; j < n_sub; ++j) {
                sum_a += static_cast<int>(h_legal_count[pos + j]);
            }
        }
        hydra3::kernels::launch_gather_minibatch_bf16(
            gather,
            v.d_idx + pos,
            v.mb,
            n_sub,
            AnchorLogpCache::kCandCap,
            stream
        );
        const int b_pad = ((std::max(n_sub, 16) + 15) / 16) * 16;
        if (b_pad > n_sub) {
            hydra3::cuda_check(
                cudaMemsetAsync(
                    v.mb.legal_count + n_sub,
                    0,
                    static_cast<std::size_t>(b_pad - n_sub),
                    stream
                ),
                "anchor zero tail lc"
            );
        }
        const int a_raw = std::max(sum_a, 1);
        const int a_buck = std::min(((a_raw + 511) / 512) * 512, AnchorLogpCache::kCandCap);
        run_anchor_fwd_buck(c, anchor_params, runner, v.mb, v.d_logits, b_pad, a_buck, stream);
        hydra3::kernels::launch_compute_anchor_logp(
            v.d_logits,
            v.mb.offsets,
            v.mb.legal_count,
            v.mb.chosen_idx,
            d_anchor_logp_out + pos,
            n_sub,
            stream
        );
        pos += n_sub;
    }
    hydra3::cuda_check(cudaStreamSynchronize(stream), "anchor logp sync");
}

void prepare_ppo_adv_stage(
    const PpoAdvStageArgs& cfg,
    hydra3::PolicyRunner& runner,
    RolloutArchiveBuffers& arch,
    cudaStream_t stream,
    PpoGenMetrics& m
) {
    const bool use_v7_adv = (cfg.critic_classes == 4) || (cfg.gae_lambda < 0.999F) ||
        (cfg.gamma < 0.999F) || cfg.adv_norm || cfg.easyppo_norm ||
        (cfg.actor_keep_frac < 0.999F) || (cfg.cur_kl > 0.0F) || (cfg.lg_games > 0) ||
        (cfg.critic_warmup_gens > 0);
    if (use_v7_adv && cfg.n_dec > 0) {
        const bool use_anchor = (cfg.anchor_params != nullptr) && (cfg.cur_kl > 0.0F);
        if (use_anchor) {
            compute_archive_anchor_logp(
                *cfg.anchor_params,
                runner,
                arch.gather,
                cfg.h_legal_count,
                cfg.n_dec,
                arch.d_anchor_logp,
                stream,
                cfg.anchor_cache
            );
            m.has_anchor_kl = true;
        }
        hydra3::kernels::PpoAdvConfig acfg{};
        acfg.games = cfg.total_games;
        acfg.num_dec = cfg.n_dec;
        acfg.critic_classes = cfg.critic_classes;
        acfg.crn_group = (cfg.crn_group == 4 && (cfg.sp_games % 4) == 0) ? 4 : 1;
        acfg.ppo_lambda = cfg.cur_lambda;
        acfg.gamma = cfg.gamma;
        acfg.gae_lambda = cfg.gae_lambda;
        acfg.kl_coef = use_anchor ? cfg.cur_kl : 0.0F;
        acfg.actor_keep_frac = cfg.actor_keep_frac;
        acfg.adv_norm = cfg.adv_norm;
        acfg.easyppo_norm = cfg.easyppo_norm;
        const auto astats = hydra3::kernels::launch_prepare_ppo_advantages_and_weights(
            acfg,
            arch.ep.slot,
            arch.ep.seat,
            arch.ep.legal_count,
            arch.ep.round_id,
            arch.ep.step_flags,
            arch.d_prev_dec,
            arch.d_traj_head,
            arch.d_ranks4,
            arch.ep.old_logp,
            arch.ep.old_value,
            use_anchor ? arch.d_anchor_logp : nullptr,
            arch.d_target,
            arch.d_adv,
            arch.d_actor_weight,
            arch.d_critic_weight,
            arch.d_traj_critic_w,
            arch.d_adv_stats,
            stream
        );
        m.has_adv_stats = true;
        m.critic_ev = astats.critic_ev;
        m.actor_kept_frac = astats.actor_kept_frac;
        if (use_anchor) {
            m.anchor_kl = astats.mean_kl_anchor;
        }
        arch.gather.adv = arch.d_adv;
        arch.gather.actor_weight = (cfg.actor_keep_frac < 0.999F) ? arch.d_actor_weight : nullptr;
        arch.gather.critic_weight =
            (cfg.easyppo_norm && acfg.crn_group == 4) ? arch.d_critic_weight : nullptr;
    } else {
        hydra3::kernels::launch_fill_terminal_targets_f32(
            arch.ep.slot,
            arch.ep.seat,
            arch.d_ranks4,
            arch.d_target,
            cfg.n_dec,
            stream
        );
        arch.gather.adv = nullptr;
        arch.gather.actor_weight = nullptr;
        arch.gather.critic_weight = nullptr;
        hydra3::cuda_check(cudaStreamSynchronize(stream), "ppo fill targets sync");
    }
}

void print_ppo_generation_json(
    std::uint64_t generation,
    const std::filesystem::path& out_path,
    int games,
    int epochs,
    int n_dec,
    const PpoGenMetrics& m,
    bool telemetry,
    Clock::time_point t_gen0,
    Clock::time_point t_roll1,
    Clock::time_point t_learn0,
    Clock::time_point t_learn1,
    Clock::time_point t_save0,
    Clock::time_point t_save1
) {
    const double pol_loss =
        (m.total_actor_rows > 0U) ? (m.sum_pol / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double ent =
        (m.total_actor_rows > 0U) ? (m.sum_ent / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double kl =
        (m.total_actor_rows > 0U) ? (m.sum_kl / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double clip_frac =
        (m.total_actor_rows > 0U) ? (m.sum_clip / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double val_loss =
        (m.total_val_rows > 0U) ? (m.sum_val / static_cast<double>(m.total_val_rows)) : 0.0;
    const std::uint64_t trainable_one_epoch =
        (epochs > 0) ? (m.total_actor_rows / static_cast<std::uint64_t>(epochs)) : 0U;

    std::print(
        R"({{"generation":{},"checkpoint":{},"games":{},"decisions":{},"trainable_decisions":{},"updates":{},"policy_loss":{:.6f},"value_loss":{:.6f},"entropy":{:.6f},"approx_kl":{:.6f},"clip_fraction":{:.6f},"nonfinite_skips":{},"critic_only":{},"lambda":{:.4f})",
        generation,
        json_escape(out_path.string()),
        games,
        n_dec,
        trainable_one_epoch,
        m.total_updates,
        pol_loss,
        val_loss,
        ent,
        kl,
        clip_frac,
        m.total_skips,
        m.critic_only ? "true" : "false",
        static_cast<double>(m.effective_lambda)
    );
    if (m.has_adv_stats) {
        std::print(
            R"(,"critic_ev":{:.6f},"actor_kept_frac":{:.6f})",
            m.critic_ev,
            m.actor_kept_frac
        );
    }
    if (m.has_anchor_kl) {
        std::print(R"(,"anchor_kl":{:.6f})", m.anchor_kl);
    }
    if (m.has_league) {
        std::print(
            R"(,"league_opponent":{},"league_delta_pt_10d":{:.6f})",
            json_escape(m.league_opp),
            m.league_delta_pt_10d
        );
        if (m.has_league_dstar) {
            std::print(R"(,"league_d_star":{:.6f})", m.league_d_star);
        }
    }
    if (m.chord_ce >= 0.0) {
        std::print(R"(,"chord_ce":{:.6f})", m.chord_ce);
    }
    if (telemetry) {
        const double roll_ms = elapsed_ms(t_gen0, t_roll1);
        const double learn_ms = elapsed_ms(t_learn0, t_learn1);
        const double save_ms = elapsed_ms(t_save0, t_save1);
        const double total_ms = elapsed_ms(t_gen0, t_save1);
        const double roll_dps = static_cast<double>(n_dec) / (roll_ms * 1e-3);
        const double learn_dps = static_cast<double>(m.total_val_rows) / (learn_ms * 1e-3);
        const double e2e_dps = static_cast<double>(n_dec) / ((roll_ms + learn_ms) * 1e-3);
        std::print(
            R"(,"telemetry":{{"rollout_ms":{:.2f},"learner_ms":{:.2f},"checkpoint_ms":{:.2f},"total_ms":{:.2f},"rollout_dec_per_s":{:.0f},"learner_dec_per_s":{:.0f},"e2e_dec_per_s":{:.0f}}})",
            roll_ms,
            learn_ms,
            save_ms,
            total_ms,
            roll_dps,
            learn_dps,
            e2e_dps
        );
    }
    std::println("}}");
    (void)std::fflush(stdout);
}

#ifdef HYDRA3_HAS_BC_RUST
struct ChordBcRunner::Impl {
    H3BcManifest* manifest = nullptr;
    H3BcStream* bc_stream = nullptr;
    std::size_t step_decisions = 0U;
    std::size_t max_act_rows = 0U;
    std::size_t tok_elems = 0U;
    std::uint64_t seed = 1ULL;
    std::uint64_t stream_epoch = 0U;
    std::uint64_t chunk_idx = 0U;
    float value_coef = 0.5F;

    PinnedBuffer<std::uint16_t> h_tok;
    PinnedBuffer<std::int8_t> h_act;
    PinnedBuffer<std::uint32_t> h_off;
    PinnedBuffer<std::uint8_t> h_lc;
    PinnedBuffer<std::uint8_t> h_ch;
    PinnedBuffer<float> h_tgt;
    PinnedBuffer<std::uint8_t> h_frc;
    PinnedBuffer<std::uint32_t> h_perm;

    hydra3::GpuArena gpu;
    hydra3::kernels::ArchiveGatherSrc gather{};
    std::size_t o_tok = 0U;
    std::size_t o_desc = 0U;
    std::size_t o_off = 0U;
    std::size_t o_lc = 0U;
    std::size_t o_ch = 0U;
    std::size_t o_tgt = 0U;

    Impl(
        const std::filesystem::path& source_dir,
        const std::string& dirs_csv,
        bool tenhou_00a9_only,
        std::size_t step_dec,
        float val_coef,
        std::uint64_t s
    )
        : step_decisions(step_dec),
          max_act_rows(step_dec * 12U),
          tok_elems(
              static_cast<std::size_t>(hydra3::kTokenCount) *
              static_cast<std::size_t>(hydra3::kTokenWidth)
          ),
          seed(s),
          value_coef(val_coef),
          h_tok(step_dec * tok_elems),
          h_act(max_act_rows * hydra3::kActionWidth),
          h_off(step_dec),
          h_lc(step_dec),
          h_ch(step_dec),
          h_tgt(step_dec),
          h_frc(step_dec),
          h_perm(step_dec) {
        H3BcManifestSummary msum{};
        const std::string root_str = source_dir.string();
        manifest = h3_bc_index_corpus_filtered(
            root_str.c_str(),
            seed,
            0U,
            nullptr,
            dirs_csv.empty() ? nullptr : dirs_csv.c_str(),
            nullptr,
            tenhou_00a9_only ? 1 : 0,
            &msum
        );
        if (manifest == nullptr) {
            throw std::runtime_error(
                std::string("CHORD h3_bc_index_corpus_filtered failed: ") + h3_bc_last_error()
            );
        }

        hydra3::ArenaPlanner p;
        o_tok = p.reserve<std::uint16_t>(step_decisions * tok_elems);
        o_desc = p.reserve<std::int8_t>(max_act_rows * hydra3::kActionWidth);
        o_off = p.reserve<std::uint32_t>(step_decisions);
        o_lc = p.reserve<std::uint8_t>(step_decisions);
        o_ch = p.reserve<std::uint8_t>(step_decisions);
        o_tgt = p.reserve<float>(step_decisions);
        gpu.allocate(p.total_bytes(256U));
        gpu.zero_async(nullptr);

        gather.tokens = gpu.at<std::uint16_t>(o_tok);
        gather.desc_i8 = gpu.at<std::int8_t>(o_desc);
        gather.offsets = gpu.at<std::uint32_t>(o_off);
        gather.legal_count = gpu.at<std::uint8_t>(o_lc);
        gather.chosen_idx = gpu.at<std::uint8_t>(o_ch);
        gather.target = (value_coef > 0.0F) ? gpu.at<float>(o_tgt) : nullptr;
        open_stream();
    }

    ~Impl() {
        close_stream();
        if (manifest != nullptr) {
            h3_bc_manifest_free(manifest);
            manifest = nullptr;
        }
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    void open_stream() {
        close_stream();
        const std::uint64_t shuf_seed = hydra3::derive_seed(seed, "chord/epoch", stream_epoch++);
        bc_stream =
            h3_bc_stream_open(manifest, 0, step_decisions, max_act_rows, 0U, 0U, 0U, 1, shuf_seed);
        if (bc_stream == nullptr) {
            throw std::runtime_error(
                std::string("CHORD h3_bc_stream_open failed: ") + h3_bc_last_error()
            );
        }
    }

    void close_stream() noexcept {
        if (bc_stream != nullptr) {
            h3_bc_stream_cancel(bc_stream);
            h3_bc_stream_close(bc_stream);
            bc_stream = nullptr;
        }
    }

    bool next_chunk(H3BcChunkMeta& cm_out) {
        const H3BcChunkDst dst{
            h_tok.data(),
            h_tok.size(),
            h_act.data(),
            h_act.size(),
            h_off.data(),
            h_off.size(),
            h_lc.data(),
            h_lc.size(),
            h_ch.data(),
            h_ch.size(),
            h_tgt.data(),
            h_tgt.size(),
            h_frc.data(),
            h_frc.size(),
        };
        int rc = h3_bc_stream_next(bc_stream, &dst, &cm_out);
        if (rc == 0) {
            open_stream();
            rc = h3_bc_stream_next(bc_stream, &dst, &cm_out);
        }
        if (rc < 0) {
            throw std::runtime_error(
                std::string("CHORD h3_bc_stream_next failed: ") + h3_bc_last_error()
            );
        }
        return rc > 0 && cm_out.decisions > 0U;
    }
};

ChordBcRunner::ChordBcRunner(
    const std::filesystem::path& source_dir,
    const std::string& dirs_csv,
    bool tenhou_00a9_only,
    std::size_t step_decisions,
    int /*minibatch*/,
    float /*lr*/,
    float value_coef,
    bool /*use_fp8*/,
    std::uint64_t seed,
    const hydra3::ModelConfig& /*cfg*/
)
    : impl_(
          std::make_unique<
              Impl>(source_dir, dirs_csv, tenhou_00a9_only, step_decisions, value_coef, seed)
      ) {}

ChordBcRunner::~ChordBcRunner() = default;

double ChordBcRunner::run_step(
    hydra3::PolicyParams& params,
    hydra3::PolicyOptimState& optim,
    hydra3::PolicyTrainer& trainer,
    hydra3::GraphedMinibatchTrainer& mb_trainer,
    const hydra3::OptimizerConfig& base_opt_cfg,
    float chord_coef,
    cudaStream_t stream
) {
    if (impl_ == nullptr || chord_coef <= 0.0F) {
        return -1.0;
    }
    H3BcChunkMeta cm{};
    if (!impl_->next_chunk(cm)) {
        return -1.0;
    }
    hydra3::cuda_check(
        cudaMemcpyAsync(
            impl_->gpu.at<std::uint16_t>(impl_->o_tok),
            impl_->h_tok.data(),
            cm.decisions * impl_->tok_elems * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice,
            stream
        ),
        "chord tok H2D"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(
            impl_->gpu.at<std::int8_t>(impl_->o_desc),
            impl_->h_act.data(),
            cm.action_rows * hydra3::kActionWidth,
            cudaMemcpyHostToDevice,
            stream
        ),
        "chord desc H2D"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(
            impl_->gpu.at<std::uint32_t>(impl_->o_off),
            impl_->h_off.data(),
            cm.decisions * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            stream
        ),
        "chord off H2D"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(
            impl_->gpu.at<std::uint8_t>(impl_->o_lc),
            impl_->h_lc.data(),
            cm.decisions,
            cudaMemcpyHostToDevice,
            stream
        ),
        "chord lc H2D"
    );
    hydra3::cuda_check(
        cudaMemcpyAsync(
            impl_->gpu.at<std::uint8_t>(impl_->o_ch),
            impl_->h_ch.data(),
            cm.decisions,
            cudaMemcpyHostToDevice,
            stream
        ),
        "chord ch H2D"
    );
    if (impl_->gather.target != nullptr) {
        hydra3::cuda_check(
            cudaMemcpyAsync(
                impl_->gpu.at<float>(impl_->o_tgt),
                impl_->h_tgt.data(),
                cm.decisions * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ),
            "chord tgt H2D"
        );
    }

    std::iota(impl_->h_perm.data(), impl_->h_perm.data() + cm.decisions, 0U);
    fast_shuffle_u32(
        impl_->h_perm.data(),
        cm.decisions,
        hydra3::derive_seed(impl_->seed, "chord/shuf", impl_->chunk_idx++)
    );

    hydra3::PpoConfig chord_ppo{};
    chord_ppo.bc_mode = true;
    chord_ppo.chord_parabolic = true;
    chord_ppo.value_coef = impl_->value_coef;
    chord_ppo.train_value_in_bc = (impl_->value_coef > 0.0F);
    chord_ppo.ppo_lambda = params.config().critic_classes == 4 ? 12.0F : 0.0F;

    hydra3::OptimizerConfig chord_opt = base_opt_cfg;
    chord_opt.lr = base_opt_cfg.lr * chord_coef;
    chord_opt.min_lr = base_opt_cfg.min_lr * chord_coef;

    const auto st = mb_trainer.run_epoch_bf16(
        params,
        optim,
        trainer,
        impl_->gather,
        impl_->h_perm.data(),
        static_cast<int>(cm.decisions),
        chord_ppo,
        chord_opt,
        stream,
        impl_->h_lc.data(),
        /*include_tail=*/true
    );
    return (st.trainable_decisions > 0U) ? st.policy_loss : -1.0;
}
#else
struct ChordBcRunner::Impl {};

ChordBcRunner::ChordBcRunner(
    const std::filesystem::path& /*source_dir*/,
    const std::string& /*dirs_csv*/,
    bool /*tenhou_00a9_only*/,
    std::size_t /*step_decisions*/,
    int /*minibatch*/,
    float /*lr*/,
    float /*value_coef*/,
    bool /*use_fp8*/,
    std::uint64_t /*seed*/,
    const hydra3::ModelConfig& /*cfg*/
) {
    throw std::runtime_error("CHORD MJAI requires HYDRA3_ENABLE_BC_RUST=ON (libhydra3_bc.a)");
}

ChordBcRunner::~ChordBcRunner() = default;

double ChordBcRunner::run_step(
    hydra3::PolicyParams& /*params*/,
    hydra3::PolicyOptimState& /*optim*/,
    hydra3::PolicyTrainer& /*trainer*/,
    hydra3::GraphedMinibatchTrainer& /*mb_trainer*/,
    const hydra3::OptimizerConfig& /*base_opt_cfg*/,
    float /*chord_coef*/,
    cudaStream_t /*stream*/
) {
    return -1.0;
}
#endif

}  // namespace hydra3::cli
