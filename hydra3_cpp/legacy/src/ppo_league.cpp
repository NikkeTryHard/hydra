#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli {

namespace {

std::array<int, 3> make_anchor_cand_tiers(int chunk_b, int cand_cap) noexcept {
    return {std::min((chunk_b * 17) / 2, cand_cap), std::min(chunk_b * 11, cand_cap), cand_cap};
}

}  // namespace

AnchorLogpCache::AnchorLogpCache()
    : chunk_b(hydra3::query_device_profile().anchor_chunk_b),
      cand_cap(hydra3::query_device_profile().anchor_cand_cap),
      cand_tiers(make_anchor_cand_tiers(
          hydra3::query_device_profile().anchor_chunk_b,
          hydra3::query_device_profile().anchor_cand_cap
      )) {}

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

void h2d_async(void* dst, const void* src, std::size_t bytes, cudaStream_t s, const char* what) {
    hydra3::cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s), what);
}

void zero_async(void* dst, std::size_t bytes, cudaStream_t s, const char* what) {
    hydra3::cuda_check(cudaMemsetAsync(dst, 0, bytes, s), what);
}

struct ScopedFp8ScaleFreeze {
    std::uint32_t* flag = nullptr;
    cudaStream_t stream = nullptr;

    ScopedFp8ScaleFreeze(std::uint32_t* f, cudaStream_t s) : flag(f), stream(s) {
        if (flag != nullptr) {
            static constexpr std::uint32_t kOn = 1U;
            h2d_async(flag, &kOn, sizeof(kOn), stream, "chord freeze fp8 scales");
        }
    }

    ~ScopedFp8ScaleFreeze() {
        if (flag != nullptr) {
            (void)cudaMemsetAsync(flag, 0, sizeof(std::uint32_t), stream);
            (void)cudaStreamSynchronize(stream);
        }
    }

    ScopedFp8ScaleFreeze(const ScopedFp8ScaleFreeze&) = delete;
    ScopedFp8ScaleFreeze& operator=(const ScopedFp8ScaleFreeze&) = delete;
    ScopedFp8ScaleFreeze(ScopedFp8ScaleFreeze&&) = delete;
    ScopedFp8ScaleFreeze& operator=(ScopedFp8ScaleFreeze&&) = delete;
};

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
    const int chunk_b = cache.chunk_b;
    const int cand_cap = cache.cand_cap;
    const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
        static_cast<std::size_t>(hydra3::kTokenWidth);
    const auto cb_u = static_cast<std::size_t>(chunk_b);
    const auto cc_u = static_cast<std::size_t>(cand_cap);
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
        cache.cap_dec = alloc_cap;
        cache.d_idx_iota_ready = false;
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
            chunk_b,
            cand_cap,
            false
        );
        hydra3::cuda_check(cudaStreamSynchronize(nullptr), "anchor ws init sync");
        cache.cap_params = anchor_params.bf16_base();
        cache.cap_fp8 = use_fp8;
        cache.cap_tok = v.mb.tokens;
        cache.anchor_scales_frozen = false;
    }
    return v;
}

void run_anchor_fwd_buck(
    AnchorLogpCache& cache,
    const hydra3::PolicyParams& anchor_params,
    hydra3::PolicyRunner& runner,
    const hydra3::kernels::MinibatchDst& mb,
    float* d_logits,
    int a_buck,
    cudaStream_t stream
) {
    const int chunk_b = cache.chunk_b;
    cudaGraphExec_t exec = nullptr;
    for (const auto& kv : cache.fwd_graphs) {
        if (kv.first == a_buck) {
            exec = kv.second;
            break;
        }
    }
    if (exec == nullptr) {
        runner.prepare_bf16(anchor_params.config(), chunk_b, a_buck, stream);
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
            chunk_b,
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
    AnchorLogpCache* cache,
    __half* d_anchor_cand_logp_out
) {
    if (n_dec <= 0 || d_anchor_logp_out == nullptr) {
        return;
    }
    hydra3::reset_persisting_l2_cache();
    AnchorLogpCache local_cache;
    AnchorLogpCache& c = (cache != nullptr) ? *cache : local_cache;
    const AnchorScratchViews v =
        prepare_anchor_scratch(c, anchor_params, runner.use_fp8(), n_dec, stream);

    zero_async(
        d_anchor_logp_out,
        static_cast<std::size_t>(n_dec) * sizeof(float),
        stream,
        "anchor zero logp"
    );

    const bool filter_forced = (h_legal_count != nullptr);
    int n_act = n_dec;
    if (filter_forced) {
        n_act = 0;
        std::uint32_t* dst = c.h_idx->data();
        for (int d = 0; d < n_dec; ++d) {
            if (h_legal_count[d] > 1U) {
                dst[n_act++] = static_cast<std::uint32_t>(d);
            }
        }
        c.d_idx_iota_ready = false;
        if (n_act == 0) {
            hydra3::cuda_check(cudaStreamSynchronize(stream), "anchor empty sync");
            hydra3::reset_persisting_l2_cache();
            return;
        }
        h2d_async(
            v.d_idx,
            dst,
            static_cast<std::size_t>(n_act) * sizeof(std::uint32_t),
            stream,
            "anchor filtered idx H2D"
        );
    } else if (!c.d_idx_iota_ready) {
        std::iota(c.h_idx->data(), c.h_idx->data() + static_cast<std::size_t>(c.cap_dec), 0U);
        h2d_async(
            v.d_idx,
            c.h_idx->data(),
            static_cast<std::size_t>(c.cap_dec) * sizeof(std::uint32_t),
            stream,
            "anchor iota idx H2D"
        );
        c.d_idx_iota_ready = true;
    }

    const std::uint32_t* h_idx_ptr = c.h_idx->data();
    for (int pos = 0; pos < n_act;) {
        const int max_sub = std::min(c.chunk_b, n_act - pos);
        int n_sub = max_sub;
        int sum_a = c.cand_cap;
        if (filter_forced) {
            n_sub = 0;
            sum_a = 0;
            while (n_sub < max_sub) {
                const int lc = static_cast<int>(h_legal_count[h_idx_ptr[pos + n_sub]]);
                if (n_sub > 0 && sum_a + lc > c.cand_cap) {
                    break;
                }
                sum_a += lc;
                ++n_sub;
            }
        }
        hydra3::kernels::launch_gather_minibatch_bf16(
            gather,
            v.d_idx + pos,
            v.mb,
            n_sub,
            c.cand_cap,
            stream
        );
        if (n_sub < c.chunk_b) {
            zero_async(
                v.mb.legal_count + n_sub,
                static_cast<std::size_t>(c.chunk_b - n_sub),
                stream,
                "anchor zero tail lc"
            );
        }
        int a_buck = c.cand_cap;
        for (const int t : c.cand_tiers) {
            if (sum_a <= t) {
                a_buck = t;
                break;
            }
        }
        run_anchor_fwd_buck(c, anchor_params, runner, v.mb, v.d_logits, a_buck, stream);
        if (runner.use_fp8() && !c.anchor_scales_frozen &&
            c.ws_anchor->fp8_scales.freeze_flag != nullptr) {
            hydra3::kernels::launch_copy_fp8_e4m3_scales(
                c.ws_anchor->fp8_scales,
                c.ws_anchor->fp8_scales,
                true,
                stream
            );
            c.anchor_scales_frozen = true;
        }
        const std::uint32_t* s_idx =
            (filter_forced || d_anchor_cand_logp_out != nullptr) ? (v.d_idx + pos) : nullptr;
        hydra3::kernels::launch_compute_anchor_logp(
            v.d_logits,
            v.mb.offsets,
            v.mb.legal_count,
            v.mb.chosen_idx,
            (s_idx != nullptr) ? d_anchor_logp_out : (d_anchor_logp_out + pos),
            n_sub,
            stream,
            s_idx,
            gather.offsets,
            d_anchor_cand_logp_out
        );
        pos += n_sub;
    }
    hydra3::cuda_check(cudaStreamSynchronize(stream), "anchor logp sync");
    hydra3::reset_persisting_l2_cache();
}

void prepare_ppo_adv_stage(
    const PpoAdvStageArgs& cfg,
    hydra3::PolicyRunner& runner,
    RolloutArchiveBuffers& arch,
    cudaStream_t stream,
    PpoGenMetrics& m,
    PpoPhaseTimings& timings
) {
    const bool use_v7_adv = (cfg.critic_classes == 4) || (cfg.gae_lambda < 0.999F) ||
        (cfg.gamma < 0.999F) || cfg.adv_norm || cfg.easyppo_norm ||
        (cfg.actor_keep_frac < 0.999F) || (cfg.cur_kl > 0.0F) || (cfg.cur_kl_loss > 0.0F) ||
        (cfg.lg_games > 0) || (cfg.critic_warmup_gens > 0);
    const bool use_anchor = !cfg.critic_only && use_v7_adv && (cfg.n_dec > 0) &&
        (cfg.anchor_params != nullptr) && (cfg.cur_kl > 0.0F || cfg.cur_kl_loss > 0.0F);
    if (use_v7_adv && cfg.n_dec > 0) {
        if (use_anchor) {
            const auto t_kl0 = Clock::now();
            compute_archive_anchor_logp(
                *cfg.anchor_params,
                runner,
                arch.gather,
                cfg.h_legal_count,
                cfg.n_dec,
                arch.d_anchor_logp,
                stream,
                cfg.anchor_cache,
                arch.d_anchor_cand_logp
            );
            timings.anchor_kl_ms = elapsed_ms(t_kl0, Clock::now());
            m.has_anchor_kl = true;
        }
        arch.gather.anchor_cand_logp = use_anchor ? arch.d_anchor_cand_logp : nullptr;
        const auto t_adv0 = Clock::now();
        hydra3::kernels::PpoAdvConfig acfg{};
        acfg.games = cfg.total_games;
        acfg.sp_games = (cfg.sp_games > 0 && cfg.lg_games > 0) ? cfg.sp_games : 0;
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
            stream,
            cfg.h_pinned_adv_scratch
        );
        timings.adv_ms = elapsed_ms(t_adv0, Clock::now());
        m.has_adv_stats = true;
        m.critic_ev = astats.critic_ev;
        m.adv_mean = astats.adv_mean;
        m.adv_std = astats.adv_std;
        m.critic_weight_min = astats.critic_weight_min;
        m.critic_weight_max = astats.critic_weight_max;
        m.actor_total = astats.actor_total;
        m.actor_kept = astats.actor_kept;
        m.actor_kept_frac = astats.actor_kept_frac;
        m.has_regime_stats = astats.has_regime_stats;
        m.sp_adv_mean = astats.sp_adv_mean;
        m.sp_adv_std = astats.sp_adv_std;
        m.lg_adv_mean = astats.lg_adv_mean;
        m.lg_adv_std = astats.lg_adv_std;
        m.sp_critic_bias = astats.sp_critic_bias;
        m.lg_critic_bias = astats.lg_critic_bias;
        if (use_anchor) {
            m.anchor_kl = astats.mean_kl_anchor;
        }
        arch.gather.adv = arch.d_adv;
        arch.gather.actor_weight = (cfg.actor_keep_frac < 0.999F) ? arch.d_actor_weight : nullptr;
        arch.gather.critic_weight =
            (cfg.easyppo_norm && acfg.crn_group == 4) ? arch.d_critic_weight : nullptr;
    } else if (cfg.n_dec > 0) {
        const auto t_adv0 = Clock::now();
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
        arch.gather.anchor_cand_logp = nullptr;
        hydra3::cuda_check(cudaStreamSynchronize(stream), "ppo fill targets sync");
        timings.adv_ms = elapsed_ms(t_adv0, Clock::now());
    }

    if (cfg.n_dec > 0) {
        const auto t_diag0 = Clock::now();
        hydra3::kernels::PpoRolloutDiagConfig dcfg{};
        dcfg.total_games = cfg.total_games;
        dcfg.sp_games = cfg.sp_games;
        dcfg.num_dec = cfg.n_dec;
        dcfg.critic_classes = cfg.critic_classes;
        dcfg.ppo_lambda = cfg.cur_lambda;
        hydra3::kernels::PpoRolloutDiagViews dviews{};
        dviews.desc_i8 = arch.ep.desc_i8;
        dviews.offsets = arch.ep.offsets;
        dviews.legal_count = arch.ep.legal_count;
        dviews.chosen_idx = arch.ep.chosen_idx;
        dviews.slot = arch.ep.slot;
        dviews.seat = arch.ep.seat;
        dviews.old_value = arch.ep.old_value;
        dviews.old_logp = arch.ep.old_logp;
        dviews.anchor_logp = use_anchor ? arch.d_anchor_logp : nullptr;
        dviews.adv = use_v7_adv ? arch.d_adv : nullptr;
        dviews.scores4 = arch.d_scores4;
        dviews.ranks4 = arch.d_ranks4;
        dviews.scratch_doubles = arch.d_adv_stats;
        dviews.step_flags = arch.ep.step_flags;
        dviews.h_pinned_scratch = cfg.h_pinned_adv_scratch;
        dviews.round_id = arch.ep.round_id;
        dviews.actor_weight = arch.gather.actor_weight;
        m.diag = hydra3::kernels::launch_collect_ppo_rollout_diag(dcfg, dviews, stream);
        m.has_diag = true;
        timings.diag_ms = elapsed_ms(t_diag0, Clock::now());
    }
}

#ifdef HYDRA3_HAS_BC_RUST
struct ChordBcRunner::Impl {
    struct StreamDeleter {
        void operator()(H3BcStream* s) const noexcept {
            if (s != nullptr) {
                h3_bc_stream_cancel(s);
                h3_bc_stream_close(s);
            }
        }
    };

    using StreamPtr = std::unique_ptr<H3BcStream, StreamDeleter>;

    PpoValManifestPtr manifest;
    StreamPtr bc_stream;
    std::size_t step_decisions = 0U;
    std::size_t max_act_rows = 0U;
    std::size_t tok_elems = 0U;
    std::size_t num_workers = 4U;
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
    std::unique_ptr<hydra3::PolicyOptimState> chord_optim;
    hydra3::kernels::ArchiveGatherSrc gather{};
    std::size_t o_tok = 0U;
    std::size_t o_desc = 0U;
    std::size_t o_off = 0U;
    std::size_t o_lc = 0U;
    std::size_t o_ch = 0U;
    std::size_t o_tgt = 0U;

    std::mutex pf_mu;
    std::condition_variable pf_cv;
    H3BcChunkMeta pf_meta{};
    std::exception_ptr pf_err;
    bool pf_req = false;
    bool pf_ready = false;
    bool pf_ok = false;
    bool pf_stop = false;
    std::thread pf_thread;

    Impl(
        const std::filesystem::path& source_dir,
        const std::filesystem::path& manifest_path,
        const std::string& dirs_csv,
        bool tenhou_00a9_only,
        std::size_t step_dec,
        int workers,
        float val_coef,
        std::uint64_t s
    )
        : step_decisions(step_dec),
          max_act_rows(step_dec * 12U),
          tok_elems(
              static_cast<std::size_t>(hydra3::kTokenCount) *
              static_cast<std::size_t>(hydra3::kTokenWidth)
          ),
          num_workers(static_cast<std::size_t>(std::max(workers, 1))),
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
        const std::string man_str = manifest_path.string();
        manifest.reset(h3_bc_index_corpus_filtered(
            root_str.c_str(),
            seed,
            0U,
            manifest_path.empty() ? nullptr : man_str.c_str(),
            dirs_csv.empty() ? nullptr : dirs_csv.c_str(),
            nullptr,
            tenhou_00a9_only ? 1 : 0,
            &msum
        ));
        if (!manifest) {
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
        bc_stream = make_stream();
        pf_req = true;
        pf_thread = std::thread([this] {
            prefetch_loop();
        });
    }

    ~Impl() {
        {
            std::scoped_lock lk(pf_mu);
            pf_stop = true;
            if (bc_stream != nullptr) {
                h3_bc_stream_cancel(bc_stream.get());
            }
        }
        pf_cv.notify_all();
        if (pf_thread.joinable()) {
            pf_thread.join();
        }
        bc_stream.reset();
        manifest.reset();
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    void request_prefetch() {
        {
            std::scoped_lock lk(pf_mu);
            pf_ready = false;
            pf_req = true;
        }
        pf_cv.notify_one();
    }

    bool wait_prefetched(H3BcChunkMeta& cm_out) {
        std::unique_lock<std::mutex> lk(pf_mu);
        pf_cv.wait(lk, [this] {
            return pf_ready;
        });
        if (pf_err != nullptr) {
            std::exception_ptr e = pf_err;
            pf_err = nullptr;
            std::rethrow_exception(e);
        }
        cm_out = pf_meta;
        return pf_ok;
    }

    void prefetch_loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(pf_mu);
                pf_cv.wait(lk, [this] {
                    return pf_req || pf_stop;
                });
                if (pf_stop) {
                    return;
                }
                pf_req = false;
            }
            H3BcChunkMeta cm{};
            bool ok = false;
            std::exception_ptr err;
            try {
                ok = next_chunk(cm);
                if (ok) {
                    std::iota(h_perm.data(), h_perm.data() + cm.decisions, 0U);
                    fast_shuffle_u32(
                        h_perm.data(),
                        cm.decisions,
                        hydra3::derive_seed(seed, "chord/shuf", chunk_idx++)
                    );
                }
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::scoped_lock lk(pf_mu);
                pf_meta = cm;
                pf_ok = ok;
                pf_err = err;
                pf_ready = true;
            }
            pf_cv.notify_all();
        }
    }

    [[nodiscard]] StreamPtr make_stream() {
        const std::uint64_t shuf_seed = hydra3::derive_seed(seed, "chord/epoch", stream_epoch++);
        StreamPtr s(h3_bc_stream_open(
            manifest.get(),
            0,
            step_decisions,
            max_act_rows,
            num_workers,
            0U,
            0U,
            1,
            shuf_seed
        ));
        if (!s) {
            throw std::runtime_error(
                std::string("CHORD h3_bc_stream_open failed: ") + h3_bc_last_error()
            );
        }
        return s;
    }

    [[nodiscard]] H3BcStream* active_stream_or_null() {
        std::scoped_lock lk(pf_mu);
        return pf_stop ? nullptr : bc_stream.get();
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
        H3BcStream* cur_stream = active_stream_or_null();
        if (cur_stream == nullptr) {
            return false;
        }
        int rc = h3_bc_stream_next(cur_stream, &dst, &cm_out);
        if (rc == 0) {
            if (active_stream_or_null() == nullptr) {
                return false;
            }
            StreamPtr next_s = make_stream();
            {
                std::scoped_lock lk(pf_mu);
                if (pf_stop) {
                    return false;
                }
                std::swap(bc_stream, next_s);
                cur_stream = bc_stream.get();
            }
            next_s.reset();
            rc = h3_bc_stream_next(cur_stream, &dst, &cm_out);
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
    const hydra3::ModelConfig& /*cfg*/,
    const std::filesystem::path& manifest_path,
    int num_workers
)
    : impl_(
          std::make_unique<Impl>(
              source_dir,
              manifest_path,
              dirs_csv,
              tenhou_00a9_only,
              step_decisions,
              num_workers,
              value_coef,
              seed
          )
      ) {}

ChordBcRunner::~ChordBcRunner() = default;

ChordStepStats ChordBcRunner::run_step(
    hydra3::PolicyParams& params,
    std::uint32_t ppo_opt_step,
    hydra3::PolicyTrainer& trainer,
    hydra3::GraphedMinibatchTrainer& mb_trainer,
    const hydra3::OptimizerConfig& base_opt_cfg,
    float chord_coef,
    cudaStream_t stream,
    bool chord_parabolic,
    bool detach_critic_encoder,
    float ppo_lambda
) {
    ChordStepStats out{};
    if (impl_ == nullptr || chord_coef <= 0.0F) {
        return out;
    }
    H3BcChunkMeta cm{};
    if (!impl_->wait_prefetched(cm)) {
        impl_->request_prefetch();
        return out;
    }
    if (impl_->chord_optim == nullptr ||
        impl_->chord_optim->padded_numel() != params.padded_numel()) {
        impl_->chord_optim = std::make_unique<hydra3::PolicyOptimState>(params);
    }
    auto up = [&](std::size_t off, const void* src, std::size_t bytes, const char* tag) {
        h2d_async(impl_->gpu.at<std::byte>(off), src, bytes, stream, tag);
    };
    constexpr std::size_t kU16 = sizeof(std::uint16_t);
    up(impl_->o_tok, impl_->h_tok.data(), cm.decisions * impl_->tok_elems * kU16, "chord tok");
    up(impl_->o_desc, impl_->h_act.data(), cm.action_rows * hydra3::kActionWidth, "chord desc");
    up(impl_->o_off, impl_->h_off.data(), cm.decisions * sizeof(std::uint32_t), "chord off");
    up(impl_->o_lc, impl_->h_lc.data(), cm.decisions, "chord lc");
    up(impl_->o_ch, impl_->h_ch.data(), cm.decisions, "chord ch");
    if (impl_->gather.target != nullptr) {
        up(impl_->o_tgt, impl_->h_tgt.data(), cm.decisions * sizeof(float), "chord tgt");
    }

    hydra3::PpoConfig chord_ppo{};
    chord_ppo.bc_mode = true;
    chord_ppo.chord_parabolic = chord_parabolic;
    chord_ppo.detach_critic_encoder = detach_critic_encoder;
    chord_ppo.value_coef = impl_->value_coef;
    chord_ppo.train_value_in_bc = (impl_->value_coef > 0.0F);
    chord_ppo.ppo_lambda = (params.config().critic_classes == 4) ? ppo_lambda : 0.0F;

    const double ppo_eff_lr = compute_effective_lr(base_opt_cfg, ppo_opt_step);
    const auto chord_lr = static_cast<float>(ppo_eff_lr * static_cast<double>(chord_coef));
    hydra3::OptimizerConfig chord_opt = base_opt_cfg;
    chord_opt.lr = chord_lr;
    chord_opt.min_lr = chord_lr;
    chord_opt.warmup_steps = 0U;
    chord_opt.total_steps = 0U;

    GraphedMinibatchTrainer::EpochStats st{};
    {
        const ScopedFp8ScaleFreeze fp8_freeze(mb_trainer.fp8_scales().freeze_flag, stream);
        st = mb_trainer.run_epoch_bf16(
            params,
            *impl_->chord_optim,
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
    }
    impl_->request_prefetch();

    out.ce = (st.trainable_decisions > 0U) ? st.policy_loss : -1.0;
    out.value_loss = st.value_loss;
    out.updates = st.minibatches;
    out.skips = st.nonfinite_skips;
    out.last_grad_norm = st.last_grad_norm;
    out.opt_step = st.opt_step;
    out.eff_lr = static_cast<double>(chord_lr);
    out.ran = true;
    return out;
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
    const hydra3::ModelConfig& /*cfg*/,
    const std::filesystem::path& /*manifest_path*/,
    int /*num_workers*/
) {
    throw std::runtime_error("CHORD MJAI requires HYDRA3_ENABLE_BC_RUST=ON (libhydra3_bc.a)");
}

ChordBcRunner::~ChordBcRunner() = default;

ChordStepStats ChordBcRunner::run_step(
    hydra3::PolicyParams& /*params*/,
    std::uint32_t /*ppo_opt_step*/,
    hydra3::PolicyTrainer& /*trainer*/,
    hydra3::GraphedMinibatchTrainer& /*mb_trainer*/,
    const hydra3::OptimizerConfig& /*base_opt_cfg*/,
    float /*chord_coef*/,
    cudaStream_t /*stream*/,
    bool /*chord_parabolic*/,
    bool /*detach_critic_encoder*/,
    float /*ppo_lambda*/
) {
    return {};
}
#endif

}  // namespace hydra3::cli
