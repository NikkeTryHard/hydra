#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "evaluator_v71_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "mahcu/cuda_batch.hpp"
#include "v71_host_common.hpp"

namespace hydra3::v71 {
namespace eval_detail {
namespace {

struct DualLaneGuard {
    cudaStream_t stream = nullptr;
    cudaEvent_t ev = nullptr;

    DualLaneGuard() = default;
    DualLaneGuard(const DualLaneGuard&) = delete;
    DualLaneGuard& operator=(const DualLaneGuard&) = delete;
    DualLaneGuard(DualLaneGuard&&) = delete;
    DualLaneGuard& operator=(DualLaneGuard&&) = delete;

    ~DualLaneGuard() noexcept {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
    }
};

struct EvalWorkspaceBundle {
    DualLaneGuard dual_guard;
    std::unique_ptr<V71PolicyRunner> runner_cand;
    std::unique_ptr<V71SharedForwardWorkspace> sh_ws;
    std::unique_ptr<V71SharedForwardWorkspace> sh_ws_cand;
    std::unique_ptr<V71RolloutGraphRunner> gr_run;
    std::unique_ptr<V71RolloutGraphRunner> gr_run_cand;
    std::unique_ptr<V71ForwardWorkspace> ws_cand_own;
    std::unique_ptr<V71ForwardWorkspace> ws_ref_own;

    // Declared last so stream synchronizes before runner/workspace/event destruction.
    struct CandSyncGuard {
        const DualLaneGuard* owner = nullptr;

        explicit CandSyncGuard(const DualLaneGuard* p) noexcept : owner(p) {}

        CandSyncGuard(const CandSyncGuard&) = delete;
        CandSyncGuard& operator=(const CandSyncGuard&) = delete;
        CandSyncGuard(CandSyncGuard&&) = delete;
        CandSyncGuard& operator=(CandSyncGuard&&) = delete;

        ~CandSyncGuard() noexcept {
            if (owner != nullptr && owner->stream != nullptr) {
                (void)cudaStreamSynchronize(owner->stream);
            }
        }
    } cand_sync{&dual_guard};
};

void init_mixed_refs(
    EvalState& st,
    const V71PolicyParams& cand_p,
    const std::array<const V71PolicyParams*, 3>& mixed_refs,
    PrecisionMode eval_precision,
    cudaStream_t stream,
    std::array<std::unique_ptr<V71PolicyParams>, 3>& mixed_cp
) {
    for (std::size_t oi = 0U; oi < 3U; ++oi) {
        const V71PolicyParams* src = mixed_refs[oi];
        if (src == nullptr) {
            throw std::invalid_argument("mixed_refs requires 3 non-null opponent models");
        }
        if (!workspace_configs_match(cand_p.config(), src->config())) {
            throw std::invalid_argument("mixed_refs opponent config must match candidate");
        }
        if (src->precision() != eval_precision) {
            mixed_cp[oi] = std::make_unique<V71PolicyParams>(src->config(), eval_precision);
            cp(mixed_cp[oi]->f32_base(), src->f32_base(), src->total_numel() * 4U, kD2D, stream);
            if (eval_precision == PrecisionMode::Bf16Sr) {
                mixed_cp[oi]->sync_bf16_from_f32(false, 0ULL, 0U, stream);
            }
            st.mixed_ref_p[oi] = mixed_cp[oi].get();
        } else {
            st.mixed_ref_p[oi] = src;
        }
    }
}

void setup_eval_workspaces(
    EvalState& st,
    EvalWorkspaceBundle& wb,
    V71PolicyRunner& runner,
    const V71PolicyParams& cand_p,
    const V71PolicyParams& ref_p,
    int max_g,
    int max_a,
    PrecisionMode eval_precision,
    bool use_gpu_eval,
    bool dif
) {
    if (use_gpu_eval && !dif) {
        constexpr std::array<int, 17>
            kH100Tiers{1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 168, 192, 256, 512, 768, 1024};
        int sh_b = std::max(max_g, 32);
        for (const int t : kH100Tiers) {
            if (t >= sh_b) {
                sh_b = t;
                break;
            }
        }
        const int sh_c = std::max(max_a, compute_safe_cand_cap(sh_b));
        wb.sh_ws = std::make_unique<V71SharedForwardWorkspace>(
            cand_p.config(),
            sh_b,
            sh_c,
            eval_precision,
            false
        );
        wb.gr_run = std::make_unique<V71RolloutGraphRunner>(true);
        st.sh_ws = wb.sh_ws.get();
        st.gr_run = wb.gr_run.get();
        st.ws_cand = &wb.sh_ws->workspace();
        st.ws_ref = &wb.sh_ws->workspace();
        // Zero-copy direct staging into V71SharedForwardWorkspace buffers on Hopper.
        st.gv.dst_tok_f32 = wb.sh_ws->stage_tokens_f32();
        st.gv.dst_desc = wb.sh_ws->stage_desc_i8();
        st.gv.dst_off = wb.sh_ws->stage_offsets();
        st.gv.dst_lc = wb.sh_ws->stage_legal_count();
        st.d_logits = wb.sh_ws->stage_logits_out();

        // Dedicated secondary Hopper stream & runner so candidate (~1/4 games) executes
        // concurrently with reference (~3/4 games) on every eval turn (overrideable via env).
        const char* dual_env = std::getenv("HYDRA3_H100_EVAL_DUAL_LANE");
        const bool enable_dual = (dual_env == nullptr || dual_env[0] != '0');
        if (enable_dual) {
            cuda_check(
                cudaStreamCreateWithFlags(&wb.dual_guard.stream, cudaStreamNonBlocking),
                "eval v71 cand stream"
            );
            cuda_check(
                cudaEventCreateWithFlags(&wb.dual_guard.ev, cudaEventDisableTiming),
                "eval v71 cand event"
            );
            wb.runner_cand = std::make_unique<V71PolicyRunner>(8U * 1024U * 1024U, false);
            wb.runner_cand->cublas().copy_plan_cache_from(runner.cublas());
            wb.sh_ws_cand = std::make_unique<V71SharedForwardWorkspace>(
                cand_p.config(),
                sh_b,
                sh_c,
                eval_precision,
                false
            );
            wb.gr_run_cand = std::make_unique<V71RolloutGraphRunner>(true);
            st.s_cand = wb.dual_guard.stream;
            st.ev_cand_done = wb.dual_guard.ev;
            st.runner_cand = wb.runner_cand.get();
            st.sh_ws_cand = wb.sh_ws_cand.get();
            st.gr_run_cand = wb.gr_run_cand.get();
            st.gv_cand.dst_tok_f32 = wb.sh_ws_cand->stage_tokens_f32();
            st.gv_cand.dst_desc = wb.sh_ws_cand->stage_desc_i8();
            st.gv_cand.dst_off = wb.sh_ws_cand->stage_offsets();
            st.gv_cand.dst_lc = wb.sh_ws_cand->stage_legal_count();
            st.d_logits_cand = wb.sh_ws_cand->stage_logits_out();
        }
    } else {
        wb.ws_cand_own =
            std::make_unique<V71ForwardWorkspace>(cand_p.config(), max_g, max_a, eval_precision);
        wb.ws_ref_own = dif
            ? std::make_unique<V71ForwardWorkspace>(ref_p.config(), max_g, max_a, eval_precision)
            : nullptr;
        st.ws_cand = wb.ws_cand_own.get();
        st.ws_ref = wb.ws_ref_own ? wb.ws_ref_own.get() : wb.ws_cand_own.get();
    }
}

[[nodiscard]] bool same_eval_gpu_arch(int dev_a, int dev_b) noexcept {
    int maj_a = 0;
    int min_a = 0;
    int sm_a = 0;
    int maj_b = 0;
    int min_b = 0;
    int sm_b = 0;
    const bool ok =
        (cudaDeviceGetAttribute(&maj_a, cudaDevAttrComputeCapabilityMajor, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&min_a, cudaDevAttrComputeCapabilityMinor, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&sm_a, cudaDevAttrMultiProcessorCount, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&maj_b, cudaDevAttrComputeCapabilityMajor, dev_b) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&min_b, cudaDevAttrComputeCapabilityMinor, dev_b) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&sm_b, cudaDevAttrMultiProcessorCount, dev_b) == cudaSuccess);
    if (!ok) {
        (void)cudaGetLastError();
        return false;
    }
    return (maj_a == maj_b) && (min_a == min_b) && (sm_a == sm_b);
}

}  // namespace

void finalize_eval(V71EvalResult& out, const EvalPartial& st, int blocks, std::uint64_t seed) {
    EvalResult& c = out.core;
    c.wall_blocks = blocks;
    c.completed_hanchan = 4 * blocks;
    const auto db = static_cast<double>(blocks);
    const auto cg = static_cast<double>(c.completed_hanchan);
    const double rg = cg * 3.0;
    for (std::size_t f = 0U; f < 4U; ++f) {
        c.rank_by_focal_seat[f] = static_cast<double>(st.seat_totals[f]) / db;
    }
    const int tr = st.seat_totals[0] + st.seat_totals[1] + st.seat_totals[2] + st.seat_totals[3];
    c.candidate_mean_rank = static_cast<double>(tr) / cg;
    c.placements_first_to_fourth = st.placements;
    populate_phoenix_metrics(c, st.block_placements, seed);
    c.rank_delta = (4.0 * c.candidate_mean_rank - 10.0) / 3.0;
    if (blocks >= 2) {
        const auto [lo, hi] = exact_contrast_ci_95(st.rank_sums);
        c.has_ci = true;
        c.ci_low = lo;
        c.ci_high = hi;
    }
    auto rt = [](std::uint64_t n, std::uint64_t d) noexcept {
        return (d > 0U) ? (static_cast<double>(n) / static_cast<double>(d)) : 0.0;
    };
    const SideCombat& s0 = st.side[0];
    const SideCombat& s1 = st.side[1];
    c.has_combat = true;
    c.cand_mean_score = st.score_sum[0] / cg;
    c.ref_mean_score = st.score_sum[1] / rg;
    c.cand_bust_rate = static_cast<double>(st.busts[0]) / cg;
    c.ref_bust_rate = static_cast<double>(st.busts[1]) / rg;
    c.cand_ron_per_game = static_cast<double>(s0.ron) / cg;
    c.ref_ron_per_game = static_cast<double>(s1.ron) / rg;
    c.cand_tsumo_per_game = static_cast<double>(s0.tsumo) / cg;
    c.ref_tsumo_per_game = static_cast<double>(s1.tsumo) / rg;
    c.cand_houjuu_per_game = static_cast<double>(s0.houjuu) / cg;
    c.ref_houjuu_per_game = static_cast<double>(s1.houjuu) / rg;
    c.cand_riichi_rate = rt(s0.rii_take, s0.rii_opp);
    c.ref_riichi_rate = rt(s1.rii_take, s1.rii_opp);
    c.cand_call_rate = rt(s0.call_take, s0.call_opp);
    c.ref_call_rate = rt(s1.call_take, s1.call_opp);
    c.cand_tedashi_frac = rt(s0.tedashi, s0.tedashi + s0.tsumogiri);
    c.ref_tedashi_frac = rt(s1.tedashi, s1.tedashi + s1.tsumogiri);
    out.cand_win_per_game = c.cand_ron_per_game + c.cand_tsumo_per_game;
    out.ref_win_per_game = c.ref_ron_per_game + c.ref_tsumo_per_game;
    out.d_win = out.cand_win_per_game - out.ref_win_per_game;
    out.d_houjuu = c.cand_houjuu_per_game - c.ref_houjuu_per_game;
    out.cand_opp_riichi_call_rate = rt(s0.orii_take, s0.orii_opp);
    out.ref_opp_riichi_call_rate = rt(s1.orii_take, s1.orii_opp);
    for (std::size_t b = 0U; b < 4U; ++b) {
        out.cand_fuuro_by_round[b] = rt(s0.round_call[b], s0.round_dec[b]);
        out.ref_fuuro_by_round[b] = rt(s1.round_call[b], s1.round_dec[b]);
    }
}

EvalPartial run_eval_block_range(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams& reference,
    V71PolicyRunner& runner,
    int first_block,
    int block_count,
    std::uint64_t seed,
    PrecisionMode eval_precision,
    int cohort_blocks,
    cudaStream_t stream,
    const V71OorasuOptions* cand_oorasu,
    const std::array<const V71PolicyParams*, 3>* mixed_refs
) {
    if (block_count <= 0) {
        return {};
    }
    std::unique_ptr<V71PolicyParams> cand_cp;
    std::unique_ptr<V71PolicyParams> ref_cp;
    std::array<std::unique_ptr<V71PolicyParams>, 3> mixed_cp;
    auto ensure = [&](const V71PolicyParams& src, std::unique_ptr<V71PolicyParams>& own) {
        if (src.precision() != eval_precision) {
            own = std::make_unique<V71PolicyParams>(src.config(), eval_precision);
            cp(own->f32_base(), src.f32_base(), src.total_numel() * 4U, kD2D, stream);
            if (eval_precision == PrecisionMode::Bf16Sr) {
                own->sync_bf16_from_f32(false, 0ULL, 0U, stream);
            }
        }
        return own ? static_cast<const V71PolicyParams*>(own.get()) : &src;
    };
    const V71PolicyParams* cand_p = ensure(candidate, cand_cp);
    const V71PolicyParams* ref_p = (&reference == &candidate) ? cand_p : ensure(reference, ref_cp);
    const bool has_mixed = (mixed_refs != nullptr && (*mixed_refs)[0] != nullptr);
    const int max_g = std::min(block_count, cohort_blocks) * 4;
    const int max_a = compute_safe_cand_cap(max_g);
    const bool use_gpu_eval = query_device_profile().is_h100 && !has_mixed;
    EvalState st(max_g, max_a, stream, use_gpu_eval);
    if (has_mixed) {
        init_mixed_refs(st, *cand_p, *mixed_refs, eval_precision, stream, mixed_cp);
    }
    init_eval_oorasu(st, cand_oorasu, stream);
    const bool dif = !workspace_configs_match(cand_p->config(), ref_p->config());
    EvalWorkspaceBundle wb;
    setup_eval_workspaces(
        st,
        wb,
        runner,
        *cand_p,
        *ref_p,
        max_g,
        max_a,
        eval_precision,
        use_gpu_eval,
        dif
    );
    if (stream == nullptr) {
        cuda_check(cudaStreamSynchronize(nullptr), "eval v71 init sync");
    }
    st.cand_p = cand_p;
    st.ref_p = ref_p;
    st.runner = &runner;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    const auto mg = static_cast<std::size_t>(max_g);
    std::vector<mahcu::u64> h_seeds(mg);
    std::vector<mahcu::i32> h_sc(mg * 4U);
    std::vector<mahcu::u8> h_rk(mg * 4U);
    std::unique_ptr<mahcu::CudaBatch> batch;
    int batch_g = 0;
    for (int off = 0; off < block_count; off += cohort_blocks) {
        const int cb = std::min(cohort_blocks, block_count - off);
        const int games = cb * 4;
        st.turn.cap_dec = static_cast<std::uint32_t>(games);
        st.turn.cap_act = static_cast<std::uint32_t>(compute_safe_cand_cap(games));
        for (int i = 0; i < cb; ++i) {
            const auto bi = static_cast<std::uint64_t>(first_block) +
                static_cast<std::uint64_t>(off) + static_cast<std::uint64_t>(i);
            const auto w = derive_seed(seed, "v71/eval/wall", bi);
            std::fill_n(&h_seeds[static_cast<std::size_t>(i) * 4U], 4, w);
        }
        if (batch == nullptr || batch_g != games) {
            batch = std::make_unique<mahcu::CudaBatch>(tables, ecfg, games, seed);
            batch_g = games;
        }
        batch->reset_with_host_seeds(h_seeds.data());
        cudaStream_t rs =
            (stream != nullptr) ? stream : static_cast<cudaStream_t>(batch->device_views().stream);
        st.mixed_block_base = first_block + off;
        run_chunk(st, *batch, games, rs);
        batch->download_outcomes(h_sc.data(), h_rk.data());
        for (int i = 0; i < cb; ++i) {
            int rsum = 0;
            std::array<int, 4> bp{};
            for (std::size_t f = 0U; f < 4U; ++f) {
                const auto b4 = (static_cast<std::size_t>(i) * 4U + f) * 4U;
                const int r = static_cast<int>(h_rk[b4 + f]);
                rsum += r;
                st.seat_totals[f] += r;
                if (r >= 1 && r <= 4) {
                    ++st.placements[static_cast<std::size_t>(r - 1)];
                    ++bp[static_cast<std::size_t>(r - 1)];
                }
                for (std::size_t s = 0U; s < 4U; ++s) {
                    const mahcu::i32 pts = h_sc[b4 + s];
                    st.score_sum[(s == f) ? 0U : 1U] += static_cast<double>(pts);
                    st.busts[(s == f) ? 0U : 1U] += (pts < 0) ? 1ULL : 0ULL;
                }
            }
            st.rank_sums.push_back(rsum);
            st.block_placements.push_back(bp);
        }
    }
    EvalPartial out{};
    out.rank_sums = std::move(st.rank_sums);
    out.block_placements = std::move(st.block_placements);
    out.seat_totals = st.seat_totals;
    out.placements = st.placements;
    out.score_sum = st.score_sum;
    out.busts = st.busts;
    out.side = st.side;
    return out;
}

}  // namespace eval_detail

V71EvalResult evaluate_v71_paired_gpu(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams& reference,
    V71PolicyRunner& runner,
    int blocks,
    std::uint64_t seed,
    PrecisionMode eval_precision,
    int cohort_blocks,
    cudaStream_t stream,
    const V71OorasuOptions* cand_oorasu
) {
    if (blocks <= 0 || cohort_blocks <= 0) {
        throw std::invalid_argument("evaluate_v71_paired_gpu requires positive blocks and cohort");
    }
    const auto t0 = std::chrono::steady_clock::now();
    const eval_detail::EvalPartial partial = eval_detail::run_eval_block_range(
        tables,
        candidate,
        reference,
        runner,
        0,
        blocks,
        seed,
        eval_precision,
        cohort_blocks,
        stream,
        cand_oorasu
    );
    V71EvalResult out{};
    eval_detail::finalize_eval(out, partial, blocks, seed);
    const auto dt = std::chrono::steady_clock::now() - t0;
    out.core.elapsed_ms = std::chrono::duration<double, std::milli>(dt).count();
    return out;
}

V71EvalResult evaluate_v71_paired_multi_gpu(
    const mahcu::Tables& tables,
    std::span<const V71PolicyParams* const> candidates,
    std::span<const V71PolicyParams* const> references,
    std::span<V71PolicyRunner* const> runners,
    std::span<const int> device_ids,
    int blocks,
    std::uint64_t seed,
    PrecisionMode eval_precision,
    int cohort_blocks,
    std::span<const cudaStream_t> streams,
    const V71OorasuOptions* cand_oorasu
) {
    if (blocks <= 0 || cohort_blocks <= 0) {
        throw std::invalid_argument(
            "evaluate_v71_paired_multi_gpu requires positive blocks and cohort"
        );
    }
    const std::size_t world = device_ids.size();
    if (world == 0U || candidates.size() != world || references.size() != world ||
        runners.size() != world || (!streams.empty() && streams.size() != world)) {
        throw std::invalid_argument("evaluate_v71_paired_multi_gpu mismatched rank span sizes");
    }
    for (std::size_t r = 0U; r < world; ++r) {
        if (candidates[r] == nullptr || references[r] == nullptr || runners[r] == nullptr) {
            throw std::invalid_argument("evaluate_v71_paired_multi_gpu null rank dependency");
        }
    }
    if (world == 1U) {
        const ScopedCudaDevice dev_guard(device_ids[0], "eval v71 multi set dev 0");
        return evaluate_v71_paired_gpu(
            tables,
            *candidates[0],
            *references[0],
            *runners[0],
            blocks,
            seed,
            eval_precision,
            cohort_blocks,
            streams.empty() ? nullptr : streams[0],
            cand_oorasu
        );
    }
    const auto t0 = std::chrono::steady_clock::now();
    {
        const ScopedCudaDevice pre_copy_dev;
        for (std::size_t r = 1U; r < world; ++r) {
            if (eval_detail::same_eval_gpu_arch(device_ids[0], device_ids[r])) {
                cuda_check(cudaSetDevice(device_ids[r]), "eval v71 multi copy plan dev");
                runners[r]->cublas().copy_plan_cache_from(runners[0]->cublas());
            }
        }
    }
    std::vector<eval_detail::EvalPartial> partials(world);
    std::vector<std::exception_ptr> errs(world);
    {
        std::vector<std::jthread> threads;
        threads.reserve(world);
        for (std::size_t r = 0U; r < world; ++r) {
            const auto bu = static_cast<std::size_t>(blocks);
            const int start_b = static_cast<int>((bu * r) / world);
            const int end_b = static_cast<int>((bu * (r + 1U)) / world);
            const int cnt_b = end_b - start_b;
            if (cnt_b <= 0) {
                continue;
            }
            cudaStream_t st = streams.empty() ? nullptr : streams[r];
            threads.emplace_back([&, r, start_b, cnt_b, st] {
                try {
                    cuda_check(cudaSetDevice(device_ids[r]), "eval v71 multi set dev");
                    partials[r] = eval_detail::run_eval_block_range(
                        tables,
                        *candidates[r],
                        *references[r],
                        *runners[r],
                        start_b,
                        cnt_b,
                        seed,
                        eval_precision,
                        cohort_blocks,
                        st,
                        cand_oorasu
                    );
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
    eval_detail::EvalPartial merged{};
    merged.rank_sums.reserve(static_cast<std::size_t>(blocks));
    merged.block_placements.reserve(static_cast<std::size_t>(blocks));
    for (const auto& part : partials) {
        merged.merge_from(part);
    }
    V71EvalResult out{};
    eval_detail::finalize_eval(out, merged, blocks, seed);
    const auto dt = std::chrono::steady_clock::now() - t0;
    out.core.elapsed_ms = std::chrono::duration<double, std::milli>(dt).count();
    return out;
}

bool should_dispatch_v71_eval(const std::vector<std::string>& args) {
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--v71" || a == "--arch=v7.1" ||
            (a == "--arch" && i + 1U < args.size() && args[i + 1U] == "v7.1") ||
            (!a.starts_with('-') && is_v71_checkpoint(a))) {
            return true;
        }
    }
    return false;
}

}  // namespace hydra3::v71
