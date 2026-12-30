#include "hydra3/evaluator.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/seed.hpp"
#include "hydra3/slot_layout.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/state.hpp"

namespace hydra3 {

namespace {

int align_eval_batch(int n, int ws_games) noexcept {
    if (n <= 16) {
        return std::min(16, ws_games);
    }
    const bool wide = query_device_profile().use_wide_bucket_steps;
    int step = (n > 256) ? 64 : ((n > 128) ? 32 : 16);
    if (wide && n > 512) {
        step = (n > 1024) ? 256 : 128;
    }
    return std::min(((n + step - 1) / step) * step, ws_games);
}

int align_eval_acts(int b_buck, int a_max, int ws_acts) noexcept {
    const int a_need = std::max(a_max, 1);
    const int t0 = std::min(ws_acts, std::max(((b_buck * 12 + 127) / 128) * 128, 256));
    if (a_need <= t0) {
        return t0;
    }
    const int t1 = std::min(ws_acts, std::max(((b_buck * 16 + 127) / 128) * 128, 256));
    if (a_need <= t1) {
        return t1;
    }
    return ws_acts;
}

void fft_inplace(std::vector<std::complex<double>>& a, bool invert) {
    const std::size_t n = a.size();
    for (std::size_t i = 1U, j = 0U; i < n; ++i) {
        std::size_t bit = n >> 1U;
        for (; (j & bit) != 0U; bit >>= 1U) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }
    for (std::size_t len = 2U; len <= n; len <<= 1U) {
        const double ang =
            2.0 * std::numbers::pi / static_cast<double>(len) * (invert ? 1.0 : -1.0);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0U; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            const std::size_t half = len >> 1U;
            for (std::size_t j = 0U; j < half; ++j) {
                const auto u = a[i + j];
                const auto v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (invert) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) {
            x *= inv_n;
        }
    }
}

}  // namespace

std::pair<double, double> exact_contrast_ci_95(const std::vector<int>& rank_sums) {
    const std::size_t n = rank_sums.size();
    if (n < 2U) {
        return {0.0, 0.0};
    }
    std::array<double, 13> p{};
    for (const int s : rank_sums) {
        const int k = s - 4;
        if (k < 0 || k > 12) {
            throw std::invalid_argument("rank_sum outside [4, 16]");
        }
        p[static_cast<std::size_t>(k)] += 1.0 / static_cast<double>(n);
    }

    const std::size_t max_t = 12U * n;
    std::vector<double> dist;

    if (n <= 256U) {
        // Exact iterative 13-tap discrete convolution.
        dist.assign(1U, 1.0);
        std::vector<double> next;
        for (std::size_t step = 0U; step < n; ++step) {
            next.assign(dist.size() + 12U, 0.0);
            for (std::size_t s = 0U; s < dist.size(); ++s) {
                const double ds = dist[s];
                if (ds == 0.0) {
                    continue;
                }
                for (std::size_t k = 0U; k < 13U; ++k) {
                    const double pk = p[k];
                    if (pk > 0.0) {
                        next[s + k] += ds * pk;
                    }
                }
            }
            dist.swap(next);
        }
    } else {
        // Exact double-precision FFT convolution raised to the nth power.
        std::size_t fft_n = 1U;
        while (fft_n < max_t + 1U) {
            fft_n <<= 1U;
        }
        std::vector<std::complex<double>> spec(fft_n, {0.0, 0.0});
        for (std::size_t k = 0U; k < 13U; ++k) {
            spec[k] = {p[k], 0.0};
        }
        fft_inplace(spec, false);
        for (auto& z : spec) {
            z = std::pow(z, static_cast<int>(n));
        }
        fft_inplace(spec, true);
        dist.resize(max_t + 1U);
        double total = 0.0;
        for (std::size_t t = 0U; t <= max_t; ++t) {
            const double v = std::max(0.0, spec[t].real());
            dist[t] = v;
            total += v;
        }
        if (total > 0.0) {
            const double inv = 1.0 / total;
            for (double& v : dist) {
                v *= inv;
            }
        }
    }

    // Invert CDF at 0.025 and 0.975 (matches inverted_cdf quantile definition).
    std::size_t t_lo = max_t;
    std::size_t t_hi = max_t;
    bool got_lo = false;
    double cdf = 0.0;
    for (std::size_t t = 0U; t <= max_t; ++t) {
        cdf += dist[t];
        if (!got_lo && cdf >= 0.025) {
            t_lo = t;
            got_lo = true;
        }
        if (cdf >= 0.975) {
            t_hi = t;
            break;
        }
    }
    const auto dn = static_cast<double>(n);
    const double ci_lo = (static_cast<double>(t_lo) - 6.0 * dn) / (3.0 * dn);
    const double ci_hi = (static_cast<double>(t_hi) - 6.0 * dn) / (3.0 * dn);
    return {ci_lo, ci_hi};
}

namespace {

struct EvalBuffers {
    mahcu::CompactArchiveViews turn_arch{};
    std::uint32_t* d_cand_counts = nullptr;
    std::uint32_t* d_ref_counts = nullptr;
    std::int32_t* cand_ids = nullptr;
    std::uint32_t* cand_off = nullptr;
    std::uint8_t* cand_lc = nullptr;
    std::int32_t* ref_ids = nullptr;
    std::uint32_t* ref_off = nullptr;
    std::uint8_t* ref_lc = nullptr;
    std::uint16_t* sub_tok = nullptr;
    std::int8_t* sub_desc = nullptr;
    float* sub_log = nullptr;
    std::uint32_t* d_cand_stats = nullptr;
    std::uint32_t* d_ref_stats = nullptr;
    int ws_games = 0;
    int ws_acts = 0;
};

struct PinnedEvalCounts {
    std::uint32_t* data = nullptr;

    PinnedEvalCounts() {
        void* ptr = nullptr;
        cuda_check(
            cudaHostAlloc(&ptr, 8U * sizeof(std::uint32_t), cudaHostAllocDefault),
            "eval pinned counts alloc"
        );
        data = static_cast<std::uint32_t*>(ptr);
    }

    ~PinnedEvalCounts() noexcept {
        if (data != nullptr) {
            (void)cudaFreeHost(data);
            data = nullptr;
        }
    }

    PinnedEvalCounts(const PinnedEvalCounts&) = delete;
    PinnedEvalCounts& operator=(const PinnedEvalCounts&) = delete;
    PinnedEvalCounts(PinnedEvalCounts&&) = delete;
    PinnedEvalCounts& operator=(PinnedEvalCounts&&) = delete;
};

struct EvalGraphCache {
    const mahcu::CudaBatch* cap_batch = nullptr;
    int cap_games = 0;
    cudaGraphExec_t pre_exec = nullptr;
    cudaGraphExec_t step_exec = nullptr;
    std::vector<std::pair<std::uint64_t, cudaGraphExec_t>> side_execs;

    EvalGraphCache() = default;

    ~EvalGraphCache() noexcept {
        clear_all();
    }

    EvalGraphCache(const EvalGraphCache&) = delete;
    EvalGraphCache& operator=(const EvalGraphCache&) = delete;
    EvalGraphCache(EvalGraphCache&&) = delete;
    EvalGraphCache& operator=(EvalGraphCache&&) = delete;

    void clear_all() noexcept {
        if (pre_exec != nullptr) {
            (void)cudaGraphExecDestroy(pre_exec);
            pre_exec = nullptr;
        }
        if (step_exec != nullptr) {
            (void)cudaGraphExecDestroy(step_exec);
            step_exec = nullptr;
        }
        for (const auto& kv : side_execs) {
            if (kv.second != nullptr) {
                (void)cudaGraphExecDestroy(kv.second);
            }
        }
        side_execs.clear();
        cap_batch = nullptr;
        cap_games = 0;
    }
};

struct EvalSideView {
    const std::int32_t* ids = nullptr;
    std::uint32_t* offs = nullptr;
    std::uint8_t* lcs = nullptr;
    const std::uint32_t* d_counts = nullptr;
    std::uint32_t* d_stats = nullptr;
    std::uint32_t* d_other_stats = nullptr;
    bool is_ref = false;
};

void ensure_eval_batch_graphs(
    EvalGraphCache& cache,
    mahcu::CudaBatch& batch,
    const EvalBuffers& eb,
    std::int32_t* ext_actions,
    int games,
    cudaStream_t stream
) {
    if (cache.cap_batch == &batch && cache.cap_games == games && cache.pre_exec != nullptr &&
        cache.step_exec != nullptr) {
        return;
    }
    cache.clear_all();

    cudaGraph_t pre_g = nullptr;
    cuda_check(
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
        "eval pre capture begin"
    );
    kernels::launch_reset_turn_stage(
        eb.turn_arch.d_dec_cursor,
        eb.turn_arch.d_act_cursor,
        eb.turn_arch.d_turn_active,
        eb.turn_arch.legal_count,
        games,
        stream
    );
    batch.encode_packet_compact_async(eb.turn_arch, stream);
    kernels::launch_eval_partition_turn_bypass_forced(
        eb.turn_arch.slot,
        eb.turn_arch.seat,
        eb.turn_arch.legal_count,
        eb.turn_arch.offsets,
        eb.turn_arch.desc_i8,
        eb.turn_arch.d_dec_cursor,
        eb.cand_ids,
        eb.cand_off,
        eb.cand_lc,
        eb.d_cand_counts,
        eb.ref_ids,
        eb.ref_off,
        eb.ref_lc,
        eb.d_ref_counts,
        ext_actions,
        3U,
        games,
        stream,
        eb.d_cand_stats,
        eb.d_ref_stats
    );
    cuda_check(cudaStreamEndCapture(stream, &pre_g), "eval pre capture end");
    cuda_check(cudaGraphInstantiate(&cache.pre_exec, pre_g, 0), "eval pre instantiate");
    (void)cudaGraphDestroy(pre_g);

    cudaGraph_t step_g = nullptr;
    cuda_check(
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
        "eval step capture begin"
    );
    batch.step_cohort_async(ext_actions, stream);
    cuda_check(cudaStreamEndCapture(stream, &step_g), "eval step capture end");
    cuda_check(cudaGraphInstantiate(&cache.step_exec, step_g, 0), "eval step instantiate");
    (void)cudaGraphDestroy(step_g);

    cache.cap_batch = &batch;
    cache.cap_games = games;
}

void run_eval_side_graphed(
    EvalGraphCache& cache,
    const EvalBuffers& eb,
    const PolicyParams& pol,
    PolicyForwardWorkspace& ws,
    const EvalSideView& side,
    PolicyRunner& runner,
    std::int32_t* ext_actions,
    int b_buck,
    int a_buck,
    cudaStream_t stream
) {
    const std::uint64_t key = (side.is_ref ? (std::uint64_t{1} << 63U) : std::uint64_t{0}) |
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(b_buck)) << 32U) |
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(a_buck));
    cudaGraphExec_t exec = nullptr;
    for (const auto& kv : cache.side_execs) {
        if (kv.first == key) {
            exec = kv.second;
            break;
        }
    }
    if (exec == nullptr) {
        runner.prepare_bf16(pol.config(), b_buck, a_buck, stream);
        cudaGraph_t graph = nullptr;
        cuda_check(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "eval side capture begin"
        );
        kernels::launch_eval_gather_subset_device(
            eb.turn_arch.tokens,
            eb.turn_arch.desc_i8,
            eb.turn_arch.offsets,
            side.ids,
            side.offs,
            side.lcs,
            side.d_counts,
            eb.sub_tok,
            eb.sub_desc,
            b_buck,
            a_buck,
            stream
        );
        runner.forward_ragged_bf16(
            pol,
            ws,
            reinterpret_cast<const __nv_bfloat16*>(eb.sub_tok),
            eb.sub_desc,
            side.offs,
            side.lcs,
            b_buck,
            a_buck,
            eb.sub_log,
            nullptr,
            stream
        );
        kernels::launch_eval_argmax_scatter_device(
            eb.sub_log,
            eb.sub_desc,
            side.ids,
            side.offs,
            side.lcs,
            eb.turn_arch.slot,
            side.d_counts,
            ext_actions,
            b_buck,
            stream,
            side.d_stats,
            eb.turn_arch.seat,
            side.d_other_stats
        );
        cuda_check(cudaStreamEndCapture(stream, &graph), "eval side capture end");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "eval side instantiate");
        (void)cudaGraphDestroy(graph);
        cache.side_execs.emplace_back(key, exec);
    }
    cuda_check(cudaGraphLaunch(exec, stream), "eval side launch");
}

void run_eval_turn_loop(
    mahcu::CudaBatch& batch,
    const PolicyParams& candidate,
    const PolicyParams& reference,
    PolicyRunner& runner,
    PolicyForwardWorkspace& ws_cand,
    PolicyForwardWorkspace& ws_ref,
    const EvalBuffers& eb,
    PinnedEvalCounts& pinned,
    EvalGraphCache& cache,
    int games
) {
    mahcu::DeviceViews views = batch.device_views();
    auto* stream = static_cast<cudaStream_t>(views.stream);
    ensure_eval_batch_graphs(cache, batch, eb, views.ext_actions, games, stream);
    cuda_check(
        cudaMemsetAsync(
            views.ext_actions,
            0,
            static_cast<std::size_t>(games) * sizeof(mahcu::i32),
            stream
        ),
        "eval zero ext_actions"
    );

    const EvalSideView cand_side{
        eb.cand_ids,
        eb.cand_off,
        eb.cand_lc,
        eb.d_cand_counts,
        eb.d_cand_stats,
        eb.d_ref_stats,
        false,
    };
    const EvalSideView ref_side{
        eb.ref_ids,
        eb.ref_off,
        eb.ref_lc,
        eb.d_ref_counts,
        eb.d_ref_stats,
        eb.d_cand_stats,
        true,
    };

    for (int turn = 0; turn < 4096; ++turn) {
        cuda_check(cudaGraphLaunch(cache.pre_exec, stream), "eval pre launch");
        cuda_check(
            cudaMemcpyAsync(
                pinned.data,
                eb.turn_arch.d_dec_cursor,
                8U * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "eval read counts"
        );
        cuda_check(cudaStreamSynchronize(stream), "eval sync counts");

        if (pinned.data[0] == 0U) {
            break;
        }
        const int n_cand = static_cast<int>(pinned.data[4]);
        const int a_cand = static_cast<int>(pinned.data[5]);
        const int n_ref = static_cast<int>(pinned.data[6]);
        const int a_ref = static_cast<int>(pinned.data[7]);

        // Use identical padded bucket dimensions for candidate and reference so
        // cuBLASLt picks matching algorithms on both sides.
        if (n_cand > 0 || n_ref > 0) {
            const int b_buck = align_eval_batch(std::max(n_cand, n_ref), eb.ws_games);
            const int a_buck = align_eval_acts(b_buck, std::max(a_cand, a_ref), eb.ws_acts);
            if (n_cand > 0) {
                run_eval_side_graphed(
                    cache,
                    eb,
                    candidate,
                    ws_cand,
                    cand_side,
                    runner,
                    views.ext_actions,
                    b_buck,
                    a_buck,
                    stream
                );
            }
            if (n_ref > 0) {
                run_eval_side_graphed(
                    cache,
                    eb,
                    reference,
                    ws_ref,
                    ref_side,
                    runner,
                    views.ext_actions,
                    b_buck,
                    a_buck,
                    stream
                );
            }
        }
        cuda_check(cudaGraphLaunch(cache.step_exec, stream), "eval step launch");
    }
}

void accum_eval_batch_outcomes(
    int cb,
    const std::vector<mahcu::i32>& h_scores,
    const std::vector<mahcu::u8>& h_ranks,
    std::array<int, 4>& seat_totals,
    std::array<int, 4>& placements,
    std::vector<int>& rank_sums,
    std::vector<std::array<int, 4>>& block_placements,
    double& cand_score_sum,
    double& ref_score_sum,
    std::uint64_t& cand_busts,
    std::uint64_t& ref_busts
) {
    for (int i = 0; i < cb; ++i) {
        int rsum = 0;
        std::array<int, 4> bp{0, 0, 0, 0};
        for (int focal = 0; focal < 4; ++focal) {
            const int lane = i * 4 + focal;
            const int rank = static_cast<int>(
                h_ranks[static_cast<std::size_t>(lane) * 4U + static_cast<std::size_t>(focal)]
            );
            rsum += rank;
            seat_totals[static_cast<std::size_t>(focal)] += rank;
            if (rank >= 1 && rank <= 4) {
                placements[static_cast<std::size_t>(rank - 1)] += 1;
                bp[static_cast<std::size_t>(rank - 1)] += 1;
            }
            for (int s = 0; s < 4; ++s) {
                const mahcu::i32 sc =
                    h_scores[static_cast<std::size_t>(lane) * 4U + static_cast<std::size_t>(s)];
                const bool is_cand = (s == focal);
                (is_cand ? cand_score_sum : ref_score_sum) += static_cast<double>(sc);
                (is_cand ? cand_busts : ref_busts) += (sc < 0) ? 1ULL : 0ULL;
            }
        }
        rank_sums.push_back(rsum);
        block_placements.push_back(bp);
    }
}

void populate_eval_combat_stats(
    EvalResult& res,
    const EvalBuffers& eb,
    double cand_score_sum,
    double ref_score_sum,
    std::uint64_t cand_busts,
    std::uint64_t ref_busts
) {
    if (res.completed_hanchan <= 0) {
        return;
    }
    std::array<std::uint32_t, kernels::kEvalSideStatsCount> cs{};
    std::array<std::uint32_t, kernels::kEvalSideStatsCount> rs{};
    cuda_check(
        cudaMemcpy(cs.data(), eb.d_cand_stats, sizeof(cs), cudaMemcpyDeviceToHost),
        "eval cand stats D2H"
    );
    cuda_check(
        cudaMemcpy(rs.data(), eb.d_ref_stats, sizeof(rs), cudaMemcpyDeviceToHost),
        "eval ref stats D2H"
    );
    const auto cg = static_cast<double>(res.completed_hanchan);
    const double rg = cg * 3.0;
    using E = EvalSideStatSlot;
    auto rate = [](std::uint32_t num, std::uint32_t den) noexcept {
        return (den > 0U) ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    };
    res.has_combat = true;
    res.cand_mean_score = cand_score_sum / cg;
    res.ref_mean_score = ref_score_sum / rg;
    res.cand_bust_rate = static_cast<double>(cand_busts) / cg;
    res.ref_bust_rate = static_cast<double>(ref_busts) / rg;
    res.cand_ron_per_game = static_cast<double>(cs[slot_idx(E::Ron)]) / cg;
    res.ref_ron_per_game = static_cast<double>(rs[slot_idx(E::Ron)]) / rg;
    res.cand_tsumo_per_game = static_cast<double>(cs[slot_idx(E::Tsumo)]) / cg;
    res.ref_tsumo_per_game = static_cast<double>(rs[slot_idx(E::Tsumo)]) / rg;
    res.cand_houjuu_per_game = static_cast<double>(cs[slot_idx(E::Houjuu)]) / cg;
    res.ref_houjuu_per_game = static_cast<double>(rs[slot_idx(E::Houjuu)]) / rg;
    res.cand_riichi_rate = rate(cs[slot_idx(E::RiichiTake)], cs[slot_idx(E::RiichiOpp)]);
    res.ref_riichi_rate = rate(rs[slot_idx(E::RiichiTake)], rs[slot_idx(E::RiichiOpp)]);
    res.cand_call_rate = rate(cs[slot_idx(E::CallTake)], cs[slot_idx(E::CallOpp)]);
    res.ref_call_rate = rate(rs[slot_idx(E::CallTake)], rs[slot_idx(E::CallOpp)]);
    const auto cd = cs[slot_idx(E::Tedashi)] + cs[slot_idx(E::Tsumogiri)];
    const auto rd = rs[slot_idx(E::Tedashi)] + rs[slot_idx(E::Tsumogiri)];
    res.cand_tedashi_frac = rate(cs[slot_idx(E::Tedashi)], cd);
    res.ref_tedashi_frac = rate(rs[slot_idx(E::Tedashi)], rd);
}

}  // namespace

void populate_phoenix_metrics(
    EvalResult& res,
    const std::vector<std::array<int, 4>>& block_placements,
    std::uint64_t seed
) {
    const auto& placements = res.placements_first_to_fourth;
    const auto n1 = static_cast<double>(placements[0]);
    const auto n2 = static_cast<double>(placements[1]);
    const auto n4 = static_cast<double>(placements[3]);
    const auto total =
        static_cast<double>(placements[0] + placements[1] + placements[2] + placements[3]);
    res.has_d_star = false;
    res.d_star_phoenix = 0.0;
    res.has_d_star_ci = false;
    res.d_star_ci_low = 0.0;
    res.d_star_ci_high = 0.0;
    res.p4_zero_replicates = 0;
    res.delta_pt_7d = 0.0;
    res.delta_pt_9d = 0.0;
    res.delta_pt_10d = 0.0;
    res.has_pt10_ci = false;
    res.pt10_ci_low = 0.0;
    res.pt10_ci_high = 0.0;
    if (total <= 0.0) {
        return;
    }
    const double p1 = n1 / total;
    const double p2 = n2 / total;
    const double p4 = n4 / total;
    res.delta_pt_7d = 90.0 * p1 + 45.0 * p2 - 135.0 * p4;
    res.delta_pt_9d = 90.0 * p1 + 45.0 * p2 - 165.0 * p4;
    res.delta_pt_10d = 90.0 * p1 + 45.0 * p2 - 180.0 * p4;
    if (placements[3] > 0) {
        res.has_d_star = true;
        res.d_star_phoenix = (6.0 * n1 + 3.0 * n2) / n4 - 2.0;
    }

    const std::size_t n_blocks = block_placements.size();
    if (n_blocks < 2U) {
        return;
    }
    constexpr int kBootDraws = 2000;
    std::mt19937_64 rng(derive_seed(seed, "eval/phoenix_boot", 0ULL));
    std::uniform_int_distribution<std::size_t> dist(0U, n_blocks - 1U);
    std::vector<double> pt10_samples;
    std::vector<double> dstar_samples;
    pt10_samples.reserve(static_cast<std::size_t>(kBootDraws));
    dstar_samples.reserve(static_cast<std::size_t>(kBootDraws));

    for (int r = 0; r < kBootDraws; ++r) {
        double b1 = 0.0;
        double b2 = 0.0;
        double b3 = 0.0;
        double b4 = 0.0;
        for (std::size_t j = 0U; j < n_blocks; ++j) {
            const auto& bp = block_placements[dist(rng)];
            b1 += static_cast<double>(bp[0]);
            b2 += static_cast<double>(bp[1]);
            b3 += static_cast<double>(bp[2]);
            b4 += static_cast<double>(bp[3]);
        }
        const double btot = b1 + b2 + b3 + b4;
        if (btot > 0.0) {
            pt10_samples.push_back((90.0 * b1 + 45.0 * b2 - 180.0 * b4) / btot);
        }
        if (b4 > 0.0) {
            dstar_samples.push_back((6.0 * b1 + 3.0 * b2) / b4 - 2.0);
        } else {
            ++res.p4_zero_replicates;
        }
    }
    auto emp_ci = [](std::vector<double>& s) -> std::pair<double, double> {
        std::ranges::sort(s);
        const std::size_t m = s.size();
        const auto lo = static_cast<std::size_t>(std::floor(0.025 * static_cast<double>(m - 1U)));
        const auto hi = static_cast<std::size_t>(std::ceil(0.975 * static_cast<double>(m - 1U)));
        return {s[lo], s[hi]};
    };
    if (pt10_samples.size() >= 2U) {
        const auto [lo, hi] = emp_ci(pt10_samples);
        res.has_pt10_ci = true;
        res.pt10_ci_low = lo;
        res.pt10_ci_high = hi;
    }
    if (res.p4_zero_replicates == 0 && dstar_samples.size() >= 2U) {
        const auto [lo, hi] = emp_ci(dstar_samples);
        res.has_d_star_ci = true;
        res.d_star_ci_low = lo;
        res.d_star_ci_high = hi;
    }
}

EvalResult evaluate_paired_gpu(
    const mahcu::Tables& tables,
    const PolicyParams& candidate,
    const PolicyParams& reference,
    PolicyRunner& runner,
    int blocks,
    std::uint64_t seed,
    int cohort_blocks
) {
    if (blocks <= 0 || cohort_blocks <= 0) {
        throw std::invalid_argument("evaluate_paired_gpu requires positive blocks and cohort");
    }
    const ScopedRunnerBf16 bf16_guard(runner);
    const auto t0 = std::chrono::steady_clock::now();

    const int max_cb = std::min(blocks, cohort_blocks);
    const int max_games = max_cb * 4;
    const int max_turn_acts = max_games * 24;
    const int ws_games = std::max(max_games, 16);
    const int ws_acts = std::max(max_turn_acts, 128);
    const std::size_t tok_elems =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);

    ArenaPlanner pl;
    const std::size_t o_tok =
        pl.reserve<std::uint16_t>(static_cast<std::size_t>(ws_games) * tok_elems);
    const std::size_t o_desc =
        pl.reserve<std::int8_t>(static_cast<std::size_t>(ws_acts) * kActionWidth);
    const std::size_t o_off = pl.reserve<std::uint32_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_lc = pl.reserve<std::uint8_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_slot = pl.reserve<std::uint16_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_seat = pl.reserve<std::uint8_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_map = pl.reserve<std::int32_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_cur = pl.reserve<std::uint32_t>(8U);
    const std::size_t o_c_ids = pl.reserve<std::int32_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_c_off = pl.reserve<std::uint32_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_c_lc = pl.reserve<std::uint8_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_r_ids = pl.reserve<std::int32_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_r_off = pl.reserve<std::uint32_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_r_lc = pl.reserve<std::uint8_t>(static_cast<std::size_t>(ws_games));
    const std::size_t o_sub_tok =
        pl.reserve<std::uint16_t>(static_cast<std::size_t>(ws_games) * tok_elems);
    const std::size_t o_sub_desc =
        pl.reserve<std::int8_t>(static_cast<std::size_t>(ws_acts) * kActionWidth);
    const std::size_t o_sub_log = pl.reserve<float>(static_cast<std::size_t>(ws_acts));
    const std::size_t o_c_st = pl.reserve<std::uint32_t>(kernels::kEvalSideStatsCount);
    const std::size_t o_r_st = pl.reserve<std::uint32_t>(kernels::kEvalSideStatsCount);

    GpuArena arena(pl.total_bytes(256U));
    arena.zero_async(nullptr);

    EvalBuffers eb{};
    eb.ws_games = ws_games;
    eb.ws_acts = ws_acts;
    eb.turn_arch.tokens = arena.at<std::uint16_t>(o_tok);
    eb.turn_arch.desc_i8 = arena.at<std::int8_t>(o_desc);
    eb.turn_arch.offsets = arena.at<std::uint32_t>(o_off);
    eb.turn_arch.legal_count = arena.at<std::uint8_t>(o_lc);
    eb.turn_arch.slot = arena.at<std::uint16_t>(o_slot);
    eb.turn_arch.seat = arena.at<std::uint8_t>(o_seat);
    eb.turn_arch.turn_dec_map = arena.at<std::int32_t>(o_map);
    auto* cur = arena.at<std::uint32_t>(o_cur);
    eb.turn_arch.d_dec_cursor = cur + 0;
    eb.turn_arch.d_act_cursor = cur + 1;
    eb.turn_arch.d_turn_active = nullptr;
    eb.d_cand_counts = cur + 4;
    eb.d_ref_counts = cur + 6;
    eb.cand_ids = arena.at<std::int32_t>(o_c_ids);
    eb.cand_off = arena.at<std::uint32_t>(o_c_off);
    eb.cand_lc = arena.at<std::uint8_t>(o_c_lc);
    eb.ref_ids = arena.at<std::int32_t>(o_r_ids);
    eb.ref_off = arena.at<std::uint32_t>(o_r_off);
    eb.ref_lc = arena.at<std::uint8_t>(o_r_lc);
    eb.sub_tok = arena.at<std::uint16_t>(o_sub_tok);
    eb.sub_desc = arena.at<std::int8_t>(o_sub_desc);
    eb.sub_log = arena.at<float>(o_sub_log);
    eb.d_cand_stats = arena.at<std::uint32_t>(o_c_st);
    eb.d_ref_stats = arena.at<std::uint32_t>(o_r_st);

    PolicyForwardWorkspace ws_cand(candidate.config(), ws_games, ws_acts, false);
    PolicyForwardWorkspace ws_ref(reference.config(), ws_games, ws_acts, false);
    cuda_check(cudaStreamSynchronize(nullptr), "eval arena init sync");

    std::vector<int> rank_sums;
    rank_sums.reserve(static_cast<std::size_t>(blocks));
    std::vector<std::array<int, 4>> block_placements;
    block_placements.reserve(static_cast<std::size_t>(blocks));
    std::array<int, 4> seat_totals{0, 0, 0, 0};
    std::array<int, 4> placements{0, 0, 0, 0};
    double cand_score_sum = 0.0;
    double ref_score_sum = 0.0;
    std::uint64_t cand_busts = 0U;
    std::uint64_t ref_busts = 0U;

    mahcu::EngineConfig ecfg{};
    std::vector<mahcu::u64> h_seeds;
    std::vector<mahcu::i32> h_scores;
    std::vector<mahcu::u8> h_ranks;
    std::unique_ptr<mahcu::CudaBatch> batch;
    int batch_games = 0;
    PinnedEvalCounts pinned_counts;
    EvalGraphCache graph_cache;

    for (int first = 0; first < blocks; first += cohort_blocks) {
        const int cb = std::min(cohort_blocks, blocks - first);
        const int games = cb * 4;
        eb.turn_arch.cap_dec = static_cast<std::uint32_t>(games);
        eb.turn_arch.cap_act = static_cast<std::uint32_t>(games * 24);

        h_seeds.resize(static_cast<std::size_t>(games));
        for (int i = 0; i < cb; ++i) {
            const std::uint64_t wall = derive_seed(
                seed,
                "eval/wall",
                static_cast<std::uint64_t>(first) + static_cast<std::uint64_t>(i)
            );
            for (int r = 0; r < 4; ++r) {
                h_seeds[static_cast<std::size_t>(i) * 4U + static_cast<std::size_t>(r)] = wall;
            }
        }

        if (batch == nullptr || batch_games != games) {
            graph_cache.clear_all();
            batch = std::make_unique<mahcu::CudaBatch>(tables, ecfg, games, 0ULL);
            batch_games = games;
        }
        batch->reset_with_host_seeds(h_seeds.data());
        run_eval_turn_loop(
            *batch,
            candidate,
            reference,
            runner,
            ws_cand,
            ws_ref,
            eb,
            pinned_counts,
            graph_cache,
            games
        );

        h_scores.resize(static_cast<std::size_t>(games) * 4U);
        h_ranks.resize(static_cast<std::size_t>(games) * 4U);
        batch->download_outcomes(h_scores.data(), h_ranks.data());
        accum_eval_batch_outcomes(
            cb,
            h_scores,
            h_ranks,
            seat_totals,
            placements,
            rank_sums,
            block_placements,
            cand_score_sum,
            ref_score_sum,
            cand_busts,
            ref_busts
        );
    }

    const auto t1 = std::chrono::steady_clock::now();
    EvalResult res{};
    res.wall_blocks = blocks;
    res.completed_hanchan = 4 * blocks;
    int total_rank = 0;
    for (int f = 0; f < 4; ++f) {
        total_rank += seat_totals[static_cast<std::size_t>(f)];
        res.rank_by_focal_seat[static_cast<std::size_t>(f)] =
            static_cast<double>(seat_totals[static_cast<std::size_t>(f)]) /
            static_cast<double>(blocks);
    }
    res.candidate_mean_rank =
        static_cast<double>(total_rank) / static_cast<double>(res.completed_hanchan);
    res.placements_first_to_fourth = placements;
    populate_phoenix_metrics(res, block_placements, seed);
    double contrast_sum = 0.0;
    for (const int s : rank_sums) {
        contrast_sum += static_cast<double>(s - 10) / 3.0;
    }
    res.rank_delta = contrast_sum / static_cast<double>(blocks);
    if (blocks >= 2) {
        const auto [lo, hi] = exact_contrast_ci_95(rank_sums);
        res.has_ci = true;
        res.ci_low = lo;
        res.ci_high = hi;
    }
    populate_eval_combat_stats(res, eb, cand_score_sum, ref_score_sum, cand_busts, ref_busts);
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

}  // namespace hydra3
