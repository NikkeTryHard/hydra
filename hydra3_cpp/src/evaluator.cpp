#include "hydra3/evaluator.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/seed.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/state.hpp"

namespace hydra3 {

namespace {

int next_pow2_clamped(int v, int lo, int hi) {
    int p = lo;
    while (p < v && p < hi) {
        p <<= 1;
    }
    return std::min(p, hi);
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
    const auto t0 = std::chrono::steady_clock::now();

    const int max_cb = std::min(blocks, cohort_blocks);
    const int max_games = max_cb * 4;
    const int max_turn_acts = max_games * 24;
    const int ws_games = std::max(max_games, 16);
    const int ws_acts = std::max(max_turn_acts, 128);
    const std::size_t tok_elems =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);

    // Allocate one reusable eval staging arena across all cohorts.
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

    // Partitioned subset buffers (candidate + reference)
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

    GpuArena arena(pl.total_bytes(256U));
    arena.zero_async(nullptr);

    mahcu::CompactArchiveViews turn_arch{};
    turn_arch.tokens = arena.at<std::uint16_t>(o_tok);
    turn_arch.desc_i8 = arena.at<std::int8_t>(o_desc);
    turn_arch.offsets = arena.at<std::uint32_t>(o_off);
    turn_arch.legal_count = arena.at<std::uint8_t>(o_lc);
    turn_arch.slot = arena.at<std::uint16_t>(o_slot);
    turn_arch.seat = arena.at<std::uint8_t>(o_seat);
    turn_arch.turn_dec_map = arena.at<std::int32_t>(o_map);
    auto* cur = arena.at<std::uint32_t>(o_cur);
    turn_arch.d_dec_cursor = cur + 0;
    turn_arch.d_act_cursor = cur + 1;
    turn_arch.d_turn_active = cur + 2;
    std::uint32_t* d_cand_counts = cur + 4;  // [2]
    std::uint32_t* d_ref_counts = cur + 6;  // [2]

    auto* cand_ids = arena.at<std::int32_t>(o_c_ids);
    auto* cand_off = arena.at<std::uint32_t>(o_c_off);
    auto* cand_lc = arena.at<std::uint8_t>(o_c_lc);
    auto* ref_ids = arena.at<std::int32_t>(o_r_ids);
    auto* ref_off = arena.at<std::uint32_t>(o_r_off);
    auto* ref_lc = arena.at<std::uint8_t>(o_r_lc);
    auto* sub_tok = arena.at<std::uint16_t>(o_sub_tok);
    auto* sub_desc = arena.at<std::int8_t>(o_sub_desc);
    auto* sub_log = arena.at<float>(o_sub_log);

    PolicyForwardWorkspace ws_cand(candidate.config(), ws_games, ws_acts, false);
    PolicyForwardWorkspace ws_ref(reference.config(), ws_games, ws_acts, false);

    std::vector<int> rank_sums;
    rank_sums.reserve(static_cast<std::size_t>(blocks));
    std::array<int, 4> seat_totals{0, 0, 0, 0};
    std::array<int, 4> placements{0, 0, 0, 0};

    mahcu::EngineConfig ecfg{};
    std::vector<mahcu::u64> h_seeds;
    std::vector<mahcu::i32> h_scores;
    std::vector<mahcu::u8> h_ranks;

    for (int first = 0; first < blocks; first += cohort_blocks) {
        const int cb = std::min(cohort_blocks, blocks - first);
        const int games = cb * 4;
        const int cap_acts = games * 24;
        turn_arch.cap_dec = static_cast<std::uint32_t>(games);
        turn_arch.cap_act = static_cast<std::uint32_t>(cap_acts);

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

        mahcu::CudaBatch batch(tables, ecfg, games, 0ULL);
        batch.reset_with_host_seeds(h_seeds.data());
        mahcu::DeviceViews views = batch.device_views();
        auto* stream = static_cast<cudaStream_t>(views.stream);
        cuda_check(
            cudaMemsetAsync(
                views.ext_actions,
                0,
                static_cast<std::size_t>(games) * sizeof(mahcu::i32),
                stream
            ),
            "eval zero ext_actions"
        );

        for (int turn = 0; turn < 4096; ++turn) {
            kernels::launch_reset_turn_stage(
                turn_arch.d_dec_cursor,
                turn_arch.d_act_cursor,
                turn_arch.d_turn_active,
                turn_arch.legal_count,
                games,
                stream
            );
            batch.encode_packet_compact_async(turn_arch, stream);
            kernels::launch_eval_partition_turn(
                turn_arch.slot,
                turn_arch.seat,
                turn_arch.legal_count,
                turn_arch.d_dec_cursor,
                cand_ids,
                cand_off,
                cand_lc,
                d_cand_counts,
                ref_ids,
                ref_off,
                ref_lc,
                d_ref_counts,
                games,
                stream
            );

            std::uint32_t counts[4]{0U, 0U, 0U, 0U};
            cuda_check(
                cudaMemcpyAsync(
                    counts,
                    d_cand_counts,
                    sizeof(counts),
                    cudaMemcpyDeviceToHost,
                    stream
                ),
                "eval read counts"
            );
            cuda_check(cudaStreamSynchronize(stream), "eval sync counts");

            const int n_cand = static_cast<int>(counts[0]);
            const int a_cand = static_cast<int>(counts[1]);
            const int n_ref = static_cast<int>(counts[2]);
            const int a_ref = static_cast<int>(counts[3]);
            if (n_cand == 0 && n_ref == 0) {
                break;
            }

            // Use the same padded bucket dimensions for the candidate and the
            // reference, so cuBLASLt picks identical GEMM algorithms and split-K trees
            // on both sides. When the two policies are equal, the logits are then
            // bit-identical and the delta is exactly zero.
            const int b_buck = next_pow2_clamped(std::max(n_cand, n_ref), 16, ws_games);
            const int a_buck = next_pow2_clamped(std::max(a_cand, a_ref), 128, ws_acts);

            auto run_side = [&](const PolicyParams& pol,
                                PolicyForwardWorkspace& ws,
                                const std::int32_t* ids,
                                const std::uint32_t* offs,
                                std::uint8_t* lcs,
                                int n_sub) {
                if (n_sub <= 0) {
                    return;
                }
                if (b_buck > n_sub) {
                    cuda_check(
                        cudaMemsetAsync(
                            lcs + n_sub,
                            0,
                            static_cast<std::size_t>(b_buck - n_sub),
                            stream
                        ),
                        "eval zero tail lc"
                    );
                }
                kernels::launch_eval_gather_subset(
                    turn_arch.tokens,
                    turn_arch.desc_i8,
                    turn_arch.offsets,
                    ids,
                    offs,
                    lcs,
                    sub_tok,
                    sub_desc,
                    n_sub,
                    stream
                );
                runner.forward_ragged_bf16(
                    pol,
                    ws,
                    reinterpret_cast<const __nv_bfloat16*>(sub_tok),
                    sub_desc,
                    offs,
                    lcs,
                    b_buck,
                    a_buck,
                    sub_log,
                    nullptr,
                    stream
                );
                kernels::launch_eval_argmax_scatter(
                    sub_log,
                    sub_desc,
                    ids,
                    offs,
                    lcs,
                    turn_arch.slot,
                    views.ext_actions,
                    n_sub,
                    stream
                );
            };

            run_side(candidate, ws_cand, cand_ids, cand_off, cand_lc, n_cand);
            run_side(reference, ws_ref, ref_ids, ref_off, ref_lc, n_ref);
            batch.step_cohort_async(views.ext_actions, stream);
        }

        h_scores.resize(static_cast<std::size_t>(games) * 4U);
        h_ranks.resize(static_cast<std::size_t>(games) * 4U);
        batch.download_outcomes(h_scores.data(), h_ranks.data());

        for (int i = 0; i < cb; ++i) {
            int rsum = 0;
            for (int focal = 0; focal < 4; ++focal) {
                const int lane = i * 4 + focal;
                const int rank = static_cast<int>(
                    h_ranks[static_cast<std::size_t>(lane) * 4U + static_cast<std::size_t>(focal)]
                );
                rsum += rank;
                seat_totals[static_cast<std::size_t>(focal)] += rank;
                if (rank >= 1 && rank <= 4) {
                    placements[static_cast<std::size_t>(rank - 1)] += 1;
                }
            }
            rank_sums.push_back(rsum);
        }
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
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

}  // namespace hydra3
