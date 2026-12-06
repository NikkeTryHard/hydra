#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_swar_48b_common.cuh"
#include "hydra3/kernels/v8_search_mbgfn.cuh"

namespace hydra3::kernels::v8 {

namespace {

constexpr int kSlice4Threads = 128;
constexpr int kResampleSmemCap = 256;

__device__ __forceinline__ float warp_max_f32(float val) noexcept {
    for (int off = 16; off >= 1; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, off));
    }
    return val;
}

__device__ __forceinline__ float warp_sum_f32(float val) noexcept {
    for (int off = 16; off >= 1; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, off);
    }
    return val;
}

__device__ __forceinline__ float block_sum_f32(float val, float* s_warp4) noexcept {
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int wid = static_cast<int>(threadIdx.x >> 5U);
    val = warp_sum_f32(val);
    if (lane == 0) {
        s_warp4[wid] = val;
    }
    __syncthreads();
    float total = (lane < 4) ? s_warp4[lane] : 0.0f;
    __syncthreads();
    total = warp_sum_f32(total);
    return total;
}

__device__ __forceinline__ float block_max_f32(float val, float* s_warp4) noexcept {
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int wid = static_cast<int>(threadIdx.x >> 5U);
    val = warp_max_f32(val);
    if (lane == 0) {
        s_warp4[wid] = val;
    }
    __syncthreads();
    float best = (lane < 4) ? s_warp4[lane] : -1.0e30f;
    __syncthreads();
    best = warp_max_f32(best);
    return best;
}

}  // namespace

// Kernel 1: Quiet-turn RB-LSMC weight update & Kish ESS shock detector.
// 1 warp per table (4 tables per 128-thread CTA) -> EXACT 0 B SMEM, <= 32 regs, STACK: 0!
__global__ __launch_bounds__(kSlice4Threads, 10) void v8_rblsmc_quiet_update_kernel(
    RbLsmcConfig cfg,
    RbLsmcViews views
) {
    detail::pdl_wait_dependents();
    const int wid = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int table = static_cast<int>(blockIdx.x) * 4 + wid;
    if (table >= cfg.num_tables || cfg.num_particles <= 0) {
        return;
    }

    const int n_p = cfg.num_particles;
    const std::size_t base = static_cast<std::size_t>(table) * static_cast<std::size_t>(n_p);

    float local_max = -1.0e30f;
    for (int p = lane; p < n_p; p += 32) {
        const float lw = views.log_weights_in[base + static_cast<std::size_t>(p)] +
            views.obs_log_lik[base + static_cast<std::size_t>(p)];
        local_max = fmaxf(local_max, lw);
    }
    const float max_lw = warp_max_f32(local_max);

    float local_s1 = 0.0f;
    float local_s2 = 0.0f;
    for (int p = lane; p < n_p; p += 32) {
        const float lw = views.log_weights_in[base + static_cast<std::size_t>(p)] +
            views.obs_log_lik[base + static_cast<std::size_t>(p)];
        const float w = expf(lw - max_lw);
        local_s1 += w;
        local_s2 += w * w;
    }
    const float s1 = fmaxf(warp_sum_f32(local_s1), 1.0e-30f);
    const float s2 = fmaxf(warp_sum_f32(local_s2), 1.0e-30f);
    const float log_z = max_lw + logf(s1);
    const float mix_eps = fminf(fmaxf(cfg.defensive_mix, 0.0f), 0.5f);
    const float unif_w = 1.0f / static_cast<float>(n_p);

    for (int p = lane; p < n_p; p += 32) {
        const std::size_t idx = base + static_cast<std::size_t>(p);
        const float lw = views.log_weights_in[idx] + views.obs_log_lik[idx];
        const float w_norm = expf(lw - log_z);
        const float w_def = (1.0f - mix_eps) * w_norm + mix_eps * unif_w;
        views.log_weights_out[idx] = logf(fmaxf(w_def, 1.0e-30f));
    }

    if (lane == 0) {
        const float ess = (s1 * s1) / s2;
        const float ess_ratio = ess / static_cast<float>(n_p);
        if (views.ess_out != nullptr) {
            views.ess_out[table] = ess;
        }
        if (views.shock_flags_out != nullptr) {
            views.shock_flags_out[table] = (ess_ratio < cfg.ess_threshold) ? 1U : 0U;
        }
    }
    detail::pdl_launch_dependents();
}

// Kernel 2: Seat-wise systematic resampling + RSMC binary-search adaptive ESS tempering.
// Supports arbitrary n_p via tiled SMEM CDF streaming and emits exact w^(1-lam) residual weights.
__global__ __launch_bounds__(kSlice4Threads, 8) void v8_smc_seatwise_resample_rsmc_kernel(
    SmcResampleConfig cfg,
    SmcResampleViews views
) {
    __shared__ float s_w[kResampleSmemCap];
    __shared__ float s_cdf[kResampleSmemCap];
    __shared__ float s_warp4[4];
    __shared__ float s_lambda;
    __shared__ float s_cdf_prev;
    __shared__ int s_p_lo;
    __shared__ int s_p_hi;

    detail::pdl_wait_dependents();
    const int table = static_cast<int>(blockIdx.x);
    if (table >= cfg.num_tables || cfg.num_particles <= 0) {
        return;
    }

    const int n_p = cfg.num_particles;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t base = static_cast<std::size_t>(table) * static_cast<std::size_t>(n_p);
    const int n_smem = (n_p <= kResampleSmemCap) ? n_p : kResampleSmemCap;
    const float inv_np = 1.0f / static_cast<float>(n_p);

    float local_max_w = 0.0f;
    for (int p = tid; p < n_p; p += kSlice4Threads) {
        const float w = fmaxf(views.weights_in[base + static_cast<std::size_t>(p)], 0.0f);
        local_max_w = fmaxf(local_max_w, w);
        if (p < kResampleSmemCap) {
            s_w[p] = w;
        }
    }
    const float max_w = fmaxf(block_max_f32(local_max_w, s_warp4), 1.0e-30f);

    // Fast-path check at lam = 1.0 before RSMC bisection (arXiv:2510.11711 Eqs. 14-15).
    float raw_s1 = 0.0f;
    float raw_s2 = 0.0f;
    for (int p = tid; p < n_p; p += kSlice4Threads) {
        const float raw = (p < n_smem)
            ? s_w[p]
            : fmaxf(views.weights_in[base + static_cast<std::size_t>(p)], 0.0f);
        const float wn = raw / max_w;
        raw_s1 += wn;
        raw_s2 += wn * wn;
    }
    const float ts1_raw = block_sum_f32(raw_s1, s_warp4);
    const float ts2_raw = fmaxf(block_sum_f32(raw_s2, s_warp4), 1.0e-30f);
    const float raw_ess_ratio = ((ts1_raw * ts1_raw) / ts2_raw) * inv_np;

    if (raw_ess_ratio >= 0.5f || ts1_raw <= 1.0e-29f) {
        if (tid == 0) {
            s_lambda = 1.0f;
        }
    } else {
        float lo = 0.0f;
        float hi = 1.0f;
        for (int it = 0; it < 8; ++it) {
            const float mid = 0.5f * (lo + hi);
            float ls1 = 0.0f;
            float ls2 = 0.0f;
            for (int p = tid; p < n_p; p += kSlice4Threads) {
                const float raw = (p < n_smem)
                    ? s_w[p]
                    : fmaxf(views.weights_in[base + static_cast<std::size_t>(p)], 0.0f);
                const float wt = (raw > 0.0f) ? powf(raw / max_w, mid) : 0.0f;
                ls1 += wt;
                ls2 += wt * wt;
            }
            const float ts1 = fmaxf(block_sum_f32(ls1, s_warp4), 1.0e-30f);
            const float ts2 = fmaxf(block_sum_f32(ls2, s_warp4), 1.0e-30f);
            const float ess_ratio = ((ts1 * ts1) / ts2) * inv_np;
            if (ess_ratio >= 0.5f) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if (tid == 0) {
            s_lambda = lo;
        }
    }
    __syncthreads();
    const float lam = s_lambda;
    const bool full_lam = (lam >= 1.0f - 1.0e-6f);

    float tot_w = ts1_raw;
    if (!full_lam) {
        float ls1 = 0.0f;
        for (int p = tid; p < n_p; p += kSlice4Threads) {
            const float raw = (p < n_smem)
                ? s_w[p]
                : fmaxf(views.weights_in[base + static_cast<std::size_t>(p)], 0.0f);
            ls1 += (raw > 0.0f) ? powf(raw / max_w, lam) : 0.0f;
        }
        tot_w = block_sum_f32(ls1, s_warp4);
    }
    const bool degen_w = (tot_w <= 1.0e-29f);
    const float inv_tot_w = degen_w ? inv_np : (1.0f / tot_w);

    std::uint64_t rng = cfg.rng_seed ^ (static_cast<std::uint64_t>(table) * 0xD6E8FEB86659FD93ULL);
    const float u0 = detail::uniform_open01(rng);
    const float def_prob = (views.defensive_particles_opt != nullptr)
        ? fminf(fmaxf(cfg.defensive_weight, 0.0f), 0.5f)
        : 0.0f;

    if (tid == 0) {
        s_cdf_prev = 0.0f;
        s_p_hi = 0;
    }
    __syncthreads();

    // Tiled systematic resampling over ALL n_p particles (zero silent drop when n_p > 256).
    float local_res_sum = 0.0f;
    float local_nondef_cnt = 0.0f;
    for (int src_tile = 0; src_tile < n_p; src_tile += kResampleSmemCap) {
        const int tile_len =
            (src_tile + kResampleSmemCap <= n_p) ? kResampleSmemCap : (n_p - src_tile);
        for (int i = tid; i < tile_len; i += kSlice4Threads) {
            if (degen_w) {
                s_w[i] = inv_np;
            } else {
                const float raw =
                    fmaxf(views.weights_in[base + static_cast<std::size_t>(src_tile + i)], 0.0f);
                const float wt =
                    (raw > 0.0f) ? (full_lam ? (raw / max_w) : powf(raw / max_w, lam)) : 0.0f;
                s_w[i] = wt * inv_tot_w;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float acc = s_cdf_prev;
            for (int i = 0; i < tile_len; ++i) {
                acc += s_w[i];
                s_cdf[i] = acc;
            }
            const bool last_tile = (src_tile + tile_len >= n_p);
            if (last_tile) {
                s_cdf[tile_len - 1] = 1.0f;
                acc = 1.0f;
            }
            s_cdf_prev = acc;
            const int lo = s_p_hi;
            int hi = lo;
            if (last_tile) {
                hi = n_p;
            } else {
                const int est = static_cast<int>(floorf(acc * static_cast<float>(n_p) - u0));
                if (est > hi) {
                    hi = (est < n_p) ? est : n_p;
                }
                while (hi > lo && (u0 + static_cast<float>(hi - 1)) * inv_np >= acc) {
                    --hi;
                }
                while (hi < n_p && (u0 + static_cast<float>(hi)) * inv_np < acc) {
                    ++hi;
                }
            }
            s_p_lo = lo;
            s_p_hi = hi;
        }
        __syncthreads();

        const int p_lo = s_p_lo;
        const int p_hi = s_p_hi;
        for (int p = p_lo + tid; p < p_hi; p += kSlice4Threads) {
            const std::size_t dst = base + static_cast<std::size_t>(p);
            std::uint64_t trng = rng ^ (static_cast<std::uint64_t>(p + 1) * 0x9E3779B97F4A7C15ULL);
            const bool use_def = (def_prob > 0.0f) && (detail::uniform_open01(trng) < def_prob);
            int anc = -1;
            if (!use_def) {
                const float u_sys = (u0 + static_cast<float>(p)) * inv_np;
                int l = 0;
                int r = tile_len - 1;
                while (l < r) {
                    const int m = (l + r) >> 1;
                    if (s_cdf[m] < u_sys) {
                        l = m + 1;
                    } else {
                        r = m;
                    }
                }
                anc = src_tile + l;
                views.particles_out[dst] = views.particles_in[base + static_cast<std::size_t>(anc)];
            } else {
                views.particles_out[dst] = views.defensive_particles_opt[dst];
            }
            if (views.weights_out != nullptr) {
                if (full_lam || degen_w) {
                    views.weights_out[dst] = inv_np;
                } else if (use_def) {
                    views.weights_out[dst] = -1.0f;
                } else {
                    const float raw_a =
                        fmaxf(views.weights_in[base + static_cast<std::size_t>(anc)], 0.0f);
                    const float wr = (raw_a > 0.0f) ? powf(raw_a / max_w, 1.0f - lam) : 0.0f;
                    views.weights_out[dst] = wr;
                    local_res_sum += wr;
                    local_nondef_cnt += 1.0f;
                }
            }
            if (views.ancestor_idx_out != nullptr) {
                views.ancestor_idx_out[dst] = static_cast<std::int32_t>(anc);
            }
        }
        __syncthreads();
    }

    // Normalize w^(1 - lam) residual importance weights when RSMC tempered lam < 1.0.
    if (views.weights_out != nullptr && !full_lam && !degen_w) {
        const float res_sum = block_sum_f32(local_res_sum, s_warp4);
        const float nondef_cnt = block_sum_f32(local_nondef_cnt, s_warp4);
        const float def_cnt = static_cast<float>(n_p) - nondef_cnt;
        const bool has_res = (nondef_cnt > 0.5f) && (res_sum > 1.0e-30f);
        const float mean_res = has_res ? (res_sum / nondef_cnt) : 1.0f;
        const float inv_total = 1.0f /
            fmaxf(has_res ? (res_sum + def_cnt * mean_res) : static_cast<float>(n_p), 1.0e-30f);
        for (int p = tid; p < n_p; p += kSlice4Threads) {
            const std::size_t dst = base + static_cast<std::size_t>(p);
            const float wr = views.weights_out[dst];
            const float val = (wr < 0.0f) ? mean_res : (has_res ? wr : 1.0f);
            views.weights_out[dst] = val * inv_total;
        }
    }
    detail::pdl_launch_dependents();
}

// Kernel 3: 5-Macro-Step Easy-First Interleaved 161-bit / 199-vocab MB-GFN sampler.
// 1 CTA (128 threads) per (table, particle_tile), 2,400 B SMEM (<= 6,144 B), <= 48 regs, STACK: 0!
__global__ __launch_bounds__(kSlice4Threads, 8) void v8_mbgfn_easy_first_step_kernel(
    MbGfnStepConfig cfg,
    MbGfnStepViews views
) {
    __shared__ float s_logits[3 * kMbgfnVocabSize];
    __shared__ int s_ord[3];
    __shared__ int s_riichi[3];
    __shared__ int s_need[3];

    detail::pdl_wait_dependents();
    const int table = static_cast<int>(blockIdx.x);
    const int p_tile = static_cast<int>(blockIdx.y) * kSlice4Threads;
    const int tid = static_cast<int>(threadIdx.x);
    if (table >= cfg.num_tables) {
        return;
    }

    // Load 3 x 199 logits into SMEM coalesced across 128 threads (2,388 B).
    const std::size_t logit_base =
        static_cast<std::size_t>(table) * static_cast<std::size_t>(3 * kMbgfnVocabSize);
    for (int i = tid; i < 3 * kMbgfnVocabSize; i += kSlice4Threads) {
        s_logits[i] = views.logits_199[logit_base + static_cast<std::size_t>(i)];
    }
    if (tid == 0) {
        const std::size_t sbase = static_cast<std::size_t>(table) * 3U;
        for (int s = 0; s < 3; ++s) {
            s_riichi[s] = (views.seat_riichi_mask != nullptr)
                ? static_cast<int>(views.seat_riichi_mask[sbase + static_cast<std::size_t>(s)])
                : 0;
            s_need[s] = (views.seat_need_tiles != nullptr)
                ? static_cast<int>(views.seat_need_tiles[sbase + static_cast<std::size_t>(s)])
                : 13;
            s_ord[s] = s;
        }
        // Easy-First deterministic public-constraint order: Riichi first, then smallest need_tiles.
        for (int a = 0; a < 2; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                const int sa = s_ord[a];
                const int sb = s_ord[b];
                const int pa = (s_riichi[sa] != 0) ? 0 : 1;
                const int pb = (s_riichi[sb] != 0) ? 0 : 1;
                if (pb < pa || (pb == pa && s_need[sb] < s_need[sa])) {
                    s_ord[a] = sb;
                    s_ord[b] = sa;
                }
            }
        }
    }
    __syncthreads();

    const int p = p_tile + tid;
    if (p >= cfg.num_particles) {
        return;
    }

    const std::size_t gidx =
        static_cast<std::size_t>(table) * static_cast<std::size_t>(cfg.num_particles) +
        static_cast<std::size_t>(p);
    Particle48B part = views.particles_io[gidx];
    SwarPool16B u_rem = views.u_rem_in[gidx];
    const float inv_temp = 1.0f / fmaxf(cfg.temperature, 0.05f);
    std::uint64_t rng = cfg.rng_seed ^
        (static_cast<std::uint64_t>(gidx + 1U) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<std::uint64_t>(cfg.macro_step + 1) * 0xBF58476D1CE4E5B9ULL);

    float log_pf_pb_delta = 0.0f;
    StructMask161 last_mask{};

    for (int oi = 0; oi < 3; ++oi) {
        const int seat = s_ord[oi];
        SwarPool16B hand = detail::particle_get_opp(part, seat);
        const int cur_tiles = detail::swar_total_tiles(hand);
        const int rem_tiles = s_need[seat] - cur_tiles;
        const bool is_riichi = (s_riichi[seat] != 0) && cfg.riichi_factorized_pb;

        int chosen = 0;
        float log_pf = 0.0f;
        float log_pb = 0.0f;

        if (rem_tiles > 0) {
            const float* seat_logits = s_logits + seat * kMbgfnVocabSize;
            int min_s = 1;
            int max_s = kMbgfnStructBlocks;
            bool allow_sing = (cfg.macro_step >= kMbgfnMacroSteps - 1) || (rem_tiles == 1);
            if (is_riichi && cfg.macro_step == 0) {
                // Factorized Riichi step-0 wait lock (pairs/taatsu/singletons separated from melds).
                min_s = detail::kKoutsuEnd + 1;
                max_s = detail::kTaatsuEnd;
                allow_sing = true;
            } else if (is_riichi && cfg.macro_step > 0) {
                // Canonical sorted complete melds/pairs (1..104) on steps 1..4.
                min_s = 1;
                max_s = detail::kPairEnd;
            }
            // Enforce canonical descending block order when chosen_block_out carries prev_id.
            if (views.chosen_block_out != nullptr &&
                (cfg.macro_step > 1 || (cfg.macro_step == 1 && !is_riichi))) {
                const int prev_id = static_cast<int>(
                    views.chosen_block_out[gidx * 3U + static_cast<std::size_t>(seat)]
                );
                if (prev_id >= 1 && prev_id <= max_s) {
                    max_s = prev_id;
                }
            }
            if (rem_tiles == 1) {
                // No structured block fits in 1 tile: strictly {EMPTY} U singletons.
                min_s = kMbgfnStructBlocks + 1;
                max_s = 0;
                allow_sing = true;
            } else if (rem_tiles == 2 && min_s < detail::kKoutsuEnd + 1) {
                // Only 2-tile pairs/taatsu (68..161) fit in 2 tiles.
                min_s = detail::kKoutsuEnd + 1;
            }

            detail::sample_masked_199_gumbel(
                seat_logits,
                u_rem,
                max_s,
                min_s,
                allow_sing,
                inv_temp,
                rng,
                chosen,
                log_pf
            );

            if (chosen != 0) {
                detail::mbgfn_apply_block(hand, chosen, +1);
                detail::mbgfn_apply_block(u_rem, chosen, -1);
            }

            // Exact step-matched normalized backward kernel P_B: unique EMPTY root at step 0,
            // otherwise exact predecessor count over {EMPTY} U [min_s, max_s] U active singletons.
            const int pred_cnt = (cfg.macro_step == 0 && cur_tiles == 0)
                ? 1
                : detail::mbgfn_step_pred_count(hand, min_s, max_s, allow_sing);
            log_pb = -logf(static_cast<float>(pred_cnt));
            log_pf_pb_delta += (log_pf - log_pb);
        }

        detail::particle_set_opp(part, seat, hand);
        if (views.chosen_block_out != nullptr) {
            views.chosen_block_out[gidx * 3U + static_cast<std::size_t>(seat)] =
                static_cast<std::uint8_t>(chosen);
        }
        if (oi == 2) {
            last_mask = detail::mbgfn_compute_fit_mask161(u_rem);
        }
    }

    views.particles_io[gidx] = part;
    if (views.u_rem_out != nullptr) {
        views.u_rem_out[gidx] = u_rem;
    }
    if (views.active_mask_out != nullptr) {
        views.active_mask_out[gidx] = last_mask;
    }
    if (views.log_pf_pb_out != nullptr) {
        views.log_pf_pb_out[gidx] += log_pf_pb_delta;
    }
    detail::pdl_launch_dependents();
}

// Kernel 4: Canonicalized ReMDM (75% Joint 2-Seat) + Cross-Seat 2-Tile Exchange MH (25%).
// Exact detailed balance: log_acc = log_mult + (log_z2_new - log_z2_old) (energy cancels).
__global__ __launch_bounds__(kSlice4Threads, 8) void v8_mbgfn_remdm_cross_seat_mh_kernel(
    ReMdmMhConfig cfg,
    ReMdmMhViews views
) {
    __shared__ float s_logits[3 * kMbgfnVocabSize];
    __shared__ SwarPool16B s_wall_cur[kSlice4Threads];
    __shared__ std::uint32_t s_acc_warp[4];

    detail::pdl_wait_dependents();
    const int table = static_cast<int>(blockIdx.x);
    const int p_tile = static_cast<int>(blockIdx.y) * kSlice4Threads;
    const int tid = static_cast<int>(threadIdx.x);
    if (table >= cfg.num_tables) {
        return;
    }

    const std::size_t logit_base =
        static_cast<std::size_t>(table) * static_cast<std::size_t>(3 * kMbgfnVocabSize);
    for (int i = tid; i < 3 * kMbgfnVocabSize; i += kSlice4Threads) {
        s_logits[i] = views.logits_199[logit_base + static_cast<std::size_t>(i)];
    }
    __syncthreads();

    const int p = p_tile + tid;
    std::uint32_t accepted = 0U;

    if (p < cfg.num_particles) {
        const std::size_t gidx =
            static_cast<std::size_t>(table) * static_cast<std::size_t>(cfg.num_particles) +
            static_cast<std::size_t>(p);
        const bool has_wall = (views.wall_pool_in != nullptr) || (views.wall_pool_io != nullptr);
        if (views.wall_pool_in != nullptr) {
            s_wall_cur[tid] = views.wall_pool_in[gidx];
        } else if (views.wall_pool_io != nullptr) {
            s_wall_cur[tid] = views.wall_pool_io[gidx];
        }
        std::uint64_t rng =
            cfg.rng_seed ^ (static_cast<std::uint64_t>(gidx + 1U) * 0x94D049BB133111EBULL);

        for (int sw = 0; sw < cfg.num_sweeps; ++sw) {
            const int s1 = static_cast<int>(detail::splitmix64_next(rng) % 3ULL);
            const int s2 = (s1 + 1 + static_cast<int>(detail::splitmix64_next(rng) & 1ULL)) % 3;
            std::uint32_t* pwords = views.particles_io[gidx].opp_swar;
            const bool r1 = (views.seat_riichi_mask != nullptr) &&
                (views.seat_riichi_mask
                     [static_cast<std::size_t>(table) * 3U + static_cast<std::size_t>(s1)] != 0U);
            const bool r2 = (views.seat_riichi_mask != nullptr) &&
                (views.seat_riichi_mask
                     [static_cast<std::size_t>(table) * 3U + static_cast<std::size_t>(s2)] != 0U);

            const bool do_remdm =
                has_wall && (r1 || r2 || detail::uniform_open01(rng) < cfg.remdm_prob);

            if (do_remdm) {
                // 75% (or 100% if either seat is Riichi-locked): size-matched Joint 2-Seat ReMDM.
                const int cap1 = r1 ? detail::kPairEnd : kMbgfnStructBlocks;
                const int cap2 = r2 ? detail::kPairEnd : kMbgfnStructBlocks;
                SwarPool16B tmp{};
                tmp.words[0] = pwords[s1 * 4 + 0];
                tmp.words[1] = pwords[s1 * 4 + 1];
                tmp.words[2] = pwords[s1 * 4 + 2];
                tmp.words[3] = pwords[s1 * 4 + 3];
                int c1_old = 0;
                const int b1_old = detail::pick_random_fitting_struct(tmp, cap1, rng, c1_old);

                tmp.words[0] = pwords[s2 * 4 + 0];
                tmp.words[1] = pwords[s2 * 4 + 1];
                tmp.words[2] = pwords[s2 * 4 + 2];
                tmp.words[3] = pwords[s2 * 4 + 3];
                int c2_old = 0;
                const int b2_old = detail::pick_random_fitting_struct(tmp, cap2, rng, c2_old);

                if (b1_old != 0 && b2_old != 0) {
                    int lo1 = 0;
                    int hi1 = 0;
                    int lo2 = 0;
                    int hi2 = 0;
                    detail::mbgfn_size_matched_bounds(
                        cap1,
                        detail::mbgfn_decode_block(b1_old).n,
                        lo1,
                        hi1
                    );
                    detail::mbgfn_size_matched_bounds(
                        cap2,
                        detail::mbgfn_decode_block(b2_old).n,
                        lo2,
                        hi2
                    );

                    SwarPool16B pool = s_wall_cur[tid];
                    detail::mbgfn_apply_block(pool, b2_old, +1);
                    const float log_z2_old = detail::compute_struct_range_logz(
                        s_logits + s2 * kMbgfnVocabSize,
                        pool,
                        lo2,
                        hi2
                    );

                    detail::mbgfn_apply_block(pool, b1_old, +1);
                    const int b1_new = detail::sample_struct_range_gumbel_only(
                        s_logits + s1 * kMbgfnVocabSize,
                        pool,
                        lo1,
                        hi1,
                        rng
                    );
                    if (b1_new != 0) {
                        detail::mbgfn_apply_block(pool, b1_new, -1);
                        int b2_new = 0;
                        float log_z2_new = 0.0f;
                        detail::sample_struct_range_gumbel_and_logz(
                            s_logits + s2 * kMbgfnVocabSize,
                            pool,
                            lo2,
                            hi2,
                            rng,
                            b2_new,
                            log_z2_new
                        );
                        if (b2_new != 0) {
                            detail::mbgfn_apply_block(pool, b2_new, -1);

                            tmp.words[0] = pwords[s1 * 4 + 0];
                            tmp.words[1] = pwords[s1 * 4 + 1];
                            tmp.words[2] = pwords[s1 * 4 + 2];
                            tmp.words[3] = pwords[s1 * 4 + 3];
                            detail::mbgfn_apply_block(tmp, b1_old, -1);
                            detail::mbgfn_apply_block(tmp, b1_new, +1);
                            const int c1_new = detail::mbgfn_canonical_pred_count(tmp, cap1) - 1;

                            SwarPool16B h2{};
                            h2.words[0] = pwords[s2 * 4 + 0];
                            h2.words[1] = pwords[s2 * 4 + 1];
                            h2.words[2] = pwords[s2 * 4 + 2];
                            h2.words[3] = pwords[s2 * 4 + 3];
                            detail::mbgfn_apply_block(h2, b2_old, -1);
                            detail::mbgfn_apply_block(h2, b2_new, +1);
                            const int c2_new = detail::mbgfn_canonical_pred_count(h2, cap2) - 1;

                            const float log_mult = logf(
                                                       static_cast<float>(c1_old > 0 ? c1_old : 1) /
                                                       static_cast<float>(c1_new > 0 ? c1_new : 1)
                                                   ) +
                                logf(static_cast<float>(c2_old > 0 ? c2_old : 1) /
                                     static_cast<float>(c2_new > 0 ? c2_new : 1));
                            const float log_acc = log_mult + (log_z2_new - log_z2_old);
                            if (log_acc >= 0.0f || logf(detail::uniform_open01(rng)) < log_acc) {
                                pwords[s1 * 4 + 0] = tmp.words[0];
                                pwords[s1 * 4 + 1] = tmp.words[1];
                                pwords[s1 * 4 + 2] = tmp.words[2];
                                pwords[s1 * 4 + 3] = tmp.words[3];
                                pwords[s2 * 4 + 0] = h2.words[0];
                                pwords[s2 * 4 + 1] = h2.words[1];
                                pwords[s2 * 4 + 2] = h2.words[2];
                                pwords[s2 * 4 + 3] = h2.words[3];
                                s_wall_cur[tid] = pool;
                                ++accepted;
                            }
                        }
                    }
                }
            } else if (!r1 && !r2) {
                // 25%: Reversible cross-seat 2-tile exchange MH (non-Riichi seats only; Haitei).
                SwarPool16B h1{};
                h1.words[0] = pwords[s1 * 4 + 0];
                h1.words[1] = pwords[s1 * 4 + 1];
                h1.words[2] = pwords[s1 * 4 + 2];
                h1.words[3] = pwords[s1 * 4 + 3];
                const int t1 = detail::pick_random_tile_id37(h1, rng);
                SwarPool16B h2{};
                h2.words[0] = pwords[s2 * 4 + 0];
                h2.words[1] = pwords[s2 * 4 + 1];
                h2.words[2] = pwords[s2 * 4 + 2];
                h2.words[3] = pwords[s2 * 4 + 3];
                const int t2 = detail::pick_random_tile_id37(h2, rng);
                if (t1 >= 0 && t2 >= 0 && t1 != t2) {
                    const int c1_t1 = detail::swar_get_id37(h1, t1);
                    const int c1_t2 = detail::swar_get_id37(h1, t2);
                    const int c2_t2 = detail::swar_get_id37(h2, t2);
                    const int c2_t1 = detail::swar_get_id37(h2, t1);
                    const float d_log_e =
                        (s_logits[s1 * kMbgfnVocabSize + detail::kSingletonStart + t2] -
                         s_logits[s1 * kMbgfnVocabSize + detail::kSingletonStart + t1]) +
                        (s_logits[s2 * kMbgfnVocabSize + detail::kSingletonStart + t1] -
                         s_logits[s2 * kMbgfnVocabSize + detail::kSingletonStart + t2]);
                    const float log_mult_t = logf(
                        static_cast<float>((c1_t2 + 1) * (c2_t1 + 1)) /
                        static_cast<float>((c1_t1 > 0 ? c1_t1 : 1) * (c2_t2 > 0 ? c2_t2 : 1))
                    );
                    const float log_acc = d_log_e + log_mult_t;
                    if (log_acc >= 0.0f || logf(detail::uniform_open01(rng)) < log_acc) {
                        detail::swar_add_id37(h1, t1, -1);
                        detail::swar_add_id37(h1, t2, +1);
                        detail::swar_add_id37(h2, t2, -1);
                        detail::swar_add_id37(h2, t1, +1);
                        pwords[s1 * 4 + 0] = h1.words[0];
                        pwords[s1 * 4 + 1] = h1.words[1];
                        pwords[s1 * 4 + 2] = h1.words[2];
                        pwords[s1 * 4 + 3] = h1.words[3];
                        pwords[s2 * 4 + 0] = h2.words[0];
                        pwords[s2 * 4 + 1] = h2.words[1];
                        pwords[s2 * 4 + 2] = h2.words[2];
                        pwords[s2 * 4 + 3] = h2.words[3];
                        ++accepted;
                    }
                }
            }
        }
        if (has_wall && views.wall_pool_io != nullptr) {
            views.wall_pool_io[gidx] = s_wall_cur[tid];
        }
    }

    if (views.accept_count_out != nullptr) {
        const int lane = static_cast<int>(threadIdx.x & 31U);
        const int wid = static_cast<int>(threadIdx.x >> 5U);
        for (int off = 16; off >= 1; off >>= 1) {
            accepted += __shfl_xor_sync(0xFFFFFFFFU, accepted, off);
        }
        if (lane == 0) {
            s_acc_warp[wid] = accepted;
        }
        __syncthreads();
        if (tid == 0) {
            const std::uint32_t total =
                s_acc_warp[0] + s_acc_warp[1] + s_acc_warp[2] + s_acc_warp[3];
            atomicAdd(views.accept_count_out + table, total);
        }
    }
    detail::pdl_launch_dependents();
}

void launch_v8_rblsmc_quiet_update(const RbLsmcConfig& c, const RbLsmcViews& v, cudaStream_t s) {
    if (c.num_tables <= 0 || c.num_particles <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((c.num_tables + 3) / 4);
    v8_rblsmc_quiet_update_kernel<<<blocks, kSlice4Threads, 0, s>>>(c, v);
}

void launch_v8_smc_seatwise_resample_rsmc(
    const SmcResampleConfig& cfg,
    const SmcResampleViews& v,
    cudaStream_t stream
) {
    if (cfg.num_tables <= 0 || cfg.num_particles <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.num_tables);
    v8_smc_seatwise_resample_rsmc_kernel<<<blocks, kSlice4Threads, 0, stream>>>(cfg, v);
}

void launch_v8_mbgfn_easy_first_step(
    const MbGfnStepConfig& c,
    const MbGfnStepViews& v,
    cudaStream_t s
) {
    if (c.num_tables <= 0 || c.num_particles <= 0) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>(c.num_tables),
        static_cast<unsigned int>((c.num_particles + kSlice4Threads - 1) / kSlice4Threads)
    );
    v8_mbgfn_easy_first_step_kernel<<<grid, kSlice4Threads, 0, s>>>(c, v);
}

void launch_v8_mbgfn_remdm_cross_seat_mh(
    const ReMdmMhConfig& cfg,
    const ReMdmMhViews& v,
    cudaStream_t stream
) {
    if (cfg.num_tables <= 0 || cfg.num_particles <= 0 || cfg.num_sweeps <= 0) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>(cfg.num_tables),
        static_cast<unsigned int>((cfg.num_particles + kSlice4Threads - 1) / kSlice4Threads)
    );
    v8_mbgfn_remdm_cross_seat_mh_kernel<<<grid, kSlice4Threads, 0, stream>>>(cfg, v);
}

}  // namespace hydra3::kernels::v8
