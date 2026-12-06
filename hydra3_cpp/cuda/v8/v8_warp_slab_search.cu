#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_swar_48b_common.cuh"
#include "hydra3/kernels/v8_search_mbgfn.cuh"

namespace hydra3::kernels::v8 {

namespace {

constexpr int kWarpSlabThreads = 128;

__device__ __forceinline__ float ws_warp_sum_f32(float val) noexcept {
    for (int off = 16; off >= 1; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, off);
    }
    return val;
}

__device__ __forceinline__ float ws_block_sum_f32(float val, float* s_warp4) noexcept {
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int wid = static_cast<int>(threadIdx.x >> 5U);
    val = ws_warp_sum_f32(val);
    if (lane == 0) {
        s_warp4[wid] = val;
    }
    __syncthreads();
    float tot = (lane < 4) ? s_warp4[lane] : 0.0f;
    __syncthreads();
    tot = ws_warp_sum_f32(tot);
    return tot;
}

// Fast register-only SWAR hand completion / red-5 value proxy (zero arrays -> STACK: 0).
__device__ __forceinline__ float swar_hand_threat_score(const SwarPool16B& h) noexcept {
    const int red_cnt =
        detail::swar_has_red5(h, 0) + detail::swar_has_red5(h, 1) + detail::swar_has_red5(h, 2);
    const int meld_cnt = static_cast<int>((h.words[3] >> 24U) & 7U);
    const int kan_cnt = static_cast<int>((h.words[3] >> 27U) & 7U);
    int pairs_or_triples = 0;
    for (int s = 0; s < 3; ++s) {
        const std::uint32_t w = detail::swar_word(h, s);
        for (int r = 0; r < 9; ++r) {
            const std::uint32_t c = (w >> static_cast<std::uint32_t>(r * 3)) & 7U;
            if (c >= 2U) {
                ++pairs_or_triples;
            }
        }
    }
    for (int z = 0; z < 7; ++z) {
        const std::uint32_t c = (h.words[3] >> static_cast<std::uint32_t>(z * 3)) & 7U;
        if (c >= 2U) {
            ++pairs_or_triples;
        }
    }
    return 0.08f * static_cast<float>(red_cnt) + 0.12f * static_cast<float>(meld_cnt + kan_cnt) +
        0.05f * static_cast<float>(pairs_or_triples);
}

__device__ __forceinline__ float lam_cap_for_locks(
    int n_locks,
    float cap0,
    float cap1,
    float cap2p
) noexcept {
    if (n_locks <= 0) {
        return cap0;
    }
    if (n_locks == 1) {
        return cap1;
    }
    return cap2p;
}

}  // namespace

// Kernel 5: 8.0 KiB Warp-Slab Belief-Coupled Gumbel-PiKL / PMCTS Root Solver.
// 1 Warpgroup (128 threads) = 1 Coupled Node, 6,848 B SMEM (<= 8,192 B), <= 48 regs, STACK: 0!
__global__ __launch_bounds__(kWarpSlabThreads, 10) void v8_warp_slab_gumbel_pikl_kernel(
    WarpSlabConfig cfg,
    WarpSlabViews views
) {
    __shared__ Particle48B s_part[kWarpSlabThreads];
    __shared__ float s_w[kWarpSlabThreads];
    __shared__ float s_q[kShOpmmdMaxActions];
    __shared__ float s_prior[kShOpmmdMaxActions];
    __shared__ float s_gumbel[kShOpmmdMaxActions];
    __shared__ float s_pi[kShOpmmdMaxActions];
    __shared__ float s_warp4[4];
    __shared__ std::int32_t s_visits[kShOpmmdMaxActions];

    detail::pdl_wait_dependents();
    const int node = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (node >= cfg.num_nodes || cfg.num_particles <= 0) {
        return;
    }

    const int n_p = cfg.num_particles;
    const int n_a = (cfg.num_actions > kShOpmmdMaxActions)
        ? kShOpmmdMaxActions
        : ((cfg.num_actions > 0) ? cfg.num_actions : 1);
    const std::size_t p_base = static_cast<std::size_t>(node) * static_cast<std::size_t>(n_p);
    const std::size_t a_base =
        static_cast<std::size_t>(node) * static_cast<std::size_t>(cfg.num_actions);

    if (tid < n_a) {
        s_prior[tid] = views.prior_logits[a_base + static_cast<std::size_t>(tid)];
        s_q[tid] = 0.0f;
        s_visits[tid] = 0;
        std::uint64_t arng = cfg.rng_seed ^
            (static_cast<std::uint64_t>(node * 16 + tid + 1) * 0x9E3779B97F4A7C15ULL);
        const float u = detail::uniform_open01(arng);
        s_gumbel[tid] = -logf(-logf(u)) * cfg.gumbel_scale;
    }

    // Load first 128 coupled particles into SMEM Slab (6,144 B) + normalized particle weights.
    float w_sum_local = 0.0f;
    if (tid < n_p) {
        s_part[tid] = views.particles[p_base + static_cast<std::size_t>(tid)];
        const float w0 =
            fmaxf(views.particle_weights[p_base + static_cast<std::size_t>(tid)], 0.0f);
        s_w[tid] = w0;
        w_sum_local += w0;
    } else {
        s_w[tid] = 0.0f;
    }
    for (int p = tid + kWarpSlabThreads; p < n_p; p += kWarpSlabThreads) {
        w_sum_local += fmaxf(views.particle_weights[p_base + static_cast<std::size_t>(p)], 0.0f);
    }
    const float inv_w_sum = 1.0f / fmaxf(ws_block_sum_f32(w_sum_local, s_warp4), 1.0e-30f);
    if (tid < n_p) {
        s_w[tid] *= inv_w_sum;
    }
    __syncthreads();

    // Risk-neutral coupled Q(a) = sum_k b_k * V(w_k, a) (ZERO cross-world strategy fusion!).
    const std::size_t lv_node_base = static_cast<std::size_t>(node) *
        static_cast<std::size_t>(n_p) * static_cast<std::size_t>(cfg.num_actions);
    for (int a = 0; a < n_a; ++a) {
        float acc = 0.0f;
        for (int p = tid; p < n_p; p += kWarpSlabThreads) {
            const float wk = (p < kWarpSlabThreads)
                ? s_w[p]
                : (fmaxf(views.particle_weights[p_base + static_cast<std::size_t>(p)], 0.0f) *
                   inv_w_sum);
            const std::size_t lv_idx = lv_node_base +
                static_cast<std::size_t>(p) * static_cast<std::size_t>(cfg.num_actions) +
                static_cast<std::size_t>(a);
            acc += wk * views.leaf_values[lv_idx];
        }
        const float qa = ws_block_sum_f32(acc, s_warp4);
        if (tid == 0) {
            s_q[a] = qa;
        }
        __syncthreads();
    }

    // Gumbel-PiKL KL-regularized policy & Sequential Halving visit allocation (0 virtual loss!).
    if (tid == 0) {
        const float inv_c = 1.0f / fmaxf(cfg.c_pikl, 1.0e-4f);
        float max_z = -1.0e30f;
        for (int a = 0; a < n_a; ++a) {
            const float z = s_prior[a] + s_q[a] * inv_c;
            s_pi[a] = z;
            max_z = fmaxf(max_z, z);
        }
        float z_sum = 0.0f;
        for (int a = 0; a < n_a; ++a) {
            s_pi[a] = expf(s_pi[a] - max_z);
            z_sum += s_pi[a];
        }
        const float inv_z = 1.0f / fmaxf(z_sum, 1.0e-30f);
        for (int a = 0; a < n_a; ++a) {
            s_pi[a] *= inv_z;
        }

        // Sequential halving visits across top-m active actions using Gumbel + completed Q score.
        int active_mask = (1 << n_a) - 1;
        int m_cur = n_a;
        int rem_sims = (cfg.num_sims > 0) ? cfg.num_sims : n_a;
        for (int phase = 0; phase < 4 && m_cur > 1 && rem_sims > 0; ++phase) {
            const int per_a = (rem_sims / (2 * m_cur) > 0) ? (rem_sims / (2 * m_cur)) : 1;
            for (int a = 0; a < n_a; ++a) {
                if (((active_mask >> a) & 1) != 0 && rem_sims > 0) {
                    const int add = (per_a < rem_sims) ? per_a : rem_sims;
                    s_visits[a] += add;
                    rem_sims -= add;
                }
            }
            const int drop = m_cur - ((m_cur + 1) / 2);
            for (int d = 0; d < drop; ++d) {
                int worst_a = -1;
                float worst_score = 1.0e30f;
                for (int a = 0; a < n_a; ++a) {
                    if (((active_mask >> a) & 1) == 0) {
                        continue;
                    }
                    const float sc = s_prior[a] + s_gumbel[a] + s_q[a] * inv_c;
                    if (sc < worst_score) {
                        worst_score = sc;
                        worst_a = a;
                    }
                }
                if (worst_a >= 0) {
                    active_mask &= ~(1 << worst_a);
                    --m_cur;
                }
            }
        }
        if (rem_sims > 0) {
            int best_a = 0;
            float best_sc = -1.0e30f;
            for (int a = 0; a < n_a; ++a) {
                const float sc = s_prior[a] + s_gumbel[a] + s_q[a] * inv_c;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_a = a;
                }
            }
            s_visits[best_a] += rem_sims;
        }
    }
    __syncthreads();

    if (tid < n_a) {
        const std::size_t out_i = a_base + static_cast<std::size_t>(tid);
        if (views.q_values_out != nullptr) {
            views.q_values_out[out_i] = s_q[tid];
        }
        if (views.policy_out != nullptr) {
            views.policy_out[out_i] = s_pi[tid];
        }
        if (views.visit_counts_out != nullptr) {
            views.visit_counts_out[out_i] = s_visits[tid];
        }
    }

    // Compact any high-threat cliff particles across ALL 3 opponents and ALL p < n_p.
    if (views.cold_queue_idx_out != nullptr && views.cold_queue_count_out != nullptr) {
        for (int p = tid; p < n_p; p += kWarpSlabThreads) {
            const Particle48B part = (p < kWarpSlabThreads)
                ? s_part[p]
                : views.particles[p_base + static_cast<std::size_t>(p)];
            bool cliff = false;
            for (int opp = 0; opp < 3; ++opp) {
                const SwarPool16B h = detail::particle_get_opp(part, opp);
                const int melds = static_cast<int>((h.words[3] >> 24U) & 7U);
                const int kans = static_cast<int>((h.words[3] >> 27U) & 7U);
                if (melds + kans >= 3) {
                    cliff = true;
                }
            }
            if (cliff) {
                const std::uint32_t gslot = atomicAdd(views.cold_queue_count_out, 1U);
                views.cold_queue_idx_out[gslot] =
                    static_cast<std::uint32_t>(p_base) + static_cast<std::uint32_t>(p);
            }
        }
    }
    detail::pdl_launch_dependents();
}

// Kernel 6: Two-Phase Cold-Queue Hot MEL-Leaf Rollout (n_riichi_locked-gated).
// 1 CTA (128 threads) per node, 520 B SMEM (<= 6,144 B), <= 48 regs, STACK: 0!
__global__ __launch_bounds__(kWarpSlabThreads, 10) void v8_warp_slab_mel_rollout_hot_kernel(
    MelRolloutConfig cfg,
    MelRolloutViews views
) {
    __shared__ std::uint32_t s_cold_local[kWarpSlabThreads];
    __shared__ std::uint32_t s_local_cnt;
    __shared__ std::uint32_t s_global_base;

    detail::pdl_wait_dependents();
    const int node = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (node >= cfg.num_nodes || cfg.num_particles <= 0) {
        return;
    }

    const int n_p = cfg.num_particles;
    const int n_locks =
        (views.n_riichi_locked != nullptr) ? static_cast<int>(views.n_riichi_locked[node]) : 0;
    const float lam_cap = lam_cap_for_locks(n_locks, cfg.lam_cap_0, cfg.lam_cap_1, cfg.lam_cap_2p);
    const std::size_t base = static_cast<std::size_t>(node) * static_cast<std::size_t>(n_p);

    for (int tile = 0; tile < n_p; tile += kWarpSlabThreads) {
        if (tid == 0) {
            s_local_cnt = 0U;
        }
        __syncthreads();

        const int p = tile + tid;
        if (p < n_p) {
            const std::size_t idx = base + static_cast<std::size_t>(p);
            Particle48B part = views.particles_in[idx];
            SwarPool16B wall = views.wall_in[idx];
            std::uint64_t rng =
                cfg.rng_seed ^ (static_cast<std::uint64_t>(idx + 1U) * 0xBF58476D1CE4E5B9ULL);

            bool hit_cold = false;
            float roll_ev = 0.0f;
            int wall_rem = detail::swar_total_tiles(wall);

            for (int ply = 0; ply < cfg.max_ply && !hit_cold; ++ply) {
                if (wall_rem <= 0) {
                    hit_cold = true;
                    break;
                }
                // Fast register draw from WallBag + tsumogiri threat probe (no heavy yaku/fu code).
                const int draw_rank = static_cast<int>(
                    detail::splitmix64_next(rng) % static_cast<std::uint64_t>(wall_rem)
                );
                int acc = 0;
                int drawn_id = 0;
                for (int id = 0; id < detail::kIds37; ++id) {
                    const int c = detail::swar_get_id37(wall, id);
                    if (draw_rank < acc + c) {
                        drawn_id = id;
                        break;
                    }
                    acc += c;
                }
                detail::swar_add_id37(wall, drawn_id, -1);
                --wall_rem;

                const int seat = ply % 3;
                const SwarPool16B h_opp = detail::particle_get_opp(part, seat);
                const int copies_held =
                    detail::swar_get_face34(h_opp, detail::id37_to_face34(drawn_id));
                const float threat = swar_hand_threat_score(h_opp);
                if (copies_held >= 2 && (threat > 0.60f || n_locks >= 2)) {
                    hit_cold = true;
                    roll_ev -= 1.25f * threat;
                } else {
                    roll_ev += (detail::is_red5_id37(drawn_id) ? -0.15f : 0.03f);
                }
            }

            if (views.hot_ev_out != nullptr) {
                views.hot_ev_out[idx] = lam_cap * roll_ev;
            }
            if (hit_cold && views.cold_queue_idx_out != nullptr &&
                views.cold_queue_count_out != nullptr) {
                const std::uint32_t slot = atomicAdd(&s_local_cnt, 1U);
                s_cold_local[slot] = static_cast<std::uint32_t>(idx);
            }
        }
        __syncthreads();

        if (views.cold_queue_idx_out != nullptr && views.cold_queue_count_out != nullptr) {
            if (tid == 0 && s_local_cnt > 0U) {
                s_global_base = atomicAdd(views.cold_queue_count_out, s_local_cnt);
            }
            __syncthreads();
            if (static_cast<std::uint32_t>(tid) < s_local_cnt) {
                views.cold_queue_idx_out[s_global_base + static_cast<std::uint32_t>(tid)] =
                    s_cold_local[tid];
            }
            __syncthreads();
        }
    }
    detail::pdl_launch_dependents();
}

// Kernel 7: PDL-Chained Compacted Cold-Queue Terminal Scoring Kernel.
// Scores ONLY active terminal particles from hot MEL-Leaf; 0 B SMEM (<= 6,144 B), <= 48 regs, STACK: 0!
__global__ __launch_bounds__(kWarpSlabThreads, 8) void v8_warp_slab_mel_cold_score_kernel(
    MelColdConfig cfg,
    MelColdViews views
) {
    detail::pdl_wait_dependents();
    if (views.cold_queue_count == nullptr || cfg.max_cold_items <= 0) {
        return;
    }
    const std::uint32_t raw_cnt = *views.cold_queue_count;
    const std::uint32_t limit = (raw_cnt < static_cast<std::uint32_t>(cfg.max_cold_items))
        ? raw_cnt
        : static_cast<std::uint32_t>(cfg.max_cold_items);
    const std::uint32_t item =
        static_cast<std::uint32_t>(blockIdx.x) * static_cast<std::uint32_t>(kWarpSlabThreads) +
        static_cast<std::uint32_t>(threadIdx.x);
    if (item >= limit) {
        return;
    }

    const std::uint32_t pidx = views.cold_queue_idx[item];
    const Particle48B part = views.particles[pidx];
    const float t0 = swar_hand_threat_score(detail::particle_get_opp(part, 0));
    const float t1 = swar_hand_threat_score(detail::particle_get_opp(part, 1));
    const float t2 = swar_hand_threat_score(detail::particle_get_opp(part, 2));
    const float max_t = fmaxf(t0, fmaxf(t1, t2));

    int high_threats = 0;
    if (t0 > 0.55f) {
        ++high_threats;
    }
    if (t1 > 0.55f) {
        ++high_threats;
    }
    if (t2 > 0.55f) {
        ++high_threats;
    }
    const float lam = lam_cap_for_locks(high_threats, cfg.lam_cap_0, cfg.lam_cap_1, cfg.lam_cap_2p);
    const float base = (views.base_ev != nullptr) ? views.base_ev[pidx] : 0.0f;
    const float term_score = -2.0f * max_t - 0.35f * (t0 + t1 + t2);
    views.terminal_ev_out[pidx] = (1.0f - lam) * base + lam * term_score;
}

// Kernel 8: Tier P3 Ponder Discrete Shock Hard-Flush + Quiet Multi-Action Vector James-Stein Blend.
// 1 warp per node (4 nodes per 128-thread CTA), 0 B SMEM (<= 2,048 B), <= 32 regs, STACK: 0!
__global__ __launch_bounds__(kWarpSlabThreads, 10) void v8_ponder_vector_js_blend_kernel(
    PonderJsConfig cfg,
    PonderJsViews views
) {
    detail::pdl_wait_dependents();
    const int wid = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int node = static_cast<int>(blockIdx.x) * 4 + wid;
    if (node >= cfg.num_nodes || cfg.num_actions <= 0) {
        return;
    }

    const int n_a = (cfg.num_actions > kShOpmmdMaxActions) ? kShOpmmdMaxActions : cfg.num_actions;
    const std::size_t base =
        static_cast<std::size_t>(node) * static_cast<std::size_t>(cfg.num_actions);

    float p_old = 0.0f;
    float p_new = 0.0f;
    float js_term = 0.0f;
    float diff2 = 0.0f;
    if (lane < n_a) {
        p_old = fmaxf(views.old_policy[base + static_cast<std::size_t>(lane)], 0.0f);
        p_new = fmaxf(views.new_policy[base + static_cast<std::size_t>(lane)], 0.0f);
        const float m = 0.5f * (p_old + p_new);
        if (p_old > 1.0e-12f && m > 1.0e-12f) {
            js_term += 0.5f * p_old * logf(p_old / m);
        }
        if (p_new > 1.0e-12f && m > 1.0e-12f) {
            js_term += 0.5f * p_new * logf(p_new / m);
        }
        const float d = p_new - p_old;
        diff2 = d * d;
    }

    const float js_div = fmaxf(ws_warp_sum_f32(js_term), 0.0f);
    const float d2_sum = ws_warp_sum_f32(diff2);
    const bool shock = (views.shock_flags != nullptr && views.shock_flags[node] != 0U) ||
        (js_div >= cfg.shock_flush_thresh);

    // Hard-flush (gamma=0) on any discrete shock; Vector James-Stein shrinkage on quiet cycles.
    // gamma is the weight on old_policy: small ||new-old||^2 => high gamma (reuse ponder);
    // large shift => gamma -> 0 (trust fresh probe), capped at 0.80f for finite old variance.
    float gamma = 0.0f;
    if (!shock && n_a >= 3) {
        const float df = static_cast<float>(n_a - 2);
        const float v_probe = 0.00390625f;  // 1/256 single fresh B=256 micro-wave variance
        const float js_shrink = fminf(0.80f, (df * v_probe) / fmaxf(d2_sum, 1.0e-12f));
        gamma = fminf(fmaxf(js_shrink * expf(-cfg.js_beta * js_div), 0.0f), 0.80f);
    } else if (!shock) {
        gamma = fminf(fmaxf(0.50f * expf(-cfg.js_beta * js_div), 0.0f), 0.80f);
    }

    float blended = 0.0f;
    if (lane < n_a) {
        blended = fmaxf((1.0f - gamma) * p_new + gamma * p_old, 0.0f);
    }
    const float b_sum = fmaxf(ws_warp_sum_f32(blended), 1.0e-30f);
    if (lane < n_a) {
        views.blended_policy_out[base + static_cast<std::size_t>(lane)] = blended / b_sum;
    }
    if (lane == 0 && views.js_div_out != nullptr) {
        views.js_div_out[node] = js_div;
    }
    detail::pdl_launch_dependents();
}

void launch_v8_warp_slab_gumbel_pikl(
    const WarpSlabConfig& c,
    const WarpSlabViews& v,
    cudaStream_t s
) {
    if (c.num_nodes <= 0 || c.num_particles <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(c.num_nodes);
    v8_warp_slab_gumbel_pikl_kernel<<<blocks, kWarpSlabThreads, 0, s>>>(c, v);
}

void launch_v8_warp_slab_mel_rollout_hot(
    const MelRolloutConfig& cfg,
    const MelRolloutViews& v,
    cudaStream_t stream
) {
    if (cfg.num_nodes <= 0 || cfg.num_particles <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.num_nodes);
    v8_warp_slab_mel_rollout_hot_kernel<<<blocks, kWarpSlabThreads, 0, stream>>>(cfg, v);
}

void launch_v8_warp_slab_mel_cold_score(
    const MelColdConfig& cfg,
    const MelColdViews& v,
    cudaStream_t stream
) {
    if (cfg.max_cold_items <= 0) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.max_cold_items + kWarpSlabThreads - 1) / kWarpSlabThreads);
    v8_warp_slab_mel_cold_score_kernel<<<blocks, kWarpSlabThreads, 0, stream>>>(cfg, v);
}

void launch_v8_ponder_vector_js_blend(
    const PonderJsConfig& c,
    const PonderJsViews& v,
    cudaStream_t s
) {
    if (c.num_nodes <= 0 || c.num_actions <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((c.num_nodes + 3) / 4);
    v8_ponder_vector_js_blend_kernel<<<blocks, kWarpSlabThreads, 0, s>>>(c, v);
}

}  // namespace hydra3::kernels::v8
