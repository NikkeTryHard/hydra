#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v74_deferred_ops.hpp"

namespace hydra3::v72 {
namespace {

using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr int kWarp = 32;
constexpr int kThreads = 128;
constexpr int kWarpsPerBlk = kThreads / kWarp;
constexpr U32 kFullMask = 0xFFFFFFFFU;

static_assert(
    sizeof(mahcu::State) % sizeof(U32) == 0U && alignof(mahcu::State) >= alignof(U32),
    "mahcu::State must be 4-byte aligned and a multiple of 4 bytes for warp copies"
);

void ck_v74(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float warp_sum_f32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float sel4(int idx, float v0, float v1, float v2, float v3) noexcept {
    return (idx == 0) ? v0 : ((idx == 1) ? v1 : ((idx == 2) ? v2 : v3));
}

// Pure-register 4-seat accumulator (zero dynamic indexing -> guaranteed STACK: 0).
struct Reg4 {
    float v0 = 0.0F;
    float v1 = 0.0F;
    float v2 = 0.0F;
    float v3 = 0.0F;

    __device__ __forceinline__ void zero() noexcept {
        v0 = 0.0F;
        v1 = 0.0F;
        v2 = 0.0F;
        v3 = 0.0F;
    }

    __device__ __forceinline__ void scale(float k) noexcept {
        v0 *= k;
        v1 *= k;
        v2 *= k;
        v3 *= k;
    }

    __device__ __forceinline__ void add(float a0, float a1, float a2, float a3) noexcept {
        v0 += a0;
        v1 += a1;
        v2 += a2;
        v3 += a3;
    }

    __device__ __forceinline__ float get(int s) const noexcept {
        return sel4(s, v0, v1, v2, v3);
    }

    __device__ __forceinline__ void set(int s, float val) noexcept {
        if (s == 0) {
            v0 = val;
        } else if (s == 1) {
            v1 = val;
        } else if (s == 2) {
            v2 = val;
        } else {
            v3 = val;
        }
    }
};

__device__ __forceinline__ void apply_kyoku_boundary(
    bool is_term,
    bool is_kyoku,
    bool use_vgrp,
    bool use_c_inter,
    float vgrp_keep,
    float c_inter,
    Reg4& tr,
    Reg4& ar
) noexcept {
    if (is_term) {
        tr.zero();
        ar.zero();
    } else if (is_kyoku) {
        if (use_vgrp) {
            tr.scale(vgrp_keep);
            ar.scale(vgrp_keep);
        } else if (use_c_inter) {
            tr.scale(c_inter);
        }
    }
}

__device__ __forceinline__ void warp_copy_state_u32(
    mahcu::State* dst,
    const mahcu::State* src,
    int lane
) noexcept {
    constexpr int kWords = static_cast<int>(sizeof(mahcu::State) / sizeof(U32));
    const auto* src_w = reinterpret_cast<const U32*>(src);
    auto* dst_w = reinterpret_cast<U32*>(dst);
    for (int w = lane; w < kWords; w += kWarp) {
        dst_w[w] = src_w[w];
    }
}

// A6b: 4 lanes per game (1 lane per action category 0..3), 8 games per warp, STACK: 0.
__global__ void __launch_bounds__(kThreads, 6) v74_vr3_opp_cv_4cat_kernel(Vr3OppCv4CatArgs a) {
    const int tid = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int g = tid >> 2;
    const int c = tid & 3;
    const bool active_g = (g < a.games);

    const float raw_w = sel4(c, a.w_opp_cat4[0], a.w_opp_cat4[1], a.w_opp_cat4[2], a.w_opp_cat4[3]);
    const float w_c = a.clamp_weights_01 ? fminf(1.0F, fmaxf(0.0F, raw_w)) : raw_w;
    const float eff_gamma = fminf(1.0F, fmaxf(0.0F, a.gamma_chance));
    const float decay = a.gamma * a.gae_lambda;
    const bool use_vgrp = (a.vgrp_keep < 0.999999F);
    const bool use_c_inter = (!use_vgrp) && (fabsf(a.c_inter - 1.0F) > 1.0e-6F);
    const bool use_rel = (a.v_exp4_rel_tb != nullptr && a.q_chosen4_rel_tb != nullptr);
    const bool use_abs = (!use_rel) && (a.opp_diff_abs_tb4 != nullptr);
    const Sz b_sz = static_cast<Sz>(a.games);

    Reg4 tr{};
    Reg4 ar{};
    for (int t = a.horizon - 1; t >= 0; --t) {
        float contrib = 0.0F;
        bool write_adv = false;
        Sz idx = 0U;

        if (active_g) {
            idx = static_cast<Sz>(t) * b_sz + static_cast<Sz>(g);
            if (a.valid_tb != nullptr && a.valid_tb[idx] == 0U) {
                if (a.opp_trace_out_tb4 != nullptr) {
                    a.opp_trace_out_tb4[idx * 4U + static_cast<Sz>(c)] = 0.0F;
                }
            } else {
                const bool is_term = (a.term_done_tb != nullptr) && (a.term_done_tb[idx] != 0U);
                const bool is_kyoku = (a.kyoku_done_tb != nullptr) && (a.kyoku_done_tb[idx] != 0U);
                apply_kyoku_boundary(
                    is_term,
                    is_kyoku,
                    use_vgrp,
                    use_c_inter,
                    a.vgrp_keep,
                    a.c_inter,
                    tr,
                    ar
                );
                const int act = static_cast<int>(a.actor_seat_tb[idx]) & 3;
                const int step_cat =
                    (a.cat_win_tb != nullptr) ? (static_cast<int>(a.cat_win_tb[idx]) & 3) : 0;
                const bool lc_ok = (a.legal_count_tb == nullptr) || (a.legal_count_tb[idx] >= 2U);
                if (step_cat == c && lc_ok) {
                    const Sz base4 = idx * 4U;
                    if (use_rel) {
                        const float r1 =
                            a.v_exp4_rel_tb[base4 + 1U] - a.q_chosen4_rel_tb[base4 + 1U];
                        const float r2 =
                            a.v_exp4_rel_tb[base4 + 2U] - a.q_chosen4_rel_tb[base4 + 2U];
                        const float r3 =
                            a.v_exp4_rel_tb[base4 + 3U] - a.q_chosen4_rel_tb[base4 + 3U];
                        ar.add(
                            (act == 0) ? 0.0F : ((act == 3) ? r1 : ((act == 2) ? r2 : r3)),
                            (act == 1) ? 0.0F : ((act == 0) ? r1 : ((act == 3) ? r2 : r3)),
                            (act == 2) ? 0.0F : ((act == 1) ? r1 : ((act == 0) ? r2 : r3)),
                            (act == 3) ? 0.0F : ((act == 2) ? r1 : ((act == 1) ? r2 : r3))
                        );
                    } else if (use_abs) {
                        ar.add(
                            (act == 0) ? 0.0F : a.opp_diff_abs_tb4[base4 + 0U],
                            (act == 1) ? 0.0F : a.opp_diff_abs_tb4[base4 + 1U],
                            (act == 2) ? 0.0F : a.opp_diff_abs_tb4[base4 + 2U],
                            (act == 3) ? 0.0F : a.opp_diff_abs_tb4[base4 + 3U]
                        );
                    }
                }
                const float x_c = ar.get(act) + decay * tr.get(act);
                tr.set(act, x_c);
                ar.set(act, 0.0F);
                if (a.opp_trace_out_tb4 != nullptr) {
                    a.opp_trace_out_tb4[idx * 4U + static_cast<Sz>(c)] = x_c;
                }
                contrib = w_c * x_c;
                write_adv = (c == 0) && (a.adv_io_tb != nullptr) &&
                    ((a.hero_mask_tb == nullptr) || (a.hero_mask_tb[idx] != 0U));
            }
        }
        contrib += __shfl_xor_sync(kFullMask, contrib, 1);
        contrib += __shfl_xor_sync(kFullMask, contrib, 2);
        if (write_adv) {
            a.adv_io_tb[idx] += eff_gamma * contrib;
        }
    }
}

// Shared warp helper for DrawCV-37 wall probabilities p0/p1 and expectation m = E_{k~U}[d_hat[k]].
__device__ __forceinline__ bool draw_cv37_wall_mean(
    const float* d_hat,
    const std::uint8_t* u37,
    int obs,
    int seat,
    std::uint8_t draw_valid,
    Sz b_sz,
    int lane,
    float& p0,
    float& p1,
    Reg4& m
) noexcept {
    const Sz u_base = b_sz * static_cast<Sz>(kV74DrawCvTiles);
    const float u0 = static_cast<float>(u37[u_base + static_cast<Sz>(lane)]);
    const float u1 =
        (lane < 5) ? static_cast<float>(u37[u_base + static_cast<Sz>(lane + 32)]) : 0.0F;
    const float u_sum = warp_sum_f32(u0 + u1);
    const bool valid = (draw_valid != 0U) && (u_sum > 0.5F) && (obs >= 0) &&
        (obs < kV74DrawCvTiles) && (seat >= 0) && (seat < 4);
    if (!valid) {
        return false;
    }
    const float inv_u = 1.0F / u_sum;
    p0 = u0 * inv_u;
    p1 = u1 * inv_u;
    const Sz d_base = b_sz * static_cast<Sz>(kV74DrawCvTiles) * 4U;
    const Sz off0 = d_base + static_cast<Sz>(lane) * 4U;
    float s0 = p0 * d_hat[off0 + 0U];
    float s1 = p0 * d_hat[off0 + 1U];
    float s2 = p0 * d_hat[off0 + 2U];
    float s3 = p0 * d_hat[off0 + 3U];
    if (lane < 5) {
        const Sz off1 = d_base + static_cast<Sz>(lane + 32) * 4U;
        s0 += p1 * d_hat[off1 + 0U];
        s1 += p1 * d_hat[off1 + 1U];
        s2 += p1 * d_hat[off1 + 2U];
        s3 += p1 * d_hat[off1 + 3U];
    }
    m = Reg4{warp_sum_f32(s0), warp_sum_f32(s1), warp_sum_f32(s2), warp_sum_f32(s3)};
    return true;
}

// A6c: 1 warp per sample, coalesced 37-tile expectation + own/opp split, STACK: 0.
__global__ void __launch_bounds__(kThreads, 6) v74_draw_cv37_trace_kernel(Vr3DrawCv37TraceArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= a.batch) {
        return;
    }
    const Sz b_sz = static_cast<Sz>(b);
    const int obs = static_cast<int>(a.obs_tile37_b[b]);
    const int seat = static_cast<int>(a.draw_seat_b[b]);
    float p0 = 0.0F;
    float p1 = 0.0F;
    Reg4 m{};
    if (!draw_cv37_wall_mean(
            a.d_hat_b37_4,
            a.u37_b37,
            obs,
            seat,
            a.draw_valid_b[b],
            b_sz,
            lane,
            p0,
            p1,
            m
        )) {
        if (lane < 4 && a.delta_out_b4 != nullptr) {
            a.delta_out_b4[b_sz * 4U + static_cast<Sz>(lane)] = 0.0F;
        }
        if (lane < 8 && a.split_own_opp_out_b4x2 != nullptr) {
            a.split_own_opp_out_b4x2[b_sz * 8U + static_cast<Sz>(lane)] = 0.0F;
        }
        return;
    }
    if (lane < 4) {
        const Sz obs_off = (b_sz * static_cast<Sz>(kV74DrawCvTiles) + static_cast<Sz>(obs)) * 4U;
        const int s_act =
            (a.actor_seat_b != nullptr) ? (static_cast<int>(a.actor_seat_b[b]) & 3) : 0;
        const int rel = (a.actor_seat_b != nullptr) ? ((lane - s_act) & 3) : lane;
        const float val = a.d_hat_b37_4[obs_off + static_cast<Sz>(rel)] - m.get(rel);
        if (a.delta_out_b4 != nullptr) {
            a.delta_out_b4[b_sz * 4U + static_cast<Sz>(lane)] = val;
        }
        if (a.split_own_opp_out_b4x2 != nullptr) {
            const bool is_own = (lane == seat);
            const Sz out_off = (b_sz * 4U + static_cast<Sz>(lane)) * 2U;
            a.split_own_opp_out_b4x2[out_off + 0U] = is_own ? val : 0.0F;
            a.split_own_opp_out_b4x2[out_off + 1U] = is_own ? 0.0F : val;
        }
    }
}

__device__ __forceinline__ float huber_loss(float e, float delta) noexcept {
    if (delta > 0.0F) {
        const float ae = fabsf(e);
        return (ae <= delta) ? (0.5F * e * e) : (delta * (ae - 0.5F * delta));
    }
    return 0.5F * e * e;
}

__device__ __forceinline__ float huber_grad(float e, float delta) noexcept {
    return (delta > 0.0F) ? fminf(delta, fmaxf(-delta, e)) : e;
}

// A6c: 1 warp per sample, centered MSE/Huber loss & exact gauge-invariant backward, STACK: 0.
__global__ void __launch_bounds__(kThreads, 6) v74_draw_cv37_loss_bwd_kernel(
    Vr3DrawCv37LossBwdArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= a.batch) {
        return;
    }
    const Sz b_sz = static_cast<Sz>(b);
    const Sz d_base = b_sz * static_cast<Sz>(kV74DrawCvTiles) * 4U;
    const Sz off0 = d_base + static_cast<Sz>(lane) * 4U;
    const Sz off1 = d_base + static_cast<Sz>(lane + 32) * 4U;
    const int obs = static_cast<int>(a.obs_tile37_b[b]);
    const int seat = static_cast<int>(a.draw_seat_b[b]);
    float p0 = 0.0F;
    float p1 = 0.0F;
    Reg4 m{};
    if (!draw_cv37_wall_mean(
            a.d_hat_b37_4,
            a.u37_b37,
            obs,
            seat,
            a.draw_valid_b[b],
            b_sz,
            lane,
            p0,
            p1,
            m
        )) {
        for (Sz r = 0U; r < 4U; ++r) {
            a.d_d_hat_out[off0 + r] = 0.0F;
            if (lane < 5) {
                a.d_d_hat_out[off1 + r] = 0.0F;
            }
        }
        return;
    }

    const Sz obs_off = d_base + static_cast<Sz>(obs) * 4U;
    const Sz t_off = b_sz * 4U;
    const float e0 = (a.d_hat_b37_4[obs_off + 0U] - m.v0) - a.target_dv4_b4[t_off + 0U];
    const float e1 = (a.d_hat_b37_4[obs_off + 1U] - m.v1) - a.target_dv4_b4[t_off + 1U];
    const float e2 = (a.d_hat_b37_4[obs_off + 2U] - m.v2) - a.target_dv4_b4[t_off + 2U];
    const float e3 = (a.d_hat_b37_4[obs_off + 3U] - m.v3) - a.target_dv4_b4[t_off + 3U];
    const float sc = a.weight * a.loss_scale;
    const float sc_q = 0.25F * sc;
    const float gw = fmaxf(a.gauge_weight, 0.0F);
    const float g0 = huber_grad(e0, a.huber_delta);
    const float g1 = huber_grad(e1, a.huber_delta);
    const float g2 = huber_grad(e2, a.huber_delta);
    const float g3 = huber_grad(e3, a.huber_delta);
    const float ind0 = (lane == obs) ? 1.0F : 0.0F;
    a.d_d_hat_out[off0 + 0U] = sc_q * (g0 * (ind0 - p0) + gw * m.v0 * p0);
    a.d_d_hat_out[off0 + 1U] = sc_q * (g1 * (ind0 - p0) + gw * m.v1 * p0);
    a.d_d_hat_out[off0 + 2U] = sc_q * (g2 * (ind0 - p0) + gw * m.v2 * p0);
    a.d_d_hat_out[off0 + 3U] = sc_q * (g3 * (ind0 - p0) + gw * m.v3 * p0);
    if (lane < 5) {
        const float ind1 = ((lane + 32) == obs) ? 1.0F : 0.0F;
        a.d_d_hat_out[off1 + 0U] = sc_q * (g0 * (ind1 - p1) + gw * m.v0 * p1);
        a.d_d_hat_out[off1 + 1U] = sc_q * (g1 * (ind1 - p1) + gw * m.v1 * p1);
        a.d_d_hat_out[off1 + 2U] = sc_q * (g2 * (ind1 - p1) + gw * m.v2 * p1);
        a.d_d_hat_out[off1 + 3U] = sc_q * (g3 * (ind1 - p1) + gw * m.v3 * p1);
    }
    if (lane == 0 && a.loss_out2 != nullptr) {
        const float l_main = 0.25F *
            (huber_loss(e0, a.huber_delta) + huber_loss(e1, a.huber_delta) +
             huber_loss(e2, a.huber_delta) + huber_loss(e3, a.huber_delta));
        const float l_gauge = gw * 0.125F * (m.v0 * m.v0 + m.v1 * m.v1 + m.v2 * m.v2 + m.v3 * m.v3);
        atomicAdd(&a.loss_out2[0], sc * (l_main + l_gauge));
        atomicAdd(&a.loss_out2[1], 1.0F);
    }
}

// D3: Warp-coalesced capture of non-terminal South-3/4 (round >= min_round) mahcu::State.
__global__ void __launch_bounds__(
    kThreads,
    6
) v74_d3_capture_s34_kernel(D3CaptureS34Args a, int game_offset, int chunk_games) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int local_g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (local_g >= chunk_games) {
        return;
    }
    const int g = game_offset + local_g;
    int slot = -1;
    if (lane == 0) {
        const mahcu::State& st = a.live_states[g];
        const bool k_ok = (a.kyoku_done_mask == nullptr) || (a.kyoku_done_mask[g] != 0U);
        const bool t_ok = (a.term_done_mask == nullptr) || (a.term_done_mask[g] == 0U);
        if (k_ok && t_ok && !st.terminated && !st.truncated &&
            static_cast<int>(st.round.round) >= a.min_round) {
            slot = static_cast<int>(
                atomicAdd(a.archive.d_write_cursor, 1U) % static_cast<U32>(a.archive.capacity)
            );
        }
    }
    slot = __shfl_sync(kFullMask, slot, 0);
    if (slot < 0) {
        return;
    }
    warp_copy_state_u32(&a.archive.d_states[slot], &a.live_states[g], lane);
    if (lane < 4 && a.live_prof_id4_opt != nullptr && a.archive.d_prof_id4_opt != nullptr) {
        a.archive.d_prof_id4_opt[static_cast<Sz>(slot) * 4U + static_cast<Sz>(lane)] =
            a.live_prof_id4_opt[static_cast<Sz>(g) * 4U + static_cast<Sz>(lane)];
    }
}

// D3: Warp-coalesced probabilistic reset of finished non-heldout lanes from S3/4 archive.
__global__ void __launch_bounds__(kThreads, 6) v74_d3_reset_finished_lanes_kernel(
    D3ResetFinishedLanesArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= a.games) {
        return;
    }
    int pick = -1;
    if (lane == 0) {
        const U32 cursor = *a.archive.d_write_cursor;
        const U32 cap_u = static_cast<U32>(a.archive.capacity);
        const U32 fill = (cursor < cap_u) ? cursor : cap_u;
        const bool is_done = (a.term_done_mask != nullptr) ? (a.term_done_mask[g] != 0U)
                                                           : a.live_states[g].terminated;
        const bool is_heldout = (a.heldout_mask != nullptr) && (a.heldout_mask[g] != 0U);
        if (fill > 0U && a.s34_reset_prob > 0.0F && is_done && !is_heldout) {
            const U32 step_lo = static_cast<U32>(a.rng_step);
            const U32 step_hi = static_cast<U32>(a.rng_step >> 32U);
            const U32 k0 = static_cast<U32>(a.rng_seed) + step_hi * 0x9E3779B9U;
            const U32 k1 = static_cast<U32>(a.rng_seed >> 32U) + step_hi * 0xBB67AE85U;
            const Philox4x32Out r =
                philox4x32_10(static_cast<U32>(g), 0xD3534001U, step_lo, a.rng_stream_id, k0, k1);
            if (a.s34_reset_prob >= 1.0F || philox_u01_open(r.v0) < a.s34_reset_prob) {
                pick = static_cast<int>((static_cast<U64>(r.v1) * static_cast<U64>(fill)) >> 32U);
            }
        }
        if (a.was_reset_out_opt != nullptr) {
            a.was_reset_out_opt[g] = (pick >= 0) ? 1U : 0U;
        }
        if (pick >= 0 && a.archive.d_total_replayed != nullptr) {
            atomicAdd(a.archive.d_total_replayed, 1U);
        }
    }
    pick = __shfl_sync(kFullMask, pick, 0);
    if (pick < 0) {
        return;
    }
    warp_copy_state_u32(&a.live_states[g], &a.archive.d_states[pick], lane);
    __syncwarp(kFullMask);
    if (lane == 0) {
        a.live_states[g].terminated = false;
        a.live_states[g].truncated = false;
    }
    if (lane < 4 && a.live_prof_id4_opt != nullptr && a.archive.d_prof_id4_opt != nullptr) {
        a.live_prof_id4_opt[static_cast<Sz>(g) * 4U + static_cast<Sz>(lane)] =
            a.archive.d_prof_id4_opt[static_cast<Sz>(pick) * 4U + static_cast<Sz>(lane)];
    }
}

__device__ __forceinline__ std::uint8_t sample_util_profile(
    float u,
    const float probs[kV74NumUtilProfiles]
) noexcept {
    float tot = 0.0F;
#pragma unroll
    for (int k = 0; k < kV74NumUtilProfiles; ++k) {
        tot += fmaxf(probs[k], 0.0F);
    }
    if (!(tot > 0.0F)) {
        return 0U;
    }
    const float target = u * tot;
    float acc = 0.0F;
    std::uint8_t last_nz = 0U;
#pragma unroll
    for (int k = 0; k < kV74NumUtilProfiles; ++k) {
        const float pk = fmaxf(probs[k], 0.0F);
        if (pk > 0.0F) {
            last_nz = static_cast<std::uint8_t>(k);
        }
        acc += pk;
        if (target < acc) {
            return static_cast<std::uint8_t>(k);
        }
    }
    return last_nz;
}

// A4: Per-lane / per-seat multi-utility payoff generator, STACK: 0.
__global__ void __launch_bounds__(256, 4) v74_multi_util_payoffs_kernel(A4MultiUtilPayoffArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const bool do_sample = (a.reset_mask_opt == nullptr) || (a.reset_mask_opt[g] != 0U);
    const Sz g_sz = static_cast<Sz>(g);
    std::uint8_t lane_pid = 0U;
    if (!a.per_seat) {
        if (a.profile_id_in != nullptr) {
            lane_pid = a.profile_id_in[g];
        } else if (do_sample) {
            const float u = philox_uniform_open(
                0xA400U,
                static_cast<U32>(g),
                a.rng_step,
                a.rng_stream_id,
                a.rng_seed
            );
            lane_pid = sample_util_profile(u, a.profile_probs);
        } else if (a.profile_id_out != nullptr) {
            lane_pid = a.profile_id_out[g];
        }
        if (a.profile_id_out != nullptr) {
            a.profile_id_out[g] = lane_pid;
        }
    }
    for (int s = 0; s < 4; ++s) {
        std::uint8_t pid = lane_pid;
        if (a.per_seat) {
            const Sz ps_idx = g_sz * 4U + static_cast<Sz>(s);
            if (a.profile_id_in != nullptr) {
                pid = a.profile_id_in[ps_idx];
            } else if (do_sample) {
                const float u = philox_uniform_open(
                    static_cast<U32>(0xA400 + s),
                    static_cast<U32>(g),
                    a.rng_step,
                    a.rng_stream_id,
                    a.rng_seed
                );
                pid = sample_util_profile(u, a.profile_probs);
            } else if (a.profile_id_out != nullptr) {
                pid = a.profile_id_out[ps_idx];
            }
            if (a.profile_id_out != nullptr) {
                a.profile_id_out[ps_idx] = pid;
            }
        }
        const V72PayoffVec pv =
            v74_util_profile_payoff(static_cast<V74UtilProfile>(pid), a.uma_lambda);
        if (a.u4_out_b4x4 != nullptr) {
            const Sz off = (g_sz * 4U + static_cast<Sz>(s)) * 4U;
            a.u4_out_b4x4[off + 0U] = pv.u[0];
            a.u4_out_b4x4[off + 1U] = pv.u[1];
            a.u4_out_b4x4[off + 2U] = pv.u[2];
            a.u4_out_b4x4[off + 3U] = pv.u[3];
        }
        if (s == 0 && a.u4_lane_out_b4 != nullptr) {
            a.u4_lane_out_b4[g_sz * 4U + 0U] = pv.u[0];
            a.u4_lane_out_b4[g_sz * 4U + 1U] = pv.u[1];
            a.u4_lane_out_b4[g_sz * 4U + 2U] = pv.u[2];
            a.u4_lane_out_b4[g_sz * 4U + 3U] = pv.u[3];
        }
        if (a.term_rank4_abs_opt != nullptr && a.term_payoff_out_b4 != nullptr) {
            const int rk = static_cast<int>(a.term_rank4_abs_opt[g_sz * 4U + static_cast<Sz>(s)]);
            const int rk_c = (rk > 3) ? 3 : rk;
            a.term_payoff_out_b4[g_sz * 4U + static_cast<Sz>(s)] =
                sel4(rk_c, pv.u[0], pv.u[1], pv.u[2], pv.u[3]);
        }
    }
}

__device__ __forceinline__ void add_zero_sum_term(
    const std::uint8_t* flags4,
    Sz base4,
    float coeff,
    Reg4& b
) noexcept {
    if (coeff == 0.0F || flags4 == nullptr) {
        return;
    }
    const float f0 = (flags4[base4 + 0U] != 0U) ? 1.0F : 0.0F;
    const float f1 = (flags4[base4 + 1U] != 0U) ? 1.0F : 0.0F;
    const float f2 = (flags4[base4 + 2U] != 0U) ? 1.0F : 0.0F;
    const float f3 = (flags4[base4 + 3U] != 0U) ? 1.0F : 0.0F;
    const float n = f0 + f1 + f2 + f3;
    constexpr float k43 = 4.0F / 3.0F;
    constexpr float k13 = 1.0F / 3.0F;
    b.add(
        coeff * (k43 * f0 - k13 * n),
        coeff * (k43 * f1 - k13 * n),
        coeff * (k43 * f2 - k13 * n),
        coeff * (k43 * f3 - k13 * n)
    );
}

__device__ __forceinline__ Reg4
compute_step_style_bonus4(const StyleShapingBonusArgs& a, Sz base4) noexcept {
    Reg4 b{};
    add_zero_sum_term(a.open_win4_tb, base4, a.open_win_bonus, b);
    add_zero_sum_term(a.dama_win4_tb, base4, a.dama_win_bonus, b);
    add_zero_sum_term(a.riichi_decl4_tb, base4, -a.riichi_penalty, b);
    return b;
}

__global__ void __launch_bounds__(256, 4) v74_style_shaping_step_kernel(StyleShapingBonusArgs a) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= a.horizon * a.games || a.bonus4_out_tb4 == nullptr) {
        return;
    }
    const Sz u_idx = static_cast<Sz>(idx);
    const Sz base4 = u_idx * 4U;
    const Reg4 b = (a.valid_tb == nullptr || a.valid_tb[u_idx] != 0U)
        ? compute_step_style_bonus4(a, base4)
        : Reg4{};
    a.bonus4_out_tb4[base4 + 0U] = b.v0;
    a.bonus4_out_tb4[base4 + 1U] = b.v1;
    a.bonus4_out_tb4[base4 + 2U] = b.v2;
    a.bonus4_out_tb4[base4 + 3U] = b.v3;
}

__global__ void __launch_bounds__(kThreads, 6) v74_style_shaping_trace_kernel(
    StyleShapingBonusArgs a
) {
    const int g = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const Sz b_sz = static_cast<Sz>(a.games);
    const float gl = a.gamma * a.gae_lambda;
    const bool use_vgrp = (a.vgrp_keep < 0.999999F);
    const bool use_c_inter = (!use_vgrp) && (fabsf(a.c_inter - 1.0F) > 1.0e-6F);
    Reg4 gae{};
    Reg4 ar{};
    for (int t = a.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b_sz + static_cast<Sz>(g);
        const Sz base4 = idx * 4U;
        if (a.valid_tb != nullptr && a.valid_tb[idx] == 0U) {
            if (a.bonus4_out_tb4 != nullptr) {
                for (Sz r = 0U; r < 4U; ++r) {
                    a.bonus4_out_tb4[base4 + r] = 0.0F;
                }
            }
            if (a.adv_bonus_out_tb != nullptr) {
                a.adv_bonus_out_tb[idx] = 0.0F;
            }
            continue;
        }
        const bool is_term = (a.term_done_tb != nullptr) && (a.term_done_tb[idx] != 0U);
        const bool is_kyoku = (a.kyoku_done_tb != nullptr) && (a.kyoku_done_tb[idx] != 0U);
        apply_kyoku_boundary(
            is_term,
            is_kyoku,
            use_vgrp,
            use_c_inter,
            a.vgrp_keep,
            a.c_inter,
            gae,
            ar
        );
        const Reg4 b = compute_step_style_bonus4(a, base4);
        if (a.bonus4_out_tb4 != nullptr) {
            a.bonus4_out_tb4[base4 + 0U] = b.v0;
            a.bonus4_out_tb4[base4 + 1U] = b.v1;
            a.bonus4_out_tb4[base4 + 2U] = b.v2;
            a.bonus4_out_tb4[base4 + 3U] = b.v3;
        }
        ar.add(b.v0, b.v1, b.v2, b.v3);
        const int act = static_cast<int>(a.actor_seat_tb[idx]) & 3;
        const float trace = ar.get(act) + gl * gae.get(act);
        gae.set(act, trace);
        ar.set(act, 0.0F);
        if (a.adv_bonus_out_tb != nullptr) {
            a.adv_bonus_out_tb[idx] = trace;
        }
        if (a.adv_io_tb != nullptr && (a.hero_mask_tb == nullptr || a.hero_mask_tb[idx] != 0U)) {
            a.adv_io_tb[idx] += trace;
        }
    }
}

// Host helper: scale-invariant FP64 Correlation-Cholesky Ridge (1:1 TPU solve_vr2_ridge_corr).
int solve_corr_ridge_fp64(
    const double* g_mat,
    const double* b_vec,
    double count,
    int dim,
    const Vr3AivatOosRidgeArgs& a,
    double min_cnt,
    double* w_out
) {
    std::fill_n(w_out, dim, 0.0);
    if (!std::isfinite(count) || count < min_cnt) {
        return 0;
    }
    int act[kV74MaxRidgeChannels]{};
    double diag_s[kV74MaxRidgeChannels]{};
    int m = 0;
    const Sz ds = static_cast<Sz>(dim);
    for (int f = 0; f < dim; ++f) {
        const double aff = g_mat[static_cast<Sz>(f) * ds + static_cast<Sz>(f)];
        if (std::isfinite(aff) && aff > 1.0e-12) {
            act[m] = f;
            diag_s[m] = std::sqrt(aff);
            ++m;
        }
    }
    if (m == 0) {
        return 0;
    }
    const Sz ms = static_cast<Sz>(m);
    std::vector<double> r_mat(ms * ms, 0.0);
    std::vector<double> l_mat(ms * ms, 0.0);
    std::vector<double> bn(ms, 0.0);
    const double base_ridge = std::max(a.corr_ridge, 1.0e-9);
    for (int i = 0; i < m; ++i) {
        const Sz fi = static_cast<Sz>(act[i]);
        bn[static_cast<Sz>(i)] = std::isfinite(b_vec[fi]) ? (b_vec[fi] / diag_s[i]) : 0.0;
        for (int j = 0; j < m; ++j) {
            const Sz fj = static_cast<Sz>(act[j]);
            const double aij = g_mat[fi * ds + fj];
            const double aji = g_mat[fj * ds + fi];
            const double sym =
                0.5 * ((std::isfinite(aij) ? aij : 0.0) + (std::isfinite(aji) ? aji : 0.0));
            r_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(j)] =
                (i == j) ? (1.0 + base_ridge) : (sym / (diag_s[i] * diag_s[j]));
        }
    }
    bool chol_ok = false;
    for (int attempt = 0; attempt < 3 && !chol_ok; ++attempt) {
        if (attempt > 0) {
            const double bump = (attempt == 1) ? 1.0e-2 : 1.0e-1;
            for (int i = 0; i < m; ++i) {
                r_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(i)] += bump;
            }
        }
        chol_ok = true;
        for (int i = 0; i < m && chol_ok; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = r_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(j)];
                for (int k = 0; k < j; ++k) {
                    s -= l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(k)] *
                        l_mat[static_cast<Sz>(j) * ms + static_cast<Sz>(k)];
                }
                if (i == j) {
                    if (!(s > 1.0e-15) || !std::isfinite(s)) {
                        chol_ok = false;
                        break;
                    }
                    l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(j)] = std::sqrt(s);
                } else {
                    l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(j)] =
                        s / l_mat[static_cast<Sz>(j) * ms + static_cast<Sz>(j)];
                }
            }
        }
    }
    if (!chol_ok) {
        return 0;
    }
    std::vector<double> z(ms, 0.0);
    std::vector<double> y(ms, 0.0);
    for (int i = 0; i < m; ++i) {
        double s = bn[static_cast<Sz>(i)];
        for (int k = 0; k < i; ++k) {
            s -= l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(k)] * z[static_cast<Sz>(k)];
        }
        z[static_cast<Sz>(i)] = s / l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(i)];
    }
    for (int i = m - 1; i >= 0; --i) {
        double s = z[static_cast<Sz>(i)];
        for (int k = i + 1; k < m; ++k) {
            s -= l_mat[static_cast<Sz>(k) * ms + static_cast<Sz>(i)] * y[static_cast<Sz>(k)];
        }
        y[static_cast<Sz>(i)] = s / l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(i)];
    }
    const double cap = static_cast<double>(a.max_abs_w > 0.0F ? a.max_abs_w : 4.0F);
    for (int i = 0; i < m; ++i) {
        const int col = act[i];
        double wi = y[static_cast<Sz>(i)] / diag_s[i];
        if (!std::isfinite(wi)) {
            wi = 0.0;
        } else if (a.opp_col_begin >= 0 && col >= a.opp_col_begin && col < a.opp_col_end) {
            wi = std::clamp(wi, 0.0, 1.0);
        } else {
            wi = std::clamp(wi, -cap, cap);
        }
        w_out[col] = wi;
    }
    return m;
}

void eval_oos_fold_cov_var(
    const double* w,
    const double* g_k,
    const double* b_k,
    double n_k,
    const double* x_sum_k,
    const double* y_sum_k,
    int dim,
    double& cov_acc,
    double& var_acc
) {
    if (!std::isfinite(n_k) || n_k <= 1.0e-9) {
        return;
    }
    const Sz ds = static_cast<Sz>(dim);
    double w_dot_b = 0.0;
    double w_g_w = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double wi = w[i];
        if (wi == 0.0) {
            continue;
        }
        w_dot_b += wi * b_k[i];
        double rv = 0.0;
        const double* row = g_k + static_cast<Sz>(i) * ds;
        for (int j = 0; j < dim; ++j) {
            rv += row[j] * w[j];
        }
        w_g_w += wi * rv;
    }
    double cov_k = -w_dot_b;
    double var_k = w_g_w;
    if (x_sum_k != nullptr && y_sum_k != nullptr) {
        double wx = 0.0;
        for (int i = 0; i < dim; ++i) {
            wx += w[i] * x_sum_k[i];
        }
        const double mc = wx / n_k;
        const double my = (*y_sum_k) / n_k;
        cov_k -= n_k * my * mc;
        var_k -= n_k * mc * mc;
    }
    if (std::isfinite(cov_k) && std::isfinite(var_k)) {
        cov_acc += cov_k;
        var_acc += std::max(0.0, var_k);
    }
}

void build_sample_fold_grams(
    const Vr3AivatOosRidgeArgs& a,
    int k_folds,
    std::vector<double>& xtx,
    std::vector<double>& xty,
    std::vector<double>& cnt,
    std::vector<double>& x_sum,
    std::vector<double>& y_sum
) {
    const Sz ds = static_cast<Sz>(a.num_channels);
    const Sz cc = ds * ds;
    const Sz ks = static_cast<Sz>(k_folds);
    const Sz ns = static_cast<Sz>(a.num_samples);
    xtx.assign(ks * cc, 0.0);
    xty.assign(ks * ds, 0.0);
    cnt.assign(ks, 0.0);
    x_sum.assign(ks * ds, 0.0);
    y_sum.assign(ks, 0.0);
    for (Sz n = 0U; n < ns; ++n) {
        const double w =
            (a.sample_weights != nullptr) ? static_cast<double>(a.sample_weights[n]) : 1.0;
        const double yv = static_cast<double>(a.samples_y[n]);
        if (!std::isfinite(w) || !(w > 0.0) || !std::isfinite(yv)) {
            continue;
        }
        const float* xrow = a.samples_x + n * ds;
        bool ok = true;
        for (int i = 0; i < a.num_channels; ++i) {
            if (!std::isfinite(xrow[i])) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }
        const Sz f = (n * ks) / ns;
        double* gk = xtx.data() + f * cc;
        double* bk = xty.data() + f * ds;
        double* xsk = x_sum.data() + f * ds;
        cnt[f] += w;
        y_sum[f] += w * yv;
        for (int i = 0; i < a.num_channels; ++i) {
            const double wxi = w * static_cast<double>(xrow[i]);
            xsk[i] += wxi;
            bk[i] += wxi * (-yv);
            double* row = gk + static_cast<Sz>(i) * ds;
            for (int j = 0; j < a.num_channels; ++j) {
                row[j] += wxi * static_cast<double>(xrow[j]);
            }
        }
    }
}

}  // namespace

void launch_v74_vr3_opp_cv_4cat(const Vr3OppCv4CatArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.horizon <= 0 || a.actor_seat_tb == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.games * kV74OppCvCategories + kThreads - 1) / kThreads);
    v74_vr3_opp_cv_4cat_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_vr3_opp_cv_4cat");
}

void launch_v74_draw_cv37_trace(const Vr3DrawCv37TraceArgs& a, cudaStream_t stream) {
    if (a.batch <= 0 || a.d_hat_b37_4 == nullptr || a.obs_tile37_b == nullptr ||
        a.u37_b37 == nullptr || a.draw_seat_b == nullptr || a.draw_valid_b == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v74_draw_cv37_trace_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_draw_cv37_trace");
}

void launch_v74_draw_cv37_loss_bwd(const Vr3DrawCv37LossBwdArgs& a, cudaStream_t stream) {
    if (a.batch <= 0 || a.d_hat_b37_4 == nullptr || a.obs_tile37_b == nullptr ||
        a.u37_b37 == nullptr || a.draw_seat_b == nullptr || a.draw_valid_b == nullptr ||
        a.target_dv4_b4 == nullptr || a.d_d_hat_out == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v74_draw_cv37_loss_bwd_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_draw_cv37_loss_bwd");
}

Vr3AivatOosRidgeResult solve_v74_aivat_oos_ridge_host(const Vr3AivatOosRidgeArgs& a) {
    Vr3AivatOosRidgeResult res{};
    const int dim = a.num_channels;
    if (dim <= 0 || dim > kV74MaxRidgeChannels) {
        return res;
    }
    if (a.w_out != nullptr) {
        std::fill_n(a.w_out, dim, 0.0F);
    }
    if (a.w_raw_out != nullptr) {
        std::fill_n(a.w_raw_out, dim, 0.0F);
    }

    const Sz ds = static_cast<Sz>(dim);
    const Sz cc = ds * ds;
    int k_folds = 0;
    std::vector<double> o_xtx;
    std::vector<double> o_xty;
    std::vector<double> o_cnt;
    std::vector<double> o_xs;
    std::vector<double> o_ys;
    const double* f_xtx = a.fold_xtx;
    const double* f_xty = a.fold_xty;
    const double* f_cnt = a.fold_cnt;
    const double* f_xs = a.fold_x_sum;
    const double* f_ys = a.fold_y_sum;

    if (a.num_samples > 0 && a.samples_x != nullptr && a.samples_y != nullptr) {
        k_folds = std::max(1, std::min(a.num_folds > 0 ? a.num_folds : 4, a.num_samples));
        build_sample_fold_grams(a, k_folds, o_xtx, o_xty, o_cnt, o_xs, o_ys);
        f_xtx = o_xtx.data();
        f_xty = o_xty.data();
        f_cnt = o_cnt.data();
        f_xs = o_xs.data();
        f_ys = o_ys.data();
    } else if (f_xtx != nullptr && f_xty != nullptr && f_cnt != nullptr && a.num_folds >= 1) {
        k_folds = a.num_folds;
    } else {
        return res;
    }

    std::vector<double> g_tot(cc, 0.0);
    std::vector<double> b_tot(ds, 0.0);
    double n_tot = 0.0;
    for (int f = 0; f < k_folds; ++f) {
        const Sz fs = static_cast<Sz>(f);
        if (!std::isfinite(f_cnt[fs]) || f_cnt[fs] < 0.0) {
            continue;
        }
        n_tot += f_cnt[fs];
        for (Sz p = 0U; p < cc; ++p) {
            g_tot[p] += f_xtx[fs * cc + p];
        }
        for (Sz c = 0U; c < ds; ++c) {
            b_tot[c] += f_xty[fs * ds + c];
        }
    }

    std::vector<double> w_full(ds, 0.0);
    const double min_cnt = std::max(a.min_count, 1.0);
    res.active_channels =
        solve_corr_ridge_fp64(g_tot.data(), b_tot.data(), n_tot, dim, a, min_cnt, w_full.data());
    if (a.imag_deal_col >= 0 && a.imag_deal_col < dim && a.init_imag_deal_w != 0.0F) {
        const Sz ic = static_cast<Sz>(a.imag_deal_col);
        if (g_tot[ic * ds + ic] <= 1.0e-12) {
            w_full[ic] = static_cast<double>(a.init_imag_deal_w);
        }
    }

    double cov_oos = 0.0;
    double var_oos = 0.0;
    if (k_folds >= 2) {
        std::vector<double> g_tr(cc, 0.0);
        std::vector<double> b_tr(ds, 0.0);
        std::vector<double> w_fold(ds, 0.0);
        const double ratio = static_cast<double>(k_folds - 1) / static_cast<double>(k_folds);
        const double fold_min = std::max(2.0, min_cnt * ratio);
        for (int f = 0; f < k_folds; ++f) {
            const Sz fs = static_cast<Sz>(f);
            for (Sz p = 0U; p < cc; ++p) {
                g_tr[p] = g_tot[p] - f_xtx[fs * cc + p];
            }
            for (Sz c = 0U; c < ds; ++c) {
                b_tr[c] = b_tot[c] - f_xty[fs * ds + c];
            }
            if (solve_corr_ridge_fp64(
                    g_tr.data(),
                    b_tr.data(),
                    n_tot - f_cnt[fs],
                    dim,
                    a,
                    fold_min,
                    w_fold.data()
                ) > 0) {
                eval_oos_fold_cov_var(
                    w_fold.data(),
                    f_xtx + fs * cc,
                    f_xty + fs * ds,
                    f_cnt[fs],
                    (f_xs != nullptr) ? (f_xs + fs * ds) : nullptr,
                    (f_ys != nullptr) ? (f_ys + fs) : nullptr,
                    dim,
                    cov_oos,
                    var_oos
                );
            }
        }
        const bool ok_oos = var_oos > 1.0e-12 && std::isfinite(cov_oos) && std::isfinite(var_oos);
        res.gamma_oos =
            ok_oos ? static_cast<float>(std::clamp(-cov_oos / (var_oos + 1.0e-8), 0.0, 1.0)) : 0.0F;
    } else if (a.w_lag_prev != nullptr) {
        std::vector<double> w_prev(ds, 0.0);
        for (int c = 0; c < dim; ++c) {
            w_prev[static_cast<Sz>(c)] =
                std::isfinite(a.w_lag_prev[c]) ? static_cast<double>(a.w_lag_prev[c]) : 0.0;
        }
        eval_oos_fold_cov_var(
            w_prev.data(),
            f_xtx,
            f_xty,
            f_cnt[0],
            f_xs,
            f_ys,
            dim,
            cov_oos,
            var_oos
        );
        const bool ok_oos = var_oos > 1.0e-12 && std::isfinite(cov_oos) && std::isfinite(var_oos);
        res.gamma_oos =
            ok_oos ? static_cast<float>(std::clamp(-cov_oos / (var_oos + 1.0e-8), 0.0, 1.0)) : 0.0F;
    } else {
        res.gamma_oos = (res.active_channels > 0) ? 1.0F : 0.0F;
    }
    res.cov_oos = cov_oos;
    res.var_oos = var_oos;

    const double scale = a.apply_shrinkage ? static_cast<double>(res.gamma_oos) : 1.0;
    double l2_sq = 0.0;
    for (int c = 0; c < dim; ++c) {
        const double raw_w = w_full[static_cast<Sz>(c)];
        const double out_w = scale * raw_w;
        if (a.w_raw_out != nullptr) {
            a.w_raw_out[c] = static_cast<float>(raw_w);
        }
        if (a.w_out != nullptr) {
            a.w_out[c] = static_cast<float>(out_w);
        }
        l2_sq += out_w * out_w;
    }
    res.w_l2 = static_cast<float>(std::sqrt(l2_sq));
    return res;
}

D3OorasuArchive v74_d3_archive_alloc(int capacity, bool with_prof_id4) {
    D3OorasuArchive ar{};
    if (capacity <= 0) {
        return ar;
    }
    ar.capacity = capacity;
    ck_v74(cudaMalloc(&ar.d_states, static_cast<Sz>(capacity) * sizeof(mahcu::State)), "d3 states");
    ck_v74(cudaMalloc(&ar.d_write_cursor, sizeof(U32)), "d3 write_cursor");
    ck_v74(cudaMalloc(&ar.d_total_replayed, sizeof(U32)), "d3 total_replayed");
    ck_v74(cudaMemset(ar.d_write_cursor, 0, sizeof(U32)), "d3 zero cursor");
    ck_v74(cudaMemset(ar.d_total_replayed, 0, sizeof(U32)), "d3 zero replayed");
    if (with_prof_id4) {
        const Sz bytes = static_cast<Sz>(capacity) * 4U * sizeof(std::int32_t);
        ck_v74(cudaMalloc(&ar.d_prof_id4_opt, bytes), "d3 prof_id4");
        ck_v74(cudaMemset(ar.d_prof_id4_opt, 0, bytes), "d3 zero prof_id4");
    }
    return ar;
}

void v74_d3_archive_free(D3OorasuArchive& archive) {
    if (archive.d_states != nullptr) {
        (void)cudaFree(archive.d_states);
    }
    if (archive.d_prof_id4_opt != nullptr) {
        (void)cudaFree(archive.d_prof_id4_opt);
    }
    if (archive.d_write_cursor != nullptr) {
        (void)cudaFree(archive.d_write_cursor);
    }
    if (archive.d_total_replayed != nullptr) {
        (void)cudaFree(archive.d_total_replayed);
    }
    archive = D3OorasuArchive{};
}

void v74_d3_archive_clear_async(const D3OorasuArchive& archive, cudaStream_t stream) {
    if (archive.d_write_cursor != nullptr) {
        ck_v74(cudaMemsetAsync(archive.d_write_cursor, 0, sizeof(U32), stream), "d3 clear cursor");
    }
    if (archive.d_total_replayed != nullptr) {
        ck_v74(
            cudaMemsetAsync(archive.d_total_replayed, 0, sizeof(U32), stream),
            "d3 clear replayed"
        );
    }
}

void launch_v74_d3_capture_s34(const D3CaptureS34Args& a, cudaStream_t stream) {
    if (a.games <= 0 || a.live_states == nullptr || a.archive.capacity <= 0 ||
        a.archive.d_states == nullptr || a.archive.d_write_cursor == nullptr) {
        return;
    }
    // Chunk by archive capacity so slot indices within any single launch are strictly disjoint.
    for (int off = 0; off < a.games; off += a.archive.capacity) {
        const int chunk = std::min(a.archive.capacity, a.games - off);
        const unsigned int blks =
            static_cast<unsigned int>((chunk + kWarpsPerBlk - 1) / kWarpsPerBlk);
        v74_d3_capture_s34_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(
            a,
            off,
            chunk
        );
        ck_v74(cudaGetLastError(), "v74_d3_capture_s34");
    }
}

void launch_v74_d3_reset_finished_lanes(const D3ResetFinishedLanesArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.live_states == nullptr || a.archive.capacity <= 0 ||
        a.archive.d_states == nullptr || a.archive.d_write_cursor == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.games + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v74_d3_reset_finished_lanes_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(
        a
    );
    ck_v74(cudaGetLastError(), "v74_d3_reset_finished_lanes");
}

void launch_v74_multi_util_payoffs(const A4MultiUtilPayoffArgs& a, cudaStream_t stream) {
    if (a.games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.games + 255) / 256);
    v74_multi_util_payoffs_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_multi_util_payoffs");
}

void launch_v74_style_shaping_bonus(const StyleShapingBonusArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.horizon <= 0) {
        return;
    }
    if (a.actor_seat_tb == nullptr) {
        if (a.bonus4_out_tb4 == nullptr) {
            return;
        }
        const unsigned int blks = static_cast<unsigned int>((a.horizon * a.games + 255) / 256);
        v74_style_shaping_step_kernel<<<blks, 256U, 0U, stream>>>(a);
        ck_v74(cudaGetLastError(), "v74_style_shaping_step");
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.games + kThreads - 1) / kThreads);
    v74_style_shaping_trace_kernel<<<blks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_v74(cudaGetLastError(), "v74_style_shaping_trace");
}

}  // namespace hydra3::v72
