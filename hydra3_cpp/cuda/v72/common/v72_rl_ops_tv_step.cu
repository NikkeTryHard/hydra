#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"
#include "v72_rl_ops_detail.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

// 1 warp (32 lanes) per game lane g (4 warps/CTA, STACK: 0).
// Lock-free flat-pool horizon-independent Bernoulli capture:
//   - Held-out calibration lanes ((g&7)==0): constant p_calib (VIF=1.00x, 0% length bias).
//   - Training lanes ((g&7)!=0): constant c_tv if uniform_train, else p_t = min(1.0, c_tv * w_t).
__global__ void __launch_bounds__(128, 4) v72_tv_capture_step_kernel(
    RlTvCaptureArgs a,
    RlTvV73CaptureExt ext
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games || a.pend_cap <= 0) {
        return;
    }

    const bool heldout_lane = rl_tv_is_heldout_lane(g, a.games);
    int slot_id = -1;
    std::uint8_t seat_v = 0U;
    int ch_v = 0;
    U32 off_v = 0U;

    if (lane == 0) {
        const mahcu::LaneRolloutMeta& mp = a.meta_pre_b[g];
        const bool is_hero = (a.hero_mask_b == nullptr) || (a.hero_mask_b[g] != 0U);
        const int lc = static_cast<int>(a.lc_b[g]);
        const int ch = static_cast<int>(a.chosen_idx_b[g]);
        if (is_hero && mp.done == 0U && lc >= 2 && ch >= 0 && ch < lc) {
            seat_v = static_cast<std::uint8_t>(mp.current_player & 3);
            ch_v = ch;
            off_v = a.offsets_b[g];

            float p_cap = 0.0F;
            if (heldout_lane) {
                p_cap = fminf(1.0F, fmaxf(0.0F, a.p_calib));
            } else if (a.uniform_train) {
                p_cap = fminf(1.0F, fmaxf(0.0F, a.c_tv));
            } else {
                const int hero = static_cast<int>(seat_v);
                const std::uint8_t cw = (a.cat_win_b != nullptr) ? a.cat_win_b[g] : 0U;
                const int cat = static_cast<int>(cw & 3U);
                const bool win_legal = (cw & 0x80U) != 0U;
                float w = 1.0F;
                if (!win_legal) {
                    if (cat == 1) {
                        w += 7.0F;
                    } else if (cat == 2) {
                        w += 5.0F;
                    }
                    const std::uint8_t opp_m =
                        static_cast<std::uint8_t>(0xFU & ~(1U << static_cast<unsigned>(hero)));
                    const bool opp_riichi = (mp.riichi_mask & opp_m) != 0U;
                    const bool opp_open2 = ((mp.open_meld_mask >> 4U) & opp_m) != 0U;
                    if (opp_riichi || opp_open2) {
                        w += 5.0F;
                    }
                    if (mp.round >= 6) {
                        w += 5.0F;
                    } else if (mp.round >= 4) {
                        const std::int32_t hs = mp.scores[hero];
                        std::int32_t min_gap = 100000;
                        for (int p = 0; p < 4; ++p) {
                            if (p != hero) {
                                const std::int32_t gap = (hs >= mp.scores[p]) ? (hs - mp.scores[p])
                                                                              : (mp.scores[p] - hs);
                                if (gap < min_gap) {
                                    min_gap = gap;
                                }
                            }
                        }
                        if (min_gap <= 40) {
                            w += 3.0F;
                        }
                    }
                    // Strictly public-state priority capped at w_t <= 8 (eliminates top_pi!=top_q
                    // Q_priv Winner's Curse selection bias and pending pool overflow).
                    w = fminf(w, 8.0F);
                }
                p_cap = fminf(1.0F, fmaxf(0.0F, a.c_tv * w));
            }

            const float u = philox_uniform_open(
                0U,
                static_cast<U32>(g),
                a.rng_step,
                a.rng_stream_id,
                a.rng_seed
            );
            if (u < p_cap) {
                // Non-underflowing atomicCAS pop from lock-free pool stack (capture-only phase).
                // Physically split held-out calib_free_stack prevents training overflow from
                // starving held-out ((g&7)==0) calibration captures.
                const bool split_pool =
                    (a.calib_free_stack != nullptr && a.d_calib_free_top != nullptr &&
                     a.calib_pend_cap > 0 && a.calib_pend_cap < a.pend_cap);
                int* const stack_ptr =
                    (heldout_lane && split_pool) ? a.calib_free_stack : a.free_stack;
                int* const top_ptr =
                    (heldout_lane && split_pool) ? a.d_calib_free_top : a.d_free_top;
                int cur_top = *top_ptr;
                while (cur_top > 0) {
                    const int prev = atomicCAS(top_ptr, cur_top, cur_top - 1);
                    if (prev == cur_top) {
                        slot_id = stack_ptr[cur_top - 1];
                        break;
                    }
                    cur_top = prev;
                }
                if (slot_id < 0 && a.d_pend_overflow != nullptr) {
                    atomicAdd(a.d_pend_overflow, 1U);
                }
            }
        }
    }

    slot_id = __shfl_sync(kFullMask, slot_id, 0);
    if (slot_id < 0 || slot_id >= a.pend_cap) {
        return;
    }
    const U32 off_b = __shfl_sync(kFullMask, off_v, 0);
    const int ch_b = __shfl_sync(kFullMask, ch_v, 0);
    const Sz su = static_cast<Sz>(slot_id);

    constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
    constexpr int kPrivU32 = kV72PrivWireFloats / 2;
    const U32* src_tp =
        reinterpret_cast<const U32*>(a.tok_priv_b + static_cast<Sz>(g) * kPrivFloats);
    U32* dst_tp = reinterpret_cast<U32*>(a.pend_tok_priv + su * kPrivFloats);
    for (int idx = lane; idx < kPrivU32; idx += 32) {
        dst_tp[idx] = src_tp[idx];
    }
    if (ext.tok_ext_b != nullptr && ext.pend_tok_ext != nullptr) {
        constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
        constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
        const U32* src_te =
            reinterpret_cast<const U32*>(ext.tok_ext_b + static_cast<Sz>(g) * kExtFloats);
        U32* dst_te = reinterpret_cast<U32*>(ext.pend_tok_ext + su * kExtFloats);
        for (int idx = lane; idx < kExtU32; idx += 32) {
            dst_te[idx] = src_te[idx];
        }
    }
    if (a.events_b != nullptr && a.pend_events != nullptr) {
        const int max_ev = (ext.max_events > 0) ? ext.max_events : kV72MaxEvents;
        const Sz ev_s = static_cast<Sz>(max_ev);
        const U32* src_ev = a.events_b + static_cast<Sz>(g) * ev_s;
        U32* dst_ev = a.pend_events + su * ev_s;
        for (int idx = lane; idx < max_ev; idx += 32) {
            dst_ev[idx] = src_ev[idx];
        }
    }
    if (lane < 16) {
        const Sz src_d = (static_cast<Sz>(off_b) + static_cast<Sz>(ch_b)) * 16U;
        a.pend_desc16[su * 16U + static_cast<Sz>(lane)] =
            a.desc_compact_c[src_d + static_cast<Sz>(lane)];
        if (ext.cand_feat_c != nullptr && ext.pend_cand_feat16 != nullptr) {
            ext.pend_cand_feat16[su * 16U + static_cast<Sz>(lane)] =
                ext.cand_feat_c[src_d + static_cast<Sz>(lane)];
        }
    }
    if (lane == 0) {
        if (a.event_lens_b != nullptr && a.pend_event_lens != nullptr) {
            a.pend_event_lens[su] = a.event_lens_b[g];
        }
        a.pend_seat[su] = seat_v;
        if (a.pend_lambda != nullptr) {
            a.pend_lambda[su] =
                (a.lane_lambda_b != nullptr) ? a.lane_lambda_b[g] : a.default_lambda;
        }
        a.pend_next[su] = a.pend_head[g];
        a.pend_head[g] = slot_id;
    }
}

// 1 warp (32 lanes) per game lane g (4 warps/CTA, STACK: 0).
// On hanchan completion, drains lane g's pending linked list into physically split train_ring
// ((g&7)!=0) or calib_ring ((g&7)==0) and returns every slot to free_stack.
__global__ void __launch_bounds__(128, 4) v72_tv_commit_completed_kernel(
    RlTvCommitArgs a,
    RlTvV73CommitExt ext
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games || a.pend_cap <= 0 || a.ring_cap <= 0) {
        return;
    }
    if (a.term_done_b[g] == 0U) {
        return;
    }
    const bool heldout_lane = rl_tv_is_heldout_lane(g, a.games);
    std::uint16_t* dst_tok = heldout_lane ? a.calib_tok_priv : a.ring_tok_priv;
    std::uint16_t* dst_te_arr = heldout_lane ? ext.calib_tok_ext : ext.ring_tok_ext;
    U32* dst_ev_arr = heldout_lane ? a.calib_events : a.ring_events;
    std::int32_t* dst_evl_arr = heldout_lane ? a.calib_event_lens : a.ring_event_lens;
    std::int8_t* dst_desc_arr = heldout_lane ? a.calib_desc16 : a.ring_desc16;
    std::uint16_t* dst_cf_arr = heldout_lane ? ext.calib_cand_feat16 : ext.ring_cand_feat16;
    std::uint8_t* dst_rk4_arr = heldout_lane ? a.calib_rank4_rel : a.ring_rank4_rel;
    float* dst_u_arr = heldout_lane ? a.calib_hero_u : a.ring_hero_u;
    float* dst_lam_arr = heldout_lane ? a.calib_lambda : a.ring_lambda;
    U32* dst_cursor = heldout_lane ? a.calib_write_cursor : a.ring_write_cursor;
    const int dst_cap = heldout_lane ? a.calib_cap : a.ring_cap;

    const std::uint8_t* rk_abs = a.term_rank4_abs_b + static_cast<Sz>(g) * 4U;
    int r0 = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
    int cur_slot = -1;
    if (lane == 0) {
        r0 = static_cast<int>(rk_abs[0]);
        r1 = static_cast<int>(rk_abs[1]);
        r2 = static_cast<int>(rk_abs[2]);
        r3 = static_cast<int>(rk_abs[3]);
        cur_slot = a.pend_head[g];
        a.pend_head[g] = -1;
    }
    cur_slot = __shfl_sync(kFullMask, cur_slot, 0);
    const auto rank_of = [&](int p) noexcept -> int {
        return (p == 0) ? r0 : ((p == 1) ? r1 : ((p == 2) ? r2 : r3));
    };

    while (cur_slot >= 0 && cur_slot < a.pend_cap) {
        const Sz su = static_cast<Sz>(cur_slot);
        int next_slot = -1;
        int dst_i = -1;
        if (lane == 0) {
            next_slot = a.pend_next[su];
            a.pend_next[su] = -1;
            if (dst_tok != nullptr && dst_cursor != nullptr && dst_cap > 0) {
                const U32 cur = atomicAdd(dst_cursor, 1U);
                if (a.gen_verified_cnt != nullptr) {
                    atomicAdd(a.gen_verified_cnt, 1U);
                }
                dst_i = static_cast<int>(cur % static_cast<U32>(dst_cap));
            }
        }
        next_slot = __shfl_sync(kFullMask, next_slot, 0);
        dst_i = __shfl_sync(kFullMask, dst_i, 0);

        if (dst_i >= 0) {
            const Sz du = static_cast<Sz>(dst_i);
            constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
            constexpr int kPrivU32 = kV72PrivWireFloats / 2;
            const U32* src_tp = reinterpret_cast<const U32*>(a.pend_tok_priv + su * kPrivFloats);
            U32* dst_tp = reinterpret_cast<U32*>(dst_tok + du * kPrivFloats);
            for (int idx = lane; idx < kPrivU32; idx += 32) {
                dst_tp[idx] = src_tp[idx];
            }
            if (ext.pend_tok_ext != nullptr && dst_te_arr != nullptr) {
                constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
                constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
                const U32* src_te =
                    reinterpret_cast<const U32*>(ext.pend_tok_ext + su * kExtFloats);
                U32* dst_te = reinterpret_cast<U32*>(dst_te_arr + du * kExtFloats);
                for (int idx = lane; idx < kExtU32; idx += 32) {
                    dst_te[idx] = src_te[idx];
                }
            }
            if (a.pend_events != nullptr && dst_ev_arr != nullptr) {
                const int max_ev = (ext.max_events > 0) ? ext.max_events : kV72MaxEvents;
                const Sz ev_s = static_cast<Sz>(max_ev);
                const U32* src_ev = a.pend_events + su * ev_s;
                U32* dst_ev = dst_ev_arr + du * ev_s;
                for (int idx = lane; idx < max_ev; idx += 32) {
                    dst_ev[idx] = src_ev[idx];
                }
            }
            if (lane < 16) {
                dst_desc_arr[du * 16U + static_cast<Sz>(lane)] =
                    a.pend_desc16[su * 16U + static_cast<Sz>(lane)];
                if (ext.pend_cand_feat16 != nullptr && dst_cf_arr != nullptr) {
                    dst_cf_arr[du * 16U + static_cast<Sz>(lane)] =
                        ext.pend_cand_feat16[su * 16U + static_cast<Sz>(lane)];
                }
            }
            if (lane == 0) {
                if (a.pend_event_lens != nullptr && dst_evl_arr != nullptr) {
                    dst_evl_arr[du] = a.pend_event_lens[su];
                }
                const bool use_slot_lam = a.has_multi_lambda && (a.pend_lambda != nullptr);
                const float lam = use_slot_lam ? a.pend_lambda[su] : a.uma_lambda;
                const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, use_slot_lam);
                const int seat = static_cast<int>(a.pend_seat[su]) & 3;
                const int hrk = rank_of(seat);
                dst_u_arr[du] = rl_payoff_at(pv, hrk);
                if (dst_lam_arr != nullptr) {
                    dst_lam_arr[du] = lam;
                }
                for (int rel = 0; rel < 4; ++rel) {
                    dst_rk4_arr[du * 4U + static_cast<Sz>(rel)] =
                        static_cast<std::uint8_t>(rank_of((seat + rel) & 3));
                }
            }
        }
        __syncwarp(kFullMask);
        if (lane == 0) {
            const bool split_pool =
                (a.calib_free_stack != nullptr && a.d_calib_free_top != nullptr &&
                 a.calib_pend_cap > 0 && a.calib_pend_cap < a.pend_cap);
            int* const stack_ptr = (heldout_lane && split_pool) ? a.calib_free_stack : a.free_stack;
            int* const top_ptr = (heldout_lane && split_pool) ? a.d_calib_free_top : a.d_free_top;
            const int stack_cap = split_pool
                ? (heldout_lane ? a.calib_pend_cap : (a.pend_cap - a.calib_pend_cap))
                : a.pend_cap;
            const int pos = atomicAdd(top_ptr, 1);
            if (pos >= 0 && pos < stack_cap) {
                stack_ptr[pos] = cur_slot;
            }
        }
        cur_slot = next_slot;
    }
}

// 1 warp (32 lanes) per output minibatch sample i < batch_tv (4 warps/CTA, STACK: 0).
// Direct O(1) uniform draw from physically split ring (zero rejection loop, 0.00% leakage).
__global__ void __launch_bounds__(128, 4) v72_tv_gather_minibatch_kernel(
    RlTvGatherArgs a,
    RlTvV73GatherExt ext
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int i = static_cast<int>(blockIdx.x) * 4 + warp;
    if (i >= a.batch_tv || a.filled_verified <= 0 || a.ring_cap <= 0) {
        return;
    }
    int src_i = 0;
    if (lane == 0) {
        const U32 lim =
            static_cast<U32>((a.filled_verified < a.ring_cap) ? a.filled_verified : a.ring_cap);
        const U32 r = philox_u32(0U, static_cast<U32>(i), a.rng_step, a.rng_stream_id, a.rng_seed);
        src_i = static_cast<int>(r % lim);
    }
    src_i = __shfl_sync(kFullMask, src_i, 0);
    const Sz su = static_cast<Sz>(src_i);
    const Sz du = static_cast<Sz>(i);

    constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
    constexpr int kPrivU32 = kV72PrivWireFloats / 2;
    const U32* src_tp = reinterpret_cast<const U32*>(a.ring_tok_priv + su * kPrivFloats);
    U32* dst_tp = reinterpret_cast<U32*>(a.out_tok_priv + du * kPrivFloats);
    for (int idx = lane; idx < kPrivU32; idx += 32) {
        dst_tp[idx] = src_tp[idx];
    }
    if (ext.ring_tok_ext != nullptr && ext.out_tok_ext != nullptr) {
        constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
        constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
        const U32* src_te = reinterpret_cast<const U32*>(ext.ring_tok_ext + su * kExtFloats);
        U32* dst_te = reinterpret_cast<U32*>(ext.out_tok_ext + du * kExtFloats);
        for (int idx = lane; idx < kExtU32; idx += 32) {
            dst_te[idx] = src_te[idx];
        }
    }
    if (a.ring_events != nullptr && a.out_events != nullptr) {
        const int max_ev = (ext.max_events > 0) ? ext.max_events : kV72MaxEvents;
        const Sz ev_s = static_cast<Sz>(max_ev);
        const U32* src_ev = a.ring_events + su * ev_s;
        U32* dst_ev = a.out_events + du * ev_s;
        for (int idx = lane; idx < max_ev; idx += 32) {
            dst_ev[idx] = src_ev[idx];
        }
    }
    if (lane < 16) {
        a.out_desc16[du * 16U + static_cast<Sz>(lane)] =
            a.ring_desc16[su * 16U + static_cast<Sz>(lane)];
        if (ext.ring_cand_feat16 != nullptr && ext.out_cand_feat16 != nullptr) {
            ext.out_cand_feat16[du * 16U + static_cast<Sz>(lane)] =
                ext.ring_cand_feat16[su * 16U + static_cast<Sz>(lane)];
        }
    }
    if (lane == 0) {
        if (a.ring_event_lens != nullptr && a.out_event_lens != nullptr) {
            a.out_event_lens[du] = a.ring_event_lens[su];
        }
        a.out_offsets[du] = static_cast<U32>(i);
        a.out_lc[du] = 1U;
        a.out_q_tgt[du] = a.ring_hero_u[su];
        a.out_q_mask[du] = 1.0F;
        if (a.out_lambda != nullptr) {
            a.out_lambda[du] = (a.ring_lambda != nullptr) ? a.ring_lambda[su] : a.default_lambda;
        }
        const std::uint8_t hrk = a.ring_rank4_rel[su * 4U];
        for (int rel = 0; rel < 4; ++rel) {
            a.out_rank4_hard[du * 4U + static_cast<Sz>(rel)] =
                a.ring_rank4_rel[su * 4U + static_cast<Sz>(rel)];
        }
        if (a.out_q_rk4_soft != nullptr) {
            for (int r = 0; r < 4; ++r) {
                a.out_q_rk4_soft[du * 4U + static_cast<Sz>(r)] =
                    (static_cast<int>(hrk) == r) ? 1.0F : 0.0F;
            }
        }
        if (a.out_q_rk4_opp_soft != nullptr) {
            for (int opp = 0; opp < 3; ++opp) {
                const std::uint8_t ork = a.ring_rank4_rel[su * 4U + static_cast<Sz>(1 + opp)];
                for (int r = 0; r < 4; ++r) {
                    a.out_q_rk4_opp_soft[du * 12U + static_cast<Sz>(opp * 4 + r)] =
                        (static_cast<int>(ork) == r) ? 1.0F : 0.0F;
                }
            }
        }
    }
}

// Pass B3: 1-thread stack-top decrement after pop-only Pass B2 (STACK: 0).
__global__ void __launch_bounds__(32, 1) v72_tv_finalize_save_top_kernel(
    RlTvBatchedConfig cfg,
    RlTvBatchedViews v
) {
    if (blockIdx.x != 0U || threadIdx.x != 0U) {
        return;
    }
    const bool split_pool =
        (v.calib_free_stack != nullptr && v.d_calib_free_top != nullptr && cfg.calib_pend_cap > 0 &&
         cfg.calib_pend_cap < cfg.pend_cap);
    if (v.d_free_top != nullptr) {
        const int train_cap = split_pool ? (cfg.pend_cap - cfg.calib_pend_cap) : cfg.pend_cap;
        const int raw_top = *v.d_free_top;
        const int base_top = (raw_top < train_cap) ? raw_top : train_cap;
        const U32 popped = v.d_job_counts[2];
        *v.d_free_top = (base_top > 0 && popped < static_cast<U32>(base_top))
            ? (base_top - static_cast<int>(popped))
            : 0;
    }
    if (split_pool && v.d_calib_free_top != nullptr) {
        const int raw_top = *v.d_calib_free_top;
        const int base_top = (raw_top < cfg.calib_pend_cap) ? raw_top : cfg.calib_pend_cap;
        const U32 popped = v.d_job_counts[3];
        *v.d_calib_free_top = (base_top > 0 && popped < static_cast<U32>(base_top))
            ? (base_top - static_cast<int>(popped))
            : 0;
    }
}

}  // namespace hydra3::v72
