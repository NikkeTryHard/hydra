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

// Pass A: 1 thread per lane g scans t=0..T-1 in registers + coalesced [T, B] staging scratch
// (zero local arrays -> STACK: 0). Emits disjoint commit_jobs (pend->ring + direct rb->ring)
// and surviving save_jobs (rb->pend) with zero free_stack mutation during Pass A.
__global__ void __launch_bounds__(128, 4) v72_tv_plan_batched_kernel(
    RlTvBatchedConfig cfg,
    RlTvBatchedViews v
) {
    const int g = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games || cfg.horizon <= 0 || cfg.pend_cap <= 0) {
        return;
    }

    const bool heldout_lane = rl_tv_is_heldout_lane(g, cfg.games);
    const std::uint8_t dst_is_calib_u8 = heldout_lane ? 1U : 0U;
    const int dst_cap = heldout_lane ? cfg.calib_cap : cfg.ring_cap;
    std::uint16_t* const dst_tok = heldout_lane ? v.calib_tok_priv : v.ring_tok_priv;
    U32* const dst_cursor = heldout_lane ? v.calib_write_cursor : v.ring_write_cursor;
    const bool ring_writable = (dst_tok != nullptr && dst_cursor != nullptr && dst_cap > 0);
    const bool can_capture =
        (v.meta_pre_tb != nullptr && v.lc_tb != nullptr && v.chosen_idx_tb != nullptr &&
         v.offsets_tb != nullptr);
    const bool can_commit = (v.term_done_tb != nullptr && v.term_rank4_abs_tb != nullptr);

    const Sz bu = static_cast<Sz>(cfg.games);
    const Sz gu = static_cast<Sz>(g);
    const Sz ccu = static_cast<Sz>(cfg.cap_cands);

    const int orig_old_head = (v.pend_head != nullptr) ? v.pend_head[g] : -1;
    int old_head = orig_old_head;
    int rb_cnt = 0;

    for (int t = 0; t < cfg.horizon; ++t) {
        const Sz tu = static_cast<Sz>(t);
        const Sz rb_idx = tu * bu + gu;
        if (v.valid_step_tb != nullptr && v.valid_step_tb[rb_idx] == 0U) {
            continue;
        }

        if (can_capture) {
            const mahcu::LaneRolloutMeta& mp = v.meta_pre_tb[rb_idx];
            const bool is_hero = (v.hero_mask_tb == nullptr) || (v.hero_mask_tb[rb_idx] != 0U);
            const int lc = static_cast<int>(v.lc_tb[rb_idx]);
            const int ch = static_cast<int>(v.chosen_idx_tb[rb_idx]);
            if (is_hero && mp.done == 0U && lc >= 2 && ch >= 0 && ch < lc) {
                const std::uint8_t seat_v = static_cast<std::uint8_t>(mp.current_player & 3);
                float p_cap = 0.0F;
                if (heldout_lane) {
                    p_cap = fminf(1.0F, fmaxf(0.0F, cfg.p_calib));
                } else if (cfg.uniform_train) {
                    p_cap = fminf(1.0F, fmaxf(0.0F, cfg.c_tv));
                } else {
                    const int hero = static_cast<int>(seat_v);
                    const std::uint8_t cw = (v.cat_win_tb != nullptr) ? v.cat_win_tb[rb_idx] : 0U;
                    const int cat = static_cast<int>(cw & 3U);
                    const bool win_legal = (cw & 0x80U) != 0U;
                    float w = 1.0F;
                    if (!win_legal) {
                        if (cat == 1) {
                            w += 7.0F;
                        } else if (cat == 2) {
                            w += 5.0F;
                        }
                        const std::uint8_t opp_m = static_cast<std::uint8_t>(
                            0xFU & ~(1U << static_cast<unsigned int>(hero))
                        );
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
                                    const std::int32_t gap = (hs >= mp.scores[p])
                                        ? (hs - mp.scores[p])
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
                        w = fminf(w, 8.0F);
                    }
                    p_cap = fminf(1.0F, fmaxf(0.0F, cfg.c_tv * w));
                }

                const float u = philox_uniform_open(
                    0U,
                    static_cast<U32>(g),
                    cfg.rng_step_base + static_cast<U64>(t),
                    cfg.rng_stream_id,
                    cfg.rng_seed
                );
                if (u < p_cap && rb_cnt < cfg.horizon) {
                    v.stage_t_seat[static_cast<Sz>(rb_cnt) * bu + gu] =
                        (static_cast<U32>(t) << 2U) | static_cast<U32>(seat_v & 3U);
                    ++rb_cnt;
                }
            }
        }

        if (can_commit && v.term_done_tb[rb_idx] != 0U) {
            int old_cnt = 0;
            if (v.pend_next != nullptr) {
                for (int cur = old_head; cur >= 0 && cur < cfg.pend_cap && old_cnt < cfg.pend_cap;
                     cur = v.pend_next[static_cast<Sz>(cur)]) {
                    ++old_cnt;
                }
            }
            const int total_cnt = old_cnt + rb_cnt;
            if (total_cnt > 0) {
                const std::uint8_t* const rk_abs = v.term_rank4_abs_tb + rb_idx * 4U;
                const int r0 = static_cast<int>(rk_abs[0]);
                const int r1 = static_cast<int>(rk_abs[1]);
                const int r2 = static_cast<int>(rk_abs[2]);
                const int r3 = static_cast<int>(rk_abs[3]);
                const auto rank_of = [&](int p) noexcept -> int {
                    return (p == 0) ? r0 : ((p == 1) ? r1 : ((p == 2) ? r2 : r3));
                };

                const U32 cnt_u = static_cast<U32>(total_cnt);
                U32 ring_base = 0U;
                if (ring_writable) {
                    ring_base = atomicAdd(dst_cursor, cnt_u);
                    if (v.gen_verified_cnt != nullptr) {
                        atomicAdd(v.gen_verified_cnt, cnt_u);
                    }
                }
                const U32 job_base = atomicAdd(&v.d_job_counts[0], cnt_u);
                const U32 max_cj = static_cast<U32>(cfg.max_commit_jobs);
                U32 emitted = 0U;

                int cur = old_head;
                for (int oi = 0; oi < old_cnt && cur >= 0 && cur < cfg.pend_cap; ++oi) {
                    const Sz su = static_cast<Sz>(cur);
                    const int next_slot = v.pend_next[su];
                    const U32 j_idx = job_base + emitted;
                    if (j_idx < max_cj) {
                        const bool use_slot_lam =
                            cfg.has_multi_lambda && (v.pend_lambda != nullptr);
                        const float lam = use_slot_lam ? v.pend_lambda[su] : cfg.uma_lambda;
                        const V72PayoffVec pv =
                            rl_payoff_vec_dev(cfg.utility_mode, lam, use_slot_lam);
                        const int seat =
                            (v.pend_seat != nullptr) ? (static_cast<int>(v.pend_seat[su]) & 3) : 0;
                        const int hrk = rank_of(seat);
                        const U32 rk4_p = static_cast<U32>(hrk & 0xFF) |
                            (static_cast<U32>(rank_of((seat + 1) & 3) & 0xFF) << 8U) |
                            (static_cast<U32>(rank_of((seat + 2) & 3) & 0xFF) << 16U) |
                            (static_cast<U32>(rank_of((seat + 3) & 3) & 0xFF) << 24U);
                        RlTvCommitJob& dst = v.commit_jobs[j_idx];
                        dst.src_idx = static_cast<U32>(cur);
                        dst.dst_pos = ring_base + emitted;
                        dst.cand_src_idx = 0U;
                        dst.rk4_packed = rk4_p;
                        dst.hero_u = rl_payoff_at(pv, hrk);
                        dst.lambda_val = lam;
                        dst.src_is_rb = 0U;
                        dst.dst_is_calib = dst_is_calib_u8;
                        dst.skip_ring_write = ring_writable ? 0U : 1U;
                        dst.pad0 = 0U;
                        dst.pad1 = 0U;
                    }
                    ++emitted;
                    cur = next_slot;
                }
                old_head = -1;

                const bool use_rb_lam = cfg.has_multi_lambda &&
                    (v.lane_lambda_b != nullptr || v.pend_lambda != nullptr);
                const float rb_lam = use_rb_lam
                    ? ((v.lane_lambda_b != nullptr) ? v.lane_lambda_b[g] : cfg.default_lambda)
                    : cfg.uma_lambda;
                const V72PayoffVec pv_rb = rl_payoff_vec_dev(cfg.utility_mode, rb_lam, use_rb_lam);
                for (int k = 0; k < rb_cnt; ++k) {
                    const U32 packed = v.stage_t_seat[static_cast<Sz>(k) * bu + gu];
                    const U32 cap_t = packed >> 2U;
                    const int rb_seat = static_cast<int>(packed & 3U);
                    const Sz cap_rb_idx = static_cast<Sz>(cap_t) * bu + gu;
                    const U32 cand_idx = static_cast<U32>(
                        static_cast<Sz>(cap_t) * ccu + static_cast<Sz>(v.offsets_tb[cap_rb_idx]) +
                        static_cast<Sz>(v.chosen_idx_tb[cap_rb_idx])
                    );
                    const U32 j_idx = job_base + emitted;
                    if (j_idx < max_cj) {
                        const int rb_hrk = rank_of(rb_seat);
                        const U32 rb_rk4_p = static_cast<U32>(rb_hrk & 0xFF) |
                            (static_cast<U32>(rank_of((rb_seat + 1) & 3) & 0xFF) << 8U) |
                            (static_cast<U32>(rank_of((rb_seat + 2) & 3) & 0xFF) << 16U) |
                            (static_cast<U32>(rank_of((rb_seat + 3) & 3) & 0xFF) << 24U);
                        RlTvCommitJob& rb_dst = v.commit_jobs[j_idx];
                        rb_dst.src_idx = static_cast<U32>(cap_rb_idx);
                        rb_dst.dst_pos = ring_base + emitted;
                        rb_dst.cand_src_idx = cand_idx;
                        rb_dst.rk4_packed = rb_rk4_p;
                        rb_dst.hero_u = rl_payoff_at(pv_rb, rb_hrk);
                        rb_dst.lambda_val = rb_lam;
                        rb_dst.src_is_rb = 1U;
                        rb_dst.dst_is_calib = dst_is_calib_u8;
                        rb_dst.skip_ring_write = ring_writable ? 0U : 1U;
                        rb_dst.pad0 = 0U;
                        rb_dst.pad1 = 0U;
                    }
                    ++emitted;
                }
                rb_cnt = 0;
            }
        }
    }

    if (old_head != orig_old_head && v.pend_head != nullptr) {
        v.pend_head[g] = old_head;
    }
    if (rb_cnt > 0) {
        const bool split_pool =
            (v.calib_free_stack != nullptr && v.d_calib_free_top != nullptr &&
             cfg.calib_pend_cap > 0 && cfg.calib_pend_cap < cfg.pend_cap);
        const U32 cnt_u = static_cast<U32>(rb_cnt);
        const U32 save_base = atomicAdd(&v.d_job_counts[1], cnt_u);
        const U32 max_sj = static_cast<U32>(cfg.max_save_jobs);
        if (save_base < max_sj) {
            const U32 avail = max_sj - save_base;
            const U32 emit_cnt = (cnt_u < avail) ? cnt_u : avail;
            const U32 pool_base =
                atomicAdd(&v.d_job_counts[(heldout_lane && split_pool) ? 3 : 2], emit_cnt);
            for (U32 sk = 0U; sk < emit_cnt; ++sk) {
                const U32 s_idx = save_base + sk;
                const U32 spacked = v.stage_t_seat[static_cast<Sz>(sk) * bu + gu];
                const U32 scap_t = spacked >> 2U;
                const std::uint8_t sseat = static_cast<std::uint8_t>(spacked & 3U);
                const Sz scap_rb_idx = static_cast<Sz>(scap_t) * bu + gu;
                const U32 scand_idx = static_cast<U32>(
                    static_cast<Sz>(scap_t) * ccu + static_cast<Sz>(v.offsets_tb[scap_rb_idx]) +
                    static_cast<Sz>(v.chosen_idx_tb[scap_rb_idx])
                );
                RlTvSaveJob& sdst = v.save_jobs[s_idx];
                sdst.rb_idx = static_cast<U32>(scap_rb_idx);
                sdst.cand_src_idx = scand_idx;
                sdst.pool_rank = pool_base + sk;
                sdst.lane_g = static_cast<U32>(g);
                sdst.actor_seat = sseat;
                sdst.is_calib = dst_is_calib_u8;
                sdst.pad0 = 0U;
                sdst.pad1 = 0U;
            }
        }
    }
}

// Pass B1: 8 warps/CTA grid-stride loop over commit_jobs[0..n_commit-1] (zero host sync, STACK: 0).
// Copies pend/rb -> ring/calib using coalesced 128-bit uint4 transactions, skips overwritten wrapped
// positions for guaranteed zero WAW hazards, and pushes drained pend slots back onto free_stack.
__global__ void __launch_bounds__(256, 4) v72_tv_exec_commit_uint4_kernel(
    RlTvBatchedConfig cfg,
    RlTvBatchedViews v
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const U32 warp_global = static_cast<U32>(blockIdx.x) * 8U + static_cast<U32>(warp_in_blk);
    const U32 warp_stride = static_cast<U32>(gridDim.x) * 8U;

    const U32 raw_n = v.d_job_counts[0];
    const U32 cap_n = static_cast<U32>(cfg.max_commit_jobs);
    const U32 n_jobs = (raw_n < cap_n) ? raw_n : cap_n;
    if (n_jobs == 0U) {
        return;
    }

    const U32 train_end_pos = (v.ring_write_cursor != nullptr) ? *v.ring_write_cursor : 0U;
    const U32 calib_end_pos = (v.calib_write_cursor != nullptr) ? *v.calib_write_cursor : 0U;
    const int max_ev = (cfg.max_events > 0) ? cfg.max_events : kV72MaxEvents;
    const Sz ev_s = static_cast<Sz>(max_ev);
    constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
    constexpr int kPrivU32 = kV72PrivWireFloats / 2;
    constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
    constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
    constexpr int kCfU32 = kV73CandFeatCols / 2;
    const bool split_pool =
        (v.calib_free_stack != nullptr && v.d_calib_free_top != nullptr && cfg.calib_pend_cap > 0 &&
         cfg.calib_pend_cap < cfg.pend_cap);

    for (U32 j = warp_global; j < n_jobs; j += warp_stride) {
        const RlTvCommitJob* const jp = v.commit_jobs + j;
        const U32 src_idx = jp->src_idx;
        const U32 dst_pos = jp->dst_pos;
        const U32 cand_src_idx = jp->cand_src_idx;
        const U32 rk4_p = jp->rk4_packed;
        const float hero_u = jp->hero_u;
        const float lam = jp->lambda_val;
        const bool src_is_rb = (jp->src_is_rb != 0U);
        const bool dst_is_calib = (jp->dst_is_calib != 0U);
        const bool skip_ring = (jp->skip_ring_write != 0U);

        const int dst_cap = dst_is_calib ? cfg.calib_cap : cfg.ring_cap;
        const U32 end_pos = dst_is_calib ? calib_end_pos : train_end_pos;
        const bool do_write =
            !skip_ring && (dst_cap > 0) && ((end_pos - dst_pos) <= static_cast<U32>(dst_cap));

        if (do_write) {
            const Sz su = static_cast<Sz>(src_idx);
            const Sz du = static_cast<Sz>(dst_pos % static_cast<U32>(dst_cap));

            std::uint16_t* const dst_tok = dst_is_calib ? v.calib_tok_priv : v.ring_tok_priv;
            std::uint16_t* const dst_te = dst_is_calib ? v.calib_tok_ext : v.ring_tok_ext;
            U32* const dst_ev = dst_is_calib ? v.calib_events : v.ring_events;
            std::int32_t* const dst_evl = dst_is_calib ? v.calib_event_lens : v.ring_event_lens;
            std::int8_t* const dst_desc = dst_is_calib ? v.calib_desc16 : v.ring_desc16;
            std::uint16_t* const dst_cf = dst_is_calib ? v.calib_cand_feat16 : v.ring_cand_feat16;
            std::uint8_t* const dst_rk4 = dst_is_calib ? v.calib_rank4_rel : v.ring_rank4_rel;
            float* const dst_u = dst_is_calib ? v.calib_hero_u : v.ring_hero_u;
            float* const dst_lam = dst_is_calib ? v.calib_lambda : v.ring_lambda;

            const std::uint16_t* const src_tok = src_is_rb ? v.tok_priv_tb : v.pend_tok_priv;
            const std::uint16_t* const src_te = src_is_rb ? v.tok_ext_tb : v.pend_tok_ext;
            const U32* const src_ev = src_is_rb ? v.events_tb : v.pend_events;
            const std::int32_t* const src_evl = src_is_rb ? v.event_lens_tb : v.pend_event_lens;
            const std::int8_t* const src_desc = src_is_rb ? v.desc_compact_tc : v.pend_desc16;
            const std::uint16_t* const src_cf = src_is_rb ? v.cand_feat_tc : v.pend_cand_feat16;
            const Sz csu = src_is_rb ? static_cast<Sz>(cand_src_idx) : su;

            if (src_tok != nullptr && dst_tok != nullptr) {
                tv_copy_u32_warp_u4(
                    dst_tok + du * kPrivFloats,
                    src_tok + su * kPrivFloats,
                    kPrivU32,
                    lane
                );
            }
            if (src_te != nullptr && dst_te != nullptr) {
                tv_copy_u32_warp_u4(
                    dst_te + du * kExtFloats,
                    src_te + su * kExtFloats,
                    kExtU32,
                    lane
                );
            }
            if (src_ev != nullptr && dst_ev != nullptr) {
                tv_copy_u32_warp_u4(dst_ev + du * ev_s, src_ev + su * ev_s, max_ev, lane);
            }
            if (src_desc != nullptr && dst_desc != nullptr) {
                tv_copy_16b_warp(dst_desc + du * 16U, src_desc + csu * 16U, lane);
            }
            if (src_cf != nullptr && dst_cf != nullptr) {
                tv_copy_u32_warp_u4(
                    dst_cf + du * static_cast<Sz>(kV73CandFeatCols),
                    src_cf + csu * static_cast<Sz>(kV73CandFeatCols),
                    kCfU32,
                    lane
                );
            }
            if (lane == 0) {
                if (src_evl != nullptr && dst_evl != nullptr) {
                    dst_evl[du] = src_evl[su];
                }
                if (dst_u != nullptr) {
                    dst_u[du] = hero_u;
                }
                if (dst_lam != nullptr) {
                    dst_lam[du] = lam;
                }
                if (dst_rk4 != nullptr) {
                    dst_rk4[du * 4U + 0U] = static_cast<std::uint8_t>(rk4_p & 0xFFU);
                    dst_rk4[du * 4U + 1U] = static_cast<std::uint8_t>((rk4_p >> 8U) & 0xFFU);
                    dst_rk4[du * 4U + 2U] = static_cast<std::uint8_t>((rk4_p >> 16U) & 0xFFU);
                    dst_rk4[du * 4U + 3U] = static_cast<std::uint8_t>((rk4_p >> 24U) & 0xFFU);
                }
            }
        }

        if (!src_is_rb) {
            __syncwarp(kFullMask);
            if (lane == 0 && src_idx < static_cast<U32>(cfg.pend_cap)) {
                if (v.pend_next != nullptr) {
                    v.pend_next[static_cast<Sz>(src_idx)] = -1;
                }
                int* const stack_ptr =
                    (dst_is_calib && split_pool) ? v.calib_free_stack : v.free_stack;
                int* const top_ptr =
                    (dst_is_calib && split_pool) ? v.d_calib_free_top : v.d_free_top;
                const int stack_cap = split_pool
                    ? (dst_is_calib ? cfg.calib_pend_cap : (cfg.pend_cap - cfg.calib_pend_cap))
                    : cfg.pend_cap;
                if (stack_ptr != nullptr && top_ptr != nullptr && stack_cap > 0) {
                    const int pos = atomicAdd(top_ptr, 1);
                    if (pos >= 0 && pos < stack_cap) {
                        stack_ptr[pos] = static_cast<int>(src_idx);
                    }
                }
            }
        }
    }
}

// Pass B2: 8 warps/CTA grid-stride loop over surviving save_jobs[0..n_save-1] (STACK: 0).
// Runs after Pass B1 on the same stream so all drained slots are already back on free_stack.
// Zero-atomic pop-only indexed free_stack read + coalesced uint4 rb->pend copy + list prepend.
__global__ void __launch_bounds__(256, 4) v72_tv_exec_save_uint4_kernel(
    RlTvBatchedConfig cfg,
    RlTvBatchedViews v
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const U32 warp_global = static_cast<U32>(blockIdx.x) * 8U + static_cast<U32>(warp_in_blk);
    const U32 warp_stride = static_cast<U32>(gridDim.x) * 8U;

    const U32 raw_n = v.d_job_counts[1];
    const U32 cap_n = static_cast<U32>(cfg.max_save_jobs);
    const U32 n_jobs = (raw_n < cap_n) ? raw_n : cap_n;
    if (n_jobs == 0U || cfg.pend_cap <= 0) {
        return;
    }

    const int max_ev = (cfg.max_events > 0) ? cfg.max_events : kV72MaxEvents;
    const Sz ev_s = static_cast<Sz>(max_ev);
    constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
    constexpr int kPrivU32 = kV72PrivWireFloats / 2;
    constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
    constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
    constexpr int kCfU32 = kV73CandFeatCols / 2;
    const bool split_pool =
        (v.calib_free_stack != nullptr && v.d_calib_free_top != nullptr && cfg.calib_pend_cap > 0 &&
         cfg.calib_pend_cap < cfg.pend_cap);
    const int train_cap = split_pool ? (cfg.pend_cap - cfg.calib_pend_cap) : cfg.pend_cap;
    const int raw_train_top = (v.d_free_top != nullptr) ? *v.d_free_top : 0;
    const int train_base_top = (raw_train_top < train_cap) ? raw_train_top : train_cap;
    const int raw_calib_top =
        (split_pool && v.d_calib_free_top != nullptr) ? *v.d_calib_free_top : 0;
    const int calib_base_top =
        (raw_calib_top < cfg.calib_pend_cap) ? raw_calib_top : cfg.calib_pend_cap;

    for (U32 j = warp_global; j < n_jobs; j += warp_stride) {
        const RlTvSaveJob* const sp = v.save_jobs + j;
        const U32 rb_idx = sp->rb_idx;
        const U32 cand_src_idx = sp->cand_src_idx;
        const U32 pr = sp->pool_rank;
        const U32 lane_g = sp->lane_g;
        const std::uint8_t seat_v = sp->actor_seat;
        const bool heldout_lane = (sp->is_calib != 0U);

        int slot_id = -1;
        if (lane == 0) {
            const bool use_calib = heldout_lane && split_pool;
            const int* const stack_ptr = use_calib ? v.calib_free_stack : v.free_stack;
            const int base_top = use_calib ? calib_base_top : train_base_top;
            if (stack_ptr != nullptr && base_top > 0 && pr < static_cast<U32>(base_top)) {
                slot_id = stack_ptr[base_top - 1 - static_cast<int>(pr)];
            }
            if (slot_id < 0 && v.d_pend_overflow != nullptr) {
                atomicAdd(v.d_pend_overflow, 1U);
            }
        }
        slot_id = __shfl_sync(kFullMask, slot_id, 0);
        if (slot_id < 0 || slot_id >= cfg.pend_cap) {
            continue;
        }

        const Sz su = static_cast<Sz>(slot_id);
        const Sz ru = static_cast<Sz>(rb_idx);
        const Sz cu = static_cast<Sz>(cand_src_idx);

        if (v.tok_priv_tb != nullptr && v.pend_tok_priv != nullptr) {
            tv_copy_u32_warp_u4(
                v.pend_tok_priv + su * kPrivFloats,
                v.tok_priv_tb + ru * kPrivFloats,
                kPrivU32,
                lane
            );
        }
        if (v.tok_ext_tb != nullptr && v.pend_tok_ext != nullptr) {
            tv_copy_u32_warp_u4(
                v.pend_tok_ext + su * kExtFloats,
                v.tok_ext_tb + ru * kExtFloats,
                kExtU32,
                lane
            );
        }
        if (v.events_tb != nullptr && v.pend_events != nullptr) {
            tv_copy_u32_warp_u4(v.pend_events + su * ev_s, v.events_tb + ru * ev_s, max_ev, lane);
        }
        if (v.desc_compact_tc != nullptr && v.pend_desc16 != nullptr) {
            tv_copy_16b_warp(v.pend_desc16 + su * 16U, v.desc_compact_tc + cu * 16U, lane);
        }
        if (v.cand_feat_tc != nullptr && v.pend_cand_feat16 != nullptr) {
            tv_copy_u32_warp_u4(
                v.pend_cand_feat16 + su * static_cast<Sz>(kV73CandFeatCols),
                v.cand_feat_tc + cu * static_cast<Sz>(kV73CandFeatCols),
                kCfU32,
                lane
            );
        }
        if (lane == 0) {
            if (v.event_lens_tb != nullptr && v.pend_event_lens != nullptr) {
                v.pend_event_lens[su] = v.event_lens_tb[ru];
            }
            if (v.pend_seat != nullptr) {
                v.pend_seat[su] = seat_v;
            }
            if (v.pend_lambda != nullptr) {
                v.pend_lambda[su] =
                    (v.lane_lambda_b != nullptr) ? v.lane_lambda_b[lane_g] : cfg.default_lambda;
            }
            if (v.pend_head != nullptr && v.pend_next != nullptr &&
                lane_g < static_cast<U32>(cfg.games)) {
                const int prev_head = atomicExch(&v.pend_head[lane_g], slot_id);
                v.pend_next[su] = prev_head;
            }
        }
    }
}

}  // namespace hydra3::v72
