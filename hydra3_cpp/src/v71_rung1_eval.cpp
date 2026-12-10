#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "mahcu/action.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"

namespace hydra3::v71 {
namespace {

constexpr std::size_t kTokFloats =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);  // 2496
constexpr std::uint8_t kDescKindRiichi = 3U;
constexpr std::uint8_t kDescKindCallFirst = 4U;
constexpr std::uint8_t kDescKindCallLast = 8U;
constexpr std::uint8_t kDescKindRon = 9U;
constexpr std::uint8_t kDescKindTsumo = 10U;

void cp_ev(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind, cudaStream_t s) {
    if (bytes > 0U) {
        cuda_check(cudaMemcpyAsync(dst, src, bytes, kind, s), "v71 rung1 eval memcpy");
    }
}

[[nodiscard]] int kamicha_rank_from_state(const mahcu::State& st, int seat) noexcept {
    std::array<std::int32_t, 4> s4{};
    std::array<std::uint8_t, 4> w4{};
    for (int p = 0; p < 4; ++p) {
        s4[static_cast<std::size_t>(p)] = static_cast<std::int32_t>(st.round.score[p]) * 100;
        w4[static_cast<std::size_t>(p)] =
            static_cast<std::uint8_t>(std::clamp<int>(st.round.init_wind[p], 0, 3));
    }
    return oorasu_rank_of_seat(s4, w4, seat);
}

struct Rung1EvalScratch {
    int g_cap = 0;
    int a_cap = 0;
    GpuArena arena;
    mahcu::CompactArchiveViews turn{};
    kernels::BcV71GatherViews gv{};
    std::uint32_t* d_row_idx = nullptr;
    float* d_logits = nullptr;
    float* d_b1 = nullptr;
    float* d_b2a = nullptr;
    float* d_b2b = nullptr;
    mahcu::LaneRolloutMeta* d_lane_meta = nullptr;
    mahcu::i32* d_act = nullptr;

    std::vector<std::uint16_t> h_slot;
    std::vector<std::uint8_t> h_seat;
    std::vector<std::uint8_t> h_lc_raw;
    std::vector<std::uint8_t> h_rid;
    std::vector<std::uint32_t> h_off;
    std::vector<std::uint8_t> h_lc;
    std::vector<std::int8_t> h_desc;
    std::vector<float> h_logits;
    std::vector<float> h_b1;
    std::vector<float> h_b2a;
    std::vector<float> h_b2b;
    std::vector<mahcu::LaneRolloutMeta> h_lane_meta;
    std::vector<mahcu::i32> h_act;
    std::vector<mahcu::State> h_states;
    std::vector<std::uint32_t> ref_rows;
    std::vector<std::uint32_t> cand_fast_rows;

    struct PendingSearch {
        int slot = 0;
        std::uint64_t turn_id = 0ULL;
        V71PrecomputedRoot pre{};
    };

    std::vector<std::uint32_t> cand_search_rows;
    std::vector<PendingSearch> cand_need_search;

    Rung1EvalScratch(int g_in, int a_in, cudaStream_t s)
        : g_cap(g_in),
          a_cap(a_in),
          h_slot(static_cast<std::size_t>(g_in)),
          h_seat(static_cast<std::size_t>(g_in)),
          h_lc_raw(static_cast<std::size_t>(g_in)),
          h_rid(static_cast<std::size_t>(g_in)),
          h_off(static_cast<std::size_t>(g_in)),
          h_lc(static_cast<std::size_t>(g_in)),
          h_desc(static_cast<std::size_t>(a_in) * kActionWidth),
          h_logits(static_cast<std::size_t>(a_in)),
          h_b1(static_cast<std::size_t>(g_in) * 34U * 4U),
          h_b2a(static_cast<std::size_t>(g_in) * 3U),
          h_b2b(static_cast<std::size_t>(g_in) * 3U * 34U),
          h_lane_meta(static_cast<std::size_t>(g_in)),
          h_act(static_cast<std::size_t>(g_in)),
          h_states(static_cast<std::size_t>(g_in)) {
        const auto g = static_cast<std::size_t>(g_cap);
        const auto a = static_cast<std::size_t>(a_cap);
        ArenaPlanner p;
        const std::size_t o_u16 = p.reserve<std::uint16_t>(g * (kTokFloats + 1U), 64U);
        const std::size_t o_i8 = p.reserve<std::int8_t>(a * kActionWidth * 2U, 64U);
        const std::size_t o_u32 = p.reserve<std::uint32_t>(g * 3U + 12U, 64U);
        const std::size_t o_u8 = p.reserve<std::uint8_t>(g * 5U, 64U);
        const std::size_t o_f32 =
            p.reserve<float>(g * kTokFloats + a + g * (34U * 4U + 3U + 3U * 34U), 64U);
        const std::size_t o_lm = p.reserve<mahcu::LaneRolloutMeta>(g, 64U);
        const std::size_t o_act = p.reserve<mahcu::i32>(g, 64U);
        arena.allocate(p.total_bytes(256U));
        arena.zero_async(s);

        auto* u16 = arena.at<std::uint16_t>(o_u16);
        auto* i8 = arena.at<std::int8_t>(o_i8);
        auto* u32 = arena.at<std::uint32_t>(o_u32);
        auto* u8 = arena.at<std::uint8_t>(o_u8);
        auto* f32 = arena.at<float>(o_f32);
        d_lane_meta = arena.at<mahcu::LaneRolloutMeta>(o_lm);
        d_act = arena.at<mahcu::i32>(o_act);

        turn.tokens = u16;
        turn.slot = u16 + g * kTokFloats;
        turn.desc_i8 = i8;
        turn.offsets = u32;
        turn.d_dec_cursor = u32 + g * 3U;
        turn.d_act_cursor = turn.d_dec_cursor + 1U;
        turn.d_turn_active = turn.d_dec_cursor + 2U;
        turn.legal_count = u8;
        turn.seat = u8 + g;
        turn.step_flags = u8 + g * 2U;
        turn.round_id = u8 + g * 3U;
        turn.cap_dec = static_cast<std::uint32_t>(g_cap);
        turn.cap_act = static_cast<std::uint32_t>(a_cap);

        d_row_idx = u32 + g;
        gv.row_idx = d_row_idx;
        gv.src_tok = turn.tokens;
        gv.src_desc = turn.desc_i8;
        gv.src_off = turn.offsets;
        gv.src_lc = turn.legal_count;
        gv.dst_tok_f32 = f32;
        gv.dst_desc = i8 + a * kActionWidth;
        gv.dst_off = u32 + g * 2U;
        gv.dst_lc = u8 + g * 4U;
        gv.dst_total_cands = turn.d_dec_cursor + 4U;
        gv.dst_overflow_cnt = turn.d_dec_cursor + 5U;
        d_logits = f32 + g * kTokFloats;
        d_b1 = d_logits + a;
        d_b2a = d_b1 + g * 34U * 4U;
        d_b2b = d_b2a + g * 3U;

        ref_rows.reserve(g);
        cand_fast_rows.reserve(g);
        cand_search_rows.reserve(g);
        cand_need_search.reserve(g);
    }
};

struct Rung1EvalAccum {
    std::vector<int> rank_sums;
    std::vector<std::array<int, 4>> block_placements;
    std::array<int, 4> placements{};
    std::array<int, 4> seat_totals{};
    double cand_score_sum = 0.0;
    double ref_score_sum = 0.0;
    std::uint64_t cand_busts = 0U;
    std::uint64_t ref_busts = 0U;
    std::uint64_t turn_counter = 0ULL;
    std::uint64_t fast_skipped_turns = 0ULL;
};

void run_batched_policy_rows(
    const V71PolicyParams& params,
    V71PolicyRunner& runner,
    V71ForwardWorkspace& ws,
    const std::vector<std::uint32_t>& rows,
    Rung1EvalScratch& sc,
    cudaStream_t stream
) {
    if (rows.empty()) {
        return;
    }
    const auto nr = static_cast<int>(rows.size());
    cp_ev(
        sc.d_row_idx,
        rows.data(),
        rows.size() * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice,
        stream
    );
    cuda_check(
        cudaMemsetAsync(sc.gv.dst_total_cands, 0, 2U * sizeof(std::uint32_t), stream),
        "r1 batch zero"
    );
    kernels::launch_v71_bc_gather_minibatch(
        {nr, static_cast<int>(kTokFloats), sc.a_cap},
        sc.gv,
        stream
    );
    std::uint32_t na = 0U;
    cp_ev(&na, sc.gv.dst_total_cands, sizeof(na), cudaMemcpyDeviceToHost, stream);
    cuda_check(cudaStreamSynchronize(stream), "r1 batch na");
    if (na == 0U) {
        return;
    }
    V71ForwardInputs fi{};
    fi.tokens_f32 = sc.gv.dst_tok_f32;
    fi.desc_i8 = sc.gv.dst_desc;
    fi.offsets = sc.gv.dst_off;
    fi.legal_count = sc.gv.dst_lc;
    fi.batch = nr;
    fi.total_cands = static_cast<int>(na);
    fi.cand_cap = static_cast<int>(na);
    fi.expect_backward = false;
    fi.run_critic = false;
    fi.run_value_hl = false;
    V71ForwardOutputs fo{};
    fo.logits_out = sc.d_logits;
    runner.forward(params, ws, fi, fo, stream);

    const auto nr_u = static_cast<std::size_t>(nr);
    const auto na_u = static_cast<std::size_t>(na);
    cp_ev(
        sc.h_off.data(),
        sc.gv.dst_off,
        nr_u * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost,
        stream
    );
    cp_ev(
        sc.h_lc.data(),
        sc.gv.dst_lc,
        nr_u * sizeof(std::uint8_t),
        cudaMemcpyDeviceToHost,
        stream
    );
    cp_ev(sc.h_desc.data(), sc.gv.dst_desc, na_u * kActionWidth, cudaMemcpyDeviceToHost, stream);
    cp_ev(sc.h_logits.data(), sc.d_logits, na_u * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cuda_check(cudaStreamSynchronize(stream), "r1 batch d2h");

    for (int r = 0; r < nr; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const int orig_d = static_cast<int>(rows[ru]);
        const int sl = static_cast<int>(sc.h_slot[static_cast<std::size_t>(orig_d)]);
        const auto off = static_cast<std::size_t>(sc.h_off[ru]);
        const int dlc = static_cast<int>(sc.h_lc[ru]);
        int bk = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < dlc; ++k) {
            const float z = sc.h_logits[off + static_cast<std::size_t>(k)];
            if (std::isfinite(z) && z > bv) {
                bv = z;
                bk = k;
            }
        }
        const auto cr = (off + static_cast<std::size_t>(bk)) * kActionWidth;
        sc.h_act[static_cast<std::size_t>(sl)] =
            static_cast<mahcu::i32>(static_cast<std::uint8_t>(sc.h_desc[cr]));
    }
}

void run_batched_cand_root_filter(
    const V71PolicyParams& candidate,
    V71PolicyRunner& runner,
    V71ForwardWorkspace& ws,
    mahcu::CudaBatch& env,
    int cur_g,
    const V71Rung1SearchConfig& cfg,
    bool has_priv,
    Rung1EvalScratch& sc,
    Rung1EvalAccum& acc,
    cudaStream_t stream
) {
    sc.cand_need_search.clear();
    if (sc.cand_search_rows.empty()) {
        return;
    }
    const auto nr = static_cast<int>(sc.cand_search_rows.size());
    const bool has_beliefs = candidate.config().enable_belief_heads;
    env.extract_lane_rollout_meta_async(sc.d_lane_meta, cur_g, stream);
    cp_ev(
        sc.h_lane_meta.data(),
        sc.d_lane_meta,
        static_cast<std::size_t>(cur_g) * sizeof(mahcu::LaneRolloutMeta),
        cudaMemcpyDeviceToHost,
        stream
    );
    cp_ev(
        sc.d_row_idx,
        sc.cand_search_rows.data(),
        sc.cand_search_rows.size() * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice,
        stream
    );
    cuda_check(
        cudaMemsetAsync(sc.gv.dst_total_cands, 0, 2U * sizeof(std::uint32_t), stream),
        "r1 cand root zero"
    );
    kernels::launch_v71_bc_gather_minibatch(
        {nr, static_cast<int>(kTokFloats), sc.a_cap},
        sc.gv,
        stream
    );
    std::uint32_t na = 0U;
    cp_ev(&na, sc.gv.dst_total_cands, sizeof(na), cudaMemcpyDeviceToHost, stream);
    cuda_check(cudaStreamSynchronize(stream), "r1 cand root na");
    if (na == 0U) {
        return;
    }
    V71ForwardInputs fi{};
    fi.tokens_f32 = sc.gv.dst_tok_f32;
    fi.desc_i8 = sc.gv.dst_desc;
    fi.offsets = sc.gv.dst_off;
    fi.legal_count = sc.gv.dst_lc;
    fi.batch = nr;
    fi.total_cands = static_cast<int>(na);
    fi.cand_cap = static_cast<int>(na);
    fi.expect_backward = false;
    fi.run_critic = false;
    fi.run_value_hl = false;
    V71ForwardOutputs fo{};
    fo.logits_out = sc.d_logits;
    if (has_beliefs) {
        fo.b1_logits_out = sc.d_b1;
        fo.b2a_logits_out = sc.d_b2a;
        fo.b2b_logits_out = sc.d_b2b;
    }
    runner.forward(candidate, ws, fi, fo, stream);

    const auto nr_u = static_cast<std::size_t>(nr);
    const auto na_u = static_cast<std::size_t>(na);
    cp_ev(
        sc.h_off.data(),
        sc.gv.dst_off,
        nr_u * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost,
        stream
    );
    cp_ev(
        sc.h_lc.data(),
        sc.gv.dst_lc,
        nr_u * sizeof(std::uint8_t),
        cudaMemcpyDeviceToHost,
        stream
    );
    cp_ev(sc.h_desc.data(), sc.gv.dst_desc, na_u * kActionWidth, cudaMemcpyDeviceToHost, stream);
    cp_ev(sc.h_logits.data(), sc.d_logits, na_u * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (has_beliefs) {
        cp_ev(
            sc.h_b1.data(),
            sc.d_b1,
            nr_u * 34U * 4U * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cp_ev(sc.h_b2a.data(), sc.d_b2a, nr_u * 3U * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cp_ev(
            sc.h_b2b.data(),
            sc.d_b2b,
            nr_u * 3U * 34U * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
    }
    cuda_check(cudaStreamSynchronize(stream), "r1 cand root d2h");

    const bool has_vrpo = !cfg.vrpo_q_ckpt.empty();
    for (int r = 0; r < nr; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const int orig_d = static_cast<int>(sc.cand_search_rows[ru]);
        const int sl = static_cast<int>(sc.h_slot[static_cast<std::size_t>(orig_d)]);
        const auto off = static_cast<std::size_t>(sc.h_off[ru]);
        const int dlc = static_cast<int>(sc.h_lc[ru]);
        if (dlc <= 0) {
            continue;
        }
        int top1 = 0;
        float top1_z = -std::numeric_limits<float>::infinity();
        float top2_z = -std::numeric_limits<float>::infinity();
        bool can_win = false;
        bool has_call_or_riichi = false;
        for (int k = 0; k < dlc; ++k) {
            const auto uk = off + static_cast<std::size_t>(k);
            const auto kind = static_cast<std::uint8_t>(sc.h_desc[uk * kActionWidth + 1U]);
            if (kind == kDescKindRon || kind == kDescKindTsumo) {
                can_win = true;
            }
            if (kind == kDescKindRiichi ||
                (kind >= kDescKindCallFirst && kind <= kDescKindCallLast)) {
                has_call_or_riichi = true;
            }
            const float z = sc.h_logits[uk];
            if (std::isfinite(z)) {
                if (z > top1_z) {
                    top2_z = top1_z;
                    top1_z = z;
                    top1 = k;
                } else if (z > top2_z) {
                    top2_z = z;
                }
            }
        }
        const mahcu::LaneRolloutMeta& lm = sc.h_lane_meta[static_cast<std::size_t>(sl)];
        const int hero = static_cast<int>(lm.current_player) & 3;
        const bool is_all_last = (static_cast<int>(lm.round) >= 7);
        const bool any_opp_riichi = ((lm.riichi_mask & ~(1U << hero)) != 0U);
        float max_b2a = 0.0F;
        if (has_beliefs) {
            for (std::size_t j = 0U; j < 3U; ++j) {
                const float z = sc.h_b2a[ru * 3U + j];
                if (std::isfinite(z)) {
                    const float p = (z >= 0.0F) ? (1.0F / (1.0F + std::exp(-z)))
                                                : (std::exp(z) / (1.0F + std::exp(z)));
                    max_b2a = std::max(max_b2a, p);
                }
            }
        }
        const bool is_late_endgame =
            (cfg.exact_endgame_wall > 0 &&
             static_cast<int>(lm.live_wall) <= cfg.exact_endgame_wall);
        const bool opp_likely_tenpai = any_opp_riichi || (max_b2a >= cfg.b2a_tactical_thresh);
        const bool tactical =
            is_all_last || is_late_endgame || opp_likely_tenpai || can_win || has_call_or_riichi;
        const bool riichi_gate_ok =
            !cfg.riichi_only || any_opp_riichi || is_all_last || is_late_endgame;
        const bool want_vrpo =
            has_vrpo && has_priv && (!cfg.tactical_only || tactical) && riichi_gate_ok;
        const bool want_rollout = cfg.enable_1orbit_rollout && cfg.max_candidates >= 2 &&
            has_priv && (!cfg.tactical_only || tactical) && riichi_gate_ok;
        const bool want_oorasu_disc = is_all_last && cfg.enable_oorasu_sashikomi && !can_win;
        const bool want_oorasu_win = is_all_last && can_win;
        const float eff_voi = (cfg.voi_z_thresh <= 0.0F)
            ? 0.0F
            : (tactical ? std::max(cfg.voi_z_thresh, cfg.voi_tactical_z_thresh) : cfg.voi_z_thresh);
        const bool skip_by_voi = !want_oorasu_win &&
            ((!want_rollout && !want_vrpo && !want_oorasu_disc) ||
             (eff_voi > 0.0F && (top1_z - top2_z) > eff_voi));
        const std::uint64_t tid = ++acc.turn_counter;
        if (dlc <= 1 || skip_by_voi) {
            ++acc.fast_skipped_turns;
            const auto cr = (off + static_cast<std::size_t>(top1)) * kActionWidth;
            sc.h_act[static_cast<std::size_t>(sl)] =
                static_cast<mahcu::i32>(static_cast<std::uint8_t>(sc.h_desc[cr]));
            continue;
        }
        V71PrecomputedRoot pre{};
        pre.lc = dlc;
        pre.has_beliefs = has_beliefs;
        pre.raw_logits.assign(
            sc.h_logits.begin() + static_cast<std::ptrdiff_t>(off),
            sc.h_logits.begin() + static_cast<std::ptrdiff_t>(off + static_cast<std::size_t>(dlc))
        );
        pre.raw_desc.assign(
            sc.h_desc.begin() + static_cast<std::ptrdiff_t>(off * kActionWidth),
            sc.h_desc.begin() +
                static_cast<std::ptrdiff_t>((off + static_cast<std::size_t>(dlc)) * kActionWidth)
        );
        if (has_beliefs) {
            std::memcpy(
                pre.b1.data(),
                sc.h_b1.data() + ru * 34U * 4U,
                pre.b1.size() * sizeof(float)
            );
            std::memcpy(pre.b2a.data(), sc.h_b2a.data() + ru * 3U, pre.b2a.size() * sizeof(float));
            std::memcpy(
                pre.b2b.data(),
                sc.h_b2b.data() + ru * 3U * 34U,
                pre.b2b.size() * sizeof(float)
            );
        }
        sc.cand_need_search.push_back({sl, tid, std::move(pre)});
    }
}

void classify_cohort_turn(
    int nd,
    int cur_g,
    bool rollout_enabled,
    bool same_model,
    Rung1EvalScratch& sc,
    Rung1EvalAccum& acc,
    bool& any_real_active
) {
    sc.ref_rows.clear();
    sc.cand_fast_rows.clear();
    sc.cand_search_rows.clear();
    any_real_active = false;
    for (int d = 0; d < nd; ++d) {
        const auto du = static_cast<std::size_t>(d);
        const int sl = static_cast<int>(sc.h_slot[du]);
        if (sl >= cur_g) {
            continue;
        }
        any_real_active = true;
        const int focal = sl & 3;
        if (!std::cmp_equal(sc.h_seat[du], focal)) {
            sc.ref_rows.push_back(static_cast<std::uint32_t>(d));
            continue;
        }
        const bool skip_search = (sc.h_lc_raw[du] <= 1U) || (!rollout_enabled && sc.h_rid[du] < 7U);
        if (!skip_search) {
            sc.cand_search_rows.push_back(static_cast<std::uint32_t>(d));
            continue;
        }
        ++acc.fast_skipped_turns;
        auto& target_rows = same_model ? sc.ref_rows : sc.cand_fast_rows;
        target_rows.push_back(static_cast<std::uint32_t>(d));
    }
}

void collect_cohort_outcomes(int cur_b, const Rung1EvalScratch& sc, Rung1EvalAccum& acc) {
    for (int bi = 0; bi < cur_b; ++bi) {
        int rsum = 0;
        std::array<int, 4> bp{};
        const auto base = static_cast<std::size_t>(bi) * 4U;
        for (int s = 0; s < 4; ++s) {
            const auto us = static_cast<std::size_t>(s);
            const mahcu::State& st = sc.h_states[base + us];
            const int rk = kamicha_rank_from_state(st, s);
            const auto urk = static_cast<std::size_t>(rk);
            ++acc.placements[urk];
            ++bp[urk];
            acc.seat_totals[us] += (rk + 1);
            rsum += (rk + 1);
            for (int p_i = 0; p_i < 4; ++p_i) {
                const double sc_pts = static_cast<double>(st.round.score[p_i]) * 100.0;
                if (p_i == s) {
                    acc.cand_score_sum += sc_pts;
                    acc.cand_busts += (st.round.score[p_i] < 0) ? 1U : 0U;
                } else {
                    acc.ref_score_sum += sc_pts;
                    acc.ref_busts += (st.round.score[p_i] < 0) ? 1U : 0U;
                }
            }
        }
        acc.rank_sums.push_back(rsum);
        acc.block_placements.push_back(bp);
    }
}

[[nodiscard]] V71EvalResult finalize_rung1_eval(
    const Rung1EvalAccum& acc,
    int blocks,
    std::uint64_t seed,
    double elapsed_ms
) {
    V71EvalResult out{};
    EvalResult& c = out.core;
    c.wall_blocks = blocks;
    c.completed_hanchan = 4 * blocks;
    const auto db = static_cast<double>(blocks);
    const auto cg = static_cast<double>(c.completed_hanchan);
    const double rg = cg * 3.0;
    for (std::size_t f = 0U; f < 4U; ++f) {
        c.rank_by_focal_seat[f] = static_cast<double>(acc.seat_totals[f]) / db;
    }
    const int tr =
        acc.seat_totals[0] + acc.seat_totals[1] + acc.seat_totals[2] + acc.seat_totals[3];
    c.candidate_mean_rank = static_cast<double>(tr) / cg;
    c.placements_first_to_fourth = acc.placements;
    populate_phoenix_metrics(c, acc.block_placements, seed);
    c.rank_delta = (4.0 * c.candidate_mean_rank - 10.0) / 3.0;
    if (blocks >= 2) {
        const auto [lo, hi] = exact_contrast_ci_95(acc.rank_sums);
        c.has_ci = true;
        c.ci_low = lo;
        c.ci_high = hi;
    }
    c.has_combat = false;
    c.cand_mean_score = acc.cand_score_sum / cg;
    c.ref_mean_score = acc.ref_score_sum / rg;
    c.cand_bust_rate = static_cast<double>(acc.cand_busts) / cg;
    c.ref_bust_rate = static_cast<double>(acc.ref_busts) / rg;
    c.elapsed_ms = elapsed_ms;
    return out;
}

}  // namespace

V71EvalResult evaluate_v71_rung1_paired(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams* cand_priv_critic,
    const V71PolicyParams& reference,
    const V71Rung1SearchConfig& search_cfg,
    int blocks,
    std::uint64_t seed,
    int cohort_blocks,
    cudaStream_t stream,
    V71Rung1SearchStats* search_stats_out
) {
    if (blocks <= 0) {
        throw std::invalid_argument("evaluate_v71_rung1_paired: blocks must be positive");
    }
    if (reference.precision() != search_cfg.precision ||
        candidate.precision() != search_cfg.precision) {
        throw std::invalid_argument("evaluate_v71_rung1_paired: precision mismatch");
    }

    const auto t0 = std::chrono::steady_clock::now();
    V71Rung1SearchRunner searcher(tables, candidate, cand_priv_critic, search_cfg, stream);

    const int cb = std::clamp(cohort_blocks, 1, std::min(blocks, 128));
    const int g_cap = cb * 4;
    const int a_cap = g_cap * kMaxLegalCandsV71;
    mahcu::EngineConfig ec{};
    ec.fused_riichi = true;
    mahcu::CudaBatch env(tables, ec, g_cap, seed ^ 0x4556414CULL);
    V71PolicyRunner batch_runner;
    const auto cfg_match = [](const V71ModelConfig& a, const V71ModelConfig& b) noexcept -> bool {
        return a.width == b.width && a.depth == b.depth && a.ff == b.ff && a.heads == b.heads &&
            a.pma_seeds == b.pma_seeds;
    };
    V71ForwardWorkspace ref_ws(
        reference.config(),
        g_cap,
        a_cap,
        search_cfg.precision,
        search_cfg.prefer_bf16_vbank
    );
    std::unique_ptr<V71ForwardWorkspace> cand_ws_owned;
    if (!cfg_match(candidate.config(), reference.config())) {
        cand_ws_owned = std::make_unique<V71ForwardWorkspace>(
            candidate.config(),
            g_cap,
            a_cap,
            search_cfg.precision,
            search_cfg.prefer_bf16_vbank
        );
    }
    V71ForwardWorkspace& cand_ws = (cand_ws_owned != nullptr) ? *cand_ws_owned : ref_ws;
    Rung1EvalScratch sc(g_cap, a_cap, stream);
    Rung1EvalAccum acc{};
    acc.rank_sums.reserve(static_cast<std::size_t>(blocks));
    acc.block_placements.reserve(static_cast<std::size_t>(blocks));

    const bool rollout_enabled =
        ((search_cfg.enable_1orbit_rollout && search_cfg.max_candidates >= 2) ||
         !search_cfg.vrpo_q_ckpt.empty()) &&
        (cand_priv_critic != nullptr);
    const bool same_model = (&candidate == &reference);
    const auto g = static_cast<std::size_t>(g_cap);
    std::vector<mahcu::u64> lane_seeds(g, 1ULL);

    for (int b0 = 0; b0 < blocks; b0 += cb) {
        const int cur_b = std::min(cb, blocks - b0);
        const int cur_g = cur_b * 4;
        std::ranges::fill(lane_seeds, 1ULL);
        for (int bi = 0; bi < cur_b; ++bi) {
            const auto b_idx = static_cast<std::uint64_t>(b0) + static_cast<std::uint64_t>(bi);
            const std::uint64_t bseed = derive_seed(seed, "v71/eval/wall", b_idx);
            const auto base = static_cast<std::size_t>(bi) * 4U;
            for (std::size_t s = 0U; s < 4U; ++s) {
                lane_seeds[base + s] = bseed;
            }
        }
        env.reset_with_host_seeds(lane_seeds.data());

        for (;;) {
            cuda_check(
                cudaMemsetAsync(sc.turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
                "r1 ev zero"
            );
            env.encode_packet_v71_async(sc.turn, stream);
            std::array<std::uint32_t, 3> h_cur{};
            cp_ev(
                h_cur.data(),
                sc.turn.d_dec_cursor,
                3U * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 ev cur");
            const int nd = static_cast<int>(h_cur[0]);
            if (nd <= 0) {
                break;
            }
            const auto nd_u = static_cast<std::size_t>(nd);
            cp_ev(
                sc.h_slot.data(),
                sc.turn.slot,
                nd_u * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cp_ev(
                sc.h_seat.data(),
                sc.turn.seat,
                nd_u * sizeof(std::uint8_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cp_ev(
                sc.h_lc_raw.data(),
                sc.turn.legal_count,
                nd_u * sizeof(std::uint8_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cp_ev(
                sc.h_rid.data(),
                sc.turn.round_id,
                nd_u * sizeof(std::uint8_t),
                cudaMemcpyDeviceToHost,
                stream
            );
            cuda_check(cudaStreamSynchronize(stream), "r1 ev meta");

            bool any_real_active = false;
            classify_cohort_turn(nd, cur_g, rollout_enabled, same_model, sc, acc, any_real_active);
            if (!any_real_active) {
                break;
            }

            std::ranges::fill(sc.h_act, static_cast<mahcu::i32>(mahcu::kActionPass));
            run_batched_policy_rows(reference, batch_runner, ref_ws, sc.ref_rows, sc, stream);
            run_batched_policy_rows(
                candidate,
                batch_runner,
                cand_ws,
                sc.cand_fast_rows,
                sc,
                stream
            );
            run_batched_cand_root_filter(
                candidate,
                batch_runner,
                cand_ws,
                env,
                cur_g,
                search_cfg,
                cand_priv_critic != nullptr,
                sc,
                acc,
                stream
            );
            if (!sc.cand_need_search.empty()) {
                env.download_states_on_stream(sc.h_states.data(), stream);
                for (const auto& item : sc.cand_need_search) {
                    const std::uint64_t tseed = derive_seed(
                        seed,
                        "v71/rung1/turn",
                        (item.turn_id << 16U) | static_cast<std::uint64_t>(item.slot)
                    );
                    sc.h_act[static_cast<std::size_t>(item.slot)] =
                        static_cast<mahcu::i32>(searcher.select_action_precomputed(
                            sc.h_states[static_cast<std::size_t>(item.slot)],
                            item.pre,
                            tseed
                        ));
                }
            }
            cp_ev(
                sc.d_act,
                sc.h_act.data(),
                g * sizeof(mahcu::i32),
                cudaMemcpyHostToDevice,
                stream
            );
            env.step_cohort_async(sc.d_act, stream, /*fused_riichi=*/true);
        }

        env.download_states_on_stream(sc.h_states.data(), stream);
        collect_cohort_outcomes(cur_b, sc, acc);
    }

    if (search_stats_out != nullptr) {
        *search_stats_out = searcher.stats();
        search_stats_out->total_turns += acc.fast_skipped_turns;
        search_stats_out->voi_early_exits += acc.fast_skipped_turns;
    }
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return finalize_rung1_eval(acc, blocks, seed, elapsed_ms);
}

}  // namespace hydra3::v71
