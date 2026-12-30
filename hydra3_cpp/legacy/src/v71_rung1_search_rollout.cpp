#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "mahcu/action.hpp"
#include "v71_rung1_search_internal.hpp"

namespace hydra3::v71 {

namespace rung1_detail {

double crn_unit_uniform(std::uint64_t seed, int world_k, int ply, int seat) noexcept {
    std::uint64_t x = seed ^
        (static_cast<std::uint64_t>(world_k) * std::uint64_t{0x9E3779B97F4A7C15}) ^
        (static_cast<std::uint64_t>(ply * 4 + seat) * std::uint64_t{0xBF58476D1CE4E5B9});
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    x ^= (x >> 31U);
    return static_cast<double>(x >> 11U) * (1.0 / 9007199254740992.0);
}

}  // namespace rung1_detail

namespace {

using rung1_detail::cp_async;
using rung1_detail::crn_unit_uniform;
using rung1_detail::kDescKindRon;
using rung1_detail::kDescKindTsumo;
using rung1_detail::kTokFloats;
using rung1_detail::kyoku_start_state_from_mahcu;
using rung1_detail::kyoku_state_from_lane_meta;
using rung1_detail::p4_util_10d;
using rung1_detail::RootEvalOut;
using rung1_detail::sepot_hero_logit_delta;
using rung1_detail::sepot_logit_delta;

struct RolloutClassifyCtx {
    int hero = 0;
    int ply = 0;
    bool root_was_claim = false;
    bool exact_endgame = false;
    int target_hero_turns = 1;
    int eff_max_plies = 1;
};

void classify_active_rollout_rows(
    const std::vector<std::uint32_t>& active_rows,
    const std::vector<int>& active_slots,
    const std::uint32_t* h_roll_off,
    const std::uint8_t* h_roll_lc,
    const std::int8_t* h_roll_desc,
    const mahcu::LaneRolloutMeta* h_lane_meta,
    const RolloutClassifyCtx& cctx,
    std::vector<std::uint8_t>& hero_turns_seen,
    std::vector<std::uint8_t>& lane_scored,
    int& unscored,
    std::vector<std::pair<int, int>>& ready_r_sl,
    std::vector<std::uint32_t>& actor_rows,
    std::vector<int>& actor_slots,
    std::vector<int>& actor_src_rs
) {
    ready_r_sl.clear();
    actor_rows.clear();
    actor_slots.clear();
    actor_src_rs.clear();
    const auto nr = static_cast<int>(active_rows.size());
    for (int r = 0; r < nr; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const int sl = active_slots[ru];
        const auto ul = static_cast<std::size_t>(sl);
        const auto off = static_cast<std::size_t>(h_roll_off[ru]);
        const int dlc = static_cast<int>(h_roll_lc[ru]);
        bool has_win = false;
        for (int k = 0; k < dlc; ++k) {
            const auto kind = static_cast<std::uint8_t>(
                h_roll_desc[(off + static_cast<std::size_t>(k)) * kActionWidth + 1U]
            );
            if (kind == kDescKindRon || kind == kDescKindTsumo) {
                has_win = true;
                break;
            }
        }
        const bool is_hero = (static_cast<int>(h_lane_meta[ul].current_player) == cctx.hero);
        const bool hero_can_cut = is_hero && !has_win && (cctx.ply != 1 || !cctx.root_was_claim);
        if (hero_can_cut) {
            ++hero_turns_seen[ul];
            if (std::cmp_greater_equal(hero_turns_seen[ul], cctx.target_hero_turns) ||
                (!cctx.exact_endgame && cctx.ply + 3 >= cctx.eff_max_plies)) {
                ready_r_sl.emplace_back(r, sl);
                lane_scored[ul] = 1U;
                --unscored;
                continue;
            }
        }
        actor_rows.push_back(active_rows[ru]);
        actor_slots.push_back(sl);
        actor_src_rs.push_back(r);
    }
}

}  // namespace

void V71Rung1SearchRunner::Impl::pick_actions_for_bucket(
    const std::vector<int>& slots,
    const std::vector<int>& src_rs,
    const RolloutPickCtx& ctx
) {
    const auto nr = static_cast<int>(slots.size());
    const bool stoch = (ctx.opp_temp > 1.0e-4F);
    std::size_t logit_off = 0U;
    for (int r = 0; r < nr; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const int sl = slots[ru];
        const auto sru = static_cast<std::size_t>(src_rs[ru]);
        const auto desc_off = static_cast<std::size_t>(h_roll_off[sru]);
        const int dlc = static_cast<int>(h_roll_lc[sru]);
        const std::size_t cur_lo = logit_off;
        logit_off += static_cast<std::size_t>(std::max(0, dlc));
        if (sl < 0 || sl >= ctx.total_b || dlc <= 0) {
            continue;
        }
        const int wk = (ctx.eff_k > 0) ? (sl % ctx.eff_k) : sl;
        const int seat =
            static_cast<int>(h_lane_meta[static_cast<std::size_t>(sl)].current_player) & 3;
        const int style = (ctx.sepot_groups > 1 && seat != ctx.hero && ctx.eff_k > 0)
            ? (std::clamp((wk * ctx.sepot_groups) / ctx.eff_k, 0, ctx.sepot_groups - 1) & 3)
            : 0;
        const int h_plan = (seat == ctx.hero) ? ctx.hero_sepot_plan : 0;
        auto eff_logit = [&](int k) noexcept -> float {
            const float z = h_roll_logits[cur_lo + static_cast<std::size_t>(k)];
            if (!std::isfinite(z) || (style == 0 && h_plan == 0)) {
                return z;
            }
            const auto cr = (desc_off + static_cast<std::size_t>(k)) * kActionWidth;
            const int act_id = static_cast<int>(static_cast<std::uint8_t>(h_roll_desc[cr]));
            const auto kind = static_cast<std::uint8_t>(h_roll_desc[cr + 1U]);
            return z +
                ((h_plan > 0) ? sepot_hero_logit_delta(kind, act_id, h_plan, ctx.sepot_bias)
                              : sepot_logit_delta(kind, act_id, style, ctx.sepot_bias));
        };
        int bk = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < dlc; ++k) {
            const float z = eff_logit(k);
            if (std::isfinite(z) && z > bv) {
                bv = z;
                bk = k;
            }
        }
        if (stoch && dlc > 1 && std::isfinite(bv)) {
            double sum = 0.0;
            const double inv_t = 1.0 / static_cast<double>(ctx.opp_temp);
            for (int k = 0; k < dlc; ++k) {
                const float z = eff_logit(k);
                if (std::isfinite(z)) {
                    sum += std::exp(static_cast<double>(z - bv) * inv_t);
                }
            }
            if (sum > 0.0) {
                const double u = crn_unit_uniform(ctx.turn_seed, wk, ctx.ply, seat) * sum;
                double acc = 0.0;
                for (int k = 0; k < dlc; ++k) {
                    const float z = eff_logit(k);
                    if (!std::isfinite(z)) {
                        continue;
                    }
                    acc += std::exp(static_cast<double>(z - bv) * inv_t);
                    if (acc >= u) {
                        bk = k;
                        break;
                    }
                }
            }
        }
        const auto cr = (desc_off + static_cast<std::size_t>(bk)) * kActionWidth;
        h_roll_actions[static_cast<std::size_t>(sl)] =
            static_cast<mahcu::i32>(static_cast<std::uint8_t>(h_roll_desc[cr]));
    }
}

void V71Rung1SearchRunner::Impl::forward_bucket_and_pick(
    const V71PolicyParams& model,
    const std::vector<std::uint32_t>& rows,
    const std::vector<int>& slots,
    const std::vector<int>& src_rs,
    bool already_gathered,
    std::uint32_t gathered_na,
    const RolloutPickCtx& ctx
) {
    if (rows.empty()) {
        return;
    }
    std::uint32_t na = gathered_na;
    if (!already_gathered) {
        // Host already has exact per-row legal counts & descriptors from active_rows gather;
        // compute exact prefix-sum total_cands on host and launch gather+forward back-to-back
        // with ZERO intermediate cudaStreamSynchronize and ZERO redundant D2H desc copies!
        na = 0U;
        for (int sr : src_rs) {
            na += static_cast<std::uint32_t>(h_roll_lc[static_cast<std::size_t>(sr)]);
        }
        if (na == 0U) {
            return;
        }
        na = std::min<std::uint32_t>(na, static_cast<std::uint32_t>(roll_act_cap));
        cp_async(
            d_seq_idx,
            rows.data(),
            rows.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice,
            stream
        );
        cuda_check(
            cudaMemsetAsync(roll_gv.dst_total_cands, 0, 2U * sizeof(std::uint32_t), stream),
            "r1 bucket gather zero"
        );
        kernels::launch_v71_bc_gather_minibatch(
            {static_cast<int>(rows.size()), static_cast<int>(kTokFloats), roll_act_cap},
            roll_gv,
            stream
        );
    }
    if (na == 0U) {
        return;
    }
    roll_ws.bind_for(model);
    V71ForwardInputs bfi{};
    bfi.tokens_f32 = roll_gv.dst_tok_f32;
    bfi.desc_i8 = roll_gv.dst_desc;
    bfi.offsets = roll_gv.dst_off;
    bfi.legal_count = roll_gv.dst_lc;
    bfi.batch = static_cast<int>(rows.size());
    bfi.total_cands = static_cast<int>(na);
    bfi.cand_cap = static_cast<int>(na);
    bfi.expect_backward = false;
    bfi.run_critic = false;
    bfi.run_value_hl = false;
    V71ForwardOutputs bfo{};
    bfo.logits_out = d_roll_logits;
    runner.forward(model, roll_ws.workspace(), bfi, bfo, stream);
    cp_async(
        h_roll_logits.data(),
        d_roll_logits,
        static_cast<std::size_t>(na) * sizeof(float),
        cudaMemcpyDeviceToHost,
        stream
    );
    cuda_check(cudaStreamSynchronize(stream), "r1 roll step sync");
    pick_actions_for_bucket(slots, src_rs, ctx);
}

void V71Rung1SearchRunner::Impl::step_rollout_actor_rows(
    const std::vector<std::uint32_t>& actor_rows,
    const std::vector<int>& actor_slots,
    const std::vector<int>& actor_src_rs,
    bool actor_rows_gathered,
    std::uint32_t na_act,
    int total_b,
    int eff_k,
    int hero,
    int ply,
    std::uint64_t turn_seed,
    bool use_multi_opp,
    int hero_plan,
    const V71Rung1SearchConfig& cfg
) {
    std::fill_n(h_roll_actions.begin(), total_b, static_cast<mahcu::i32>(mahcu::kActionPass));
    const int n_groups = use_multi_opp ? effective_opp_groups(cfg) : 1;
    const bool hero_uses_ckpt = (hero_plan > 0 && !hero_cont_ptrs.empty());
    const V71PolicyParams* hero_mdl =
        hero_uses_ckpt ? hero_cont_ptrs[static_cast<std::size_t>(hero_plan - 1)] : actor;
    RolloutPickCtx ctx{};
    ctx.total_b = total_b;
    ctx.eff_k = eff_k;
    ctx.hero = hero;
    ctx.ply = ply;
    ctx.turn_seed = turn_seed;
    ctx.opp_temp = cfg.rollout_opp_temp;
    ctx.sepot_groups = (use_multi_opp && cfg.enable_sepot_styles) ? n_groups : 0;
    ctx.sepot_bias = cfg.sepot_bias;
    ctx.hero_sepot_plan = (!hero_uses_ckpt && hero_plan > 0) ? hero_plan : 0;

    if ((!use_multi_opp || opp_models.empty()) && !hero_uses_ckpt) {
        forward_bucket_and_pick(
            *actor,
            actor_rows,
            actor_slots,
            actor_src_rs,
            actor_rows_gathered,
            na_act,
            ctx
        );
    } else {
        const int n_opp_m =
            (use_multi_opp && !opp_models.empty()) ? (1 + static_cast<int>(opp_models.size())) : 1;
        const int n_buckets = n_opp_m + (hero_uses_ckpt ? 1 : 0);
        const int hero_bucket = hero_uses_ckpt ? n_opp_m : 0;
        std::vector<std::vector<std::uint32_t>> m_rows(static_cast<std::size_t>(n_buckets));
        std::vector<std::vector<int>> m_slots(static_cast<std::size_t>(n_buckets));
        std::vector<std::vector<int>> m_src_rs(static_cast<std::size_t>(n_buckets));
        for (std::size_t i = 0U; i < actor_rows.size(); ++i) {
            const int sl = actor_slots[i];
            const int seat =
                static_cast<int>(h_lane_meta[static_cast<std::size_t>(sl)].current_player) & 3;
            int midx = hero_bucket;
            if (seat != hero) {
                if (n_opp_m > 1 && eff_k > 0) {
                    const int wk = sl % eff_k;
                    const int g = std::clamp((wk * n_groups) / eff_k, 0, n_groups - 1);
                    if (cfg.mixed_opp_seats && g == n_opp_m) {
                        const int rel = (seat - hero + 4) & 3;
                        midx = ((rel - 1) + wk) % n_opp_m;
                    } else {
                        midx = g % n_opp_m;
                    }
                } else {
                    midx = 0;
                }
            }
            const auto umi = static_cast<std::size_t>(midx);
            m_rows[umi].push_back(actor_rows[i]);
            m_slots[umi].push_back(sl);
            m_src_rs[umi].push_back(actor_src_rs[i]);
        }
        for (int mi = 0; mi < n_buckets; ++mi) {
            const auto umi = static_cast<std::size_t>(mi);
            if (m_rows[umi].empty()) {
                continue;
            }
            const V71PolicyParams& mdl = (hero_uses_ckpt && mi == hero_bucket)
                ? *hero_mdl
                : ((mi == 0) ? *actor : *opp_models[umi - 1U]);
            forward_bucket_and_pick(
                mdl,
                m_rows[umi],
                m_slots[umi],
                m_src_rs[umi],
                /*already_gathered=*/false,
                0U,
                ctx
            );
        }
    }
    cp_async(
        d_roll_actions,
        h_roll_actions.data(),
        static_cast<std::size_t>(total_b) * sizeof(mahcu::i32),
        cudaMemcpyHostToDevice,
        stream
    );
    tiled_batch.step_cohort_async(d_roll_actions, stream, /*fused_riichi=*/true);
}

std::vector<float> V71Rung1SearchRunner::Impl::run_1orbit_priv_rollout(
    const mahcu::State& root,
    int hero,
    const RootEvalOut& re,
    const std::vector<int>& top_cands,
    int cur_k,
    int live_wall,
    std::uint64_t turn_seed,
    int hero_turns_override,
    int max_plies_override,
    bool use_multi_opp,
    int hero_plan,
    const V71Rung1SearchConfig& cfg
) {
    const auto m = static_cast<int>(top_cands.size());
    const int eff_k = std::clamp(cur_k, 1, max_k);
    const int total_b = m * eff_k;
    tiled_batch.tile_worlds_from_async(worlds_batch, eff_k, m, stream);

    for (int a = 0; a < m; ++a) {
        const auto ua = static_cast<std::size_t>(a);
        const auto act_id =
            static_cast<mahcu::i32>(re.cand_act[static_cast<std::size_t>(top_cands[ua])]);
        const std::size_t base = ua * static_cast<std::size_t>(eff_k);
        for (int k = 0; k < eff_k; ++k) {
            h_roll_actions[base + static_cast<std::size_t>(k)] = act_id;
        }
    }
    cp_async(
        d_roll_actions,
        h_roll_actions.data(),
        static_cast<std::size_t>(total_b) * sizeof(mahcu::i32),
        cudaMemcpyHostToDevice,
        stream
    );
    tiled_batch.step_cohort_async(d_roll_actions, stream, /*fused_riichi=*/true);

    const int root_round = static_cast<int>(root.round.round);
    const int root_honba = static_cast<int>(root.round.honba);
    const bool root_was_claim = (root.round.target >= 0);
    const bool exact_endgame = (cfg.exact_endgame_wall > 0 && live_wall <= cfg.exact_endgame_wall);
    const int base_turns = (hero_turns_override > 0) ? hero_turns_override : cfg.search_hero_turns;
    const int base_plies = (max_plies_override > 0) ? max_plies_override : cfg.max_orbit_plies;
    const int target_hero_turns = exact_endgame ? 16 : std::max(1, base_turns);
    const int eff_max_plies = exact_endgame ? std::max(base_plies, live_wall * 2 + 12) : base_plies;
    const std::array<float, 4> qk_start =
        (!cfg.grp_path.empty() || root_round >= static_cast<int>(root.round.round_limit))
        ? oorasu.lookup_p4(kyoku_start_state_from_mahcu(root), hero)
        : std::array<float, 4>{0.25F, 0.25F, 0.25F, 0.25F};

    std::vector<std::uint8_t> lane_scored(static_cast<std::size_t>(total_b), 0U);
    std::vector<std::uint8_t> hero_turns_seen(static_cast<std::size_t>(total_b), 0U);
    std::vector<float> lane_util(static_cast<std::size_t>(total_b), 0.0F);
    std::vector<int> priv_lanes;
    priv_lanes.reserve(static_cast<std::size_t>(total_b));
    std::vector<std::uint32_t> active_rows;
    std::vector<int> active_slots;
    std::vector<std::uint32_t> actor_rows;
    std::vector<int> actor_slots;
    std::vector<int> actor_src_rs;
    std::vector<std::pair<int, int>> ready_r_sl;
    active_rows.reserve(static_cast<std::size_t>(total_b));
    active_slots.reserve(static_cast<std::size_t>(total_b));
    actor_rows.reserve(static_cast<std::size_t>(total_b));
    actor_slots.reserve(static_cast<std::size_t>(total_b));
    actor_src_rs.reserve(static_cast<std::size_t>(total_b));
    ready_r_sl.reserve(static_cast<std::size_t>(total_b));
    int unscored = total_b;

    for (int ply = 1; ply <= eff_max_plies && unscored > 0; ++ply) {
        tiled_batch.extract_lane_rollout_meta_async(d_lane_meta, total_b, stream);
        cp_async(
            h_lane_meta.data(),
            d_lane_meta,
            static_cast<std::size_t>(total_b) * sizeof(mahcu::LaneRolloutMeta),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(
            cudaMemsetAsync(roll_turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
            "r1 roll zero"
        );
        tiled_batch.encode_packet_v71_async(roll_turn, stream);
        cp_async(
            h_bcur_pin.data(),
            roll_turn.d_dec_cursor,
            3U * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost,
            stream
        );
        cp_async(
            h_roll_slot.data(),
            roll_turn.slot,
            static_cast<std::size_t>(total_b) * sizeof(std::uint16_t),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 roll fused ply sync");
        unscored -= score_settled_rollout_lanes(
            total_b,
            hero,
            root_round,
            root_honba,
            cfg.ppo_lambda,
            lane_scored,
            lane_util
        );
        const int nd = std::min(total_b, static_cast<int>(h_bcur_pin[0]));
        if (unscored <= 0 || nd <= 0) {
            break;
        }

        active_rows.clear();
        active_slots.clear();
        for (int d = 0; d < nd; ++d) {
            const int sl = static_cast<int>(h_roll_slot[static_cast<std::size_t>(d)]);
            if (sl >= 0 && sl < total_b && lane_scored[static_cast<std::size_t>(sl)] == 0U) {
                active_rows.push_back(static_cast<std::uint32_t>(d));
                active_slots.push_back(sl);
            }
        }
        if (active_rows.empty()) {
            break;
        }

        const std::uint32_t na_act = gather_roll_rows_sync(active_rows);
        if (na_act == 0U) {
            break;
        }

        const RolloutClassifyCtx cctx{
            hero,
            ply,
            root_was_claim,
            exact_endgame,
            target_hero_turns,
            eff_max_plies,
        };
        classify_active_rollout_rows(
            active_rows,
            active_slots,
            h_roll_off.data(),
            h_roll_lc.data(),
            h_roll_desc.data(),
            h_lane_meta.data(),
            cctx,
            hero_turns_seen,
            lane_scored,
            unscored,
            ready_r_sl,
            actor_rows,
            actor_slots,
            actor_src_rs
        );

        stage_ready_priv_leaves(ready_r_sl, priv_lanes);
        if (unscored <= 0 || actor_rows.empty() || ply >= eff_max_plies) {
            break;
        }

        step_rollout_actor_rows(
            actor_rows,
            actor_slots,
            actor_src_rs,
            actor_rows.size() == active_rows.size(),
            na_act,
            total_b,
            eff_k,
            hero,
            ply,
            turn_seed,
            use_multi_opp,
            hero_plan,
            cfg
        );
    }

    if (unscored > 0) {
        for (int l = 0; l < total_b; ++l) {
            const auto ul = static_cast<std::size_t>(l);
            if (lane_scored[ul] == 0U) {
                lane_util[ul] = p4_util_10d(
                    oorasu.lookup_p4(kyoku_state_from_lane_meta(h_lane_meta[ul]), hero),
                    cfg.ppo_lambda
                );
            }
        }
    }
    eval_staged_priv_leaves(priv_lanes, qk_start, cfg.ppo_lambda, cfg.public_leaf_blend, lane_util);
    return lane_util;
}

}  // namespace hydra3::v71
