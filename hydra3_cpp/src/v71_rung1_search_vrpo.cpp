#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/io_safetensors.hpp"
#include "mahcu/action.hpp"
#include "v71_rung1_search_internal.hpp"

namespace hydra3::v71 {

using rung1_detail::cp_async;
using rung1_detail::kMaxCandPerDec;
using rung1_detail::kTokFloats;
using rung1_detail::kyoku_state_from_lane_meta;
using rung1_detail::log_softmax_vec;
using rung1_detail::p4_util_10d;
using rung1_detail::rank_util_10d;
using rung1_detail::residual_softmax4;
using rung1_detail::RootEvalOut;
using rung1_detail::select_god_equation_sparta;

namespace rung1_detail {

float sepot_hero_logit_delta(std::uint8_t kind, int act_id, int plan, float b) noexcept {
    if (plan <= 0 || b <= 0.0F || kind == kDescKindRon || kind == kDescKindTsumo) {
        return 0.0F;
    }
    const bool is_call = (kind >= kDescKindCallFirst && kind <= kDescKindCallLast);
    const bool is_riichi = (kind == kDescKindRiichi);
    if (plan == 1) {  // Committed Push / Speed Attack
        if (is_riichi) {
            return b;
        }
        if (is_call) {
            return 0.5F * b;
        }
        if (act_id == mahcu::kActionPass) {
            return -0.35F * b;
        }
    } else if (plan == 2) {  // Committed Fold / Tight Defense
        if (is_riichi) {
            return -1.5F * b;
        }
        if (is_call) {
            return -1.5F * b;
        }
        if (act_id == mahcu::kActionPass) {
            return 0.8F * b;
        }
    }
    return 0.0F;
}

float sepot_logit_delta(std::uint8_t kind, int act_id, int style, float b) noexcept {
    if (style <= 0 || b <= 0.0F || kind == kDescKindRon || kind == kDescKindTsumo) {
        return 0.0F;
    }
    const bool is_call = (kind >= kDescKindCallFirst && kind <= kDescKindCallLast);
    const bool is_riichi = (kind == kDescKindRiichi);
    if (style == 1) {  // Speed / Aggressive Caller
        if (is_call) {
            return b;
        }
        if (act_id == mahcu::kActionPass) {
            return -0.5F * b;
        }
    } else if (style == 2) {  // Menzen / Stealth Dama Ambush
        if (is_call) {
            return -1.2F * b;
        }
        if (is_riichi) {
            return -b;
        }
    } else if (style == 3) {  // Hyper-Push / Relentless Riichi
        if (is_riichi) {
            return b;
        }
        if (is_call) {
            return 0.4F * b;
        }
    }
    return 0.0F;
}

}  // namespace rung1_detail

void V71Rung1SearchRunner::Impl::load_vrpo_q_head(const std::string& path) {
    const SafeTensorsFile st{std::filesystem::path{path}};
    int rnk = 32;
    if (const auto it = st.metadata().find("rank"); it != st.metadata().end()) {
        rnk = std::clamp(std::stoi(it->second), 0, kVrpoMaxRank);
    }
    const auto r_sz = static_cast<std::size_t>(rnk);
    vrpo_rank = rnk;
    vrpo_off_w_act = 4U * static_cast<std::size_t>(kPrivFeatDim);
    vrpo_off_u_priv = vrpo_off_w_act + 4U * static_cast<std::size_t>(kActionWidth);
    vrpo_off_u_act = vrpo_off_u_priv + 4U * r_sz * static_cast<std::size_t>(kPrivFeatDim);
    vrpo_off_bias = vrpo_off_u_act + 4U * r_sz * static_cast<std::size_t>(kActionWidth);
    vrpo_numel = vrpo_off_bias + 4U;

    const auto e_v = st.view<float>("ema", StDtype::F32);
    if (e_v.size() != vrpo_numel) {
        throw std::invalid_argument(
            "V71Rung1SearchRunner: vrpo_q_ckpt ema size mismatch (" + std::to_string(e_v.size()) +
            " vs " + std::to_string(vrpo_numel) + ")"
        );
    }
    const auto bk = static_cast<std::size_t>(max_k);
    const auto max_qa = bk * kMaxCandPerDec;
    ArenaPlanner vp;
    const std::size_t o_ema = vp.reserve<float>(vrpo_numel, 256U);
    const std::size_t o_bl = vp.reserve<float>(bk * 4U, 256U);
    const std::size_t o_qp = vp.reserve<float>(max_qa, 256U);
    const std::size_t o_desc = vp.reserve<std::int8_t>(max_qa * kActionWidth, 64U);
    const std::size_t o_off = vp.reserve<std::uint32_t>(bk, 64U);
    const std::size_t o_lc = vp.reserve<std::uint8_t>(bk, 64U);
    vrpo_arena.allocate(vp.total_bytes(256U));
    vrpo_arena.zero_async(stream);
    d_vrpo_ema = vrpo_arena.at<float>(o_ema);
    d_vrpo_base_logits = vrpo_arena.at<float>(o_bl);
    d_vrpo_q_pred = vrpo_arena.at<float>(o_qp);
    d_vrpo_desc = vrpo_arena.at<std::int8_t>(o_desc);
    d_vrpo_off = vrpo_arena.at<std::uint32_t>(o_off);
    d_vrpo_lc = vrpo_arena.at<std::uint8_t>(o_lc);
    cp_async(d_vrpo_ema, e_v.data(), vrpo_numel * sizeof(float), cudaMemcpyHostToDevice, stream);
    h_vrpo_base.resize(bk * 4U, 0.0F);
    h_vrpo_q.resize(max_qa, 0.0F);
    h_vrpo_desc.resize(max_qa * kActionWidth, 0);
    h_vrpo_off.resize(bk, 0U);
    h_vrpo_lc.resize(bk, 0U);
    has_vrpo_q = true;
}

void V71Rung1SearchRunner::Impl::eval_vrpo_q_all_worlds(
    const RootEvalOut& re,
    const std::array<float, 4>& qk_start,
    float ppo_lambda
) {
    if (!has_vrpo_q || priv == nullptr || re.lc <= 0) {
        return;
    }
    const auto bk = static_cast<std::size_t>(max_k);
    const auto lc = static_cast<std::size_t>(re.lc);
    const std::size_t total_qa = bk * lc;

    mahcu::PrivBeliefV71Views pv{};
    pv.priv_f32 = d_priv_feat_f32;
    worlds_batch.extract_v71_priv_and_belief_async(pv, stream);
    for (std::size_t k = 0U; k < bk; ++k) {
        cp_async(
            d_priv_tok_f32 + k * kTokFloats,
            root_gv.dst_tok_f32,
            kTokFloats * sizeof(float),
            cudaMemcpyDeviceToDevice,
            stream
        );
    }

    roll_ws.bind_for(*priv);
    V71ForwardInputs pfi{};
    pfi.tokens_f32 = d_priv_tok_f32;
    pfi.priv_feats_f32 = d_priv_feat_f32;
    pfi.batch = max_k;
    pfi.expect_backward = false;
    pfi.run_critic = true;
    pfi.run_value_hl = false;
    V71ForwardOutputs pfo{};
    pfo.value_4c_out = d_priv_v4_out;
    runner.forward(*priv, roll_ws.workspace(), pfi, pfo, stream);
    cp_async(
        h_priv_v4.data(),
        d_priv_v4_out,
        bk * 4U * sizeof(float),
        cudaMemcpyDeviceToHost,
        stream
    );
    cuda_check(cudaStreamSynchronize(stream), "r1 vrpo priv sync");

    const float q_sum = qk_start[0] + qk_start[1] + qk_start[2] + qk_start[3];
    const bool use_res = std::isfinite(q_sum) && (q_sum > 0.5F);
    std::array<float, 4> log_qk{};
    for (int r = 0; r < 4; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        log_qk[ur] = use_res ? std::log(std::max(qk_start[ur], 0.0F) + 1.0e-5F) : 0.0F;
    }
    const std::size_t desc_bytes = lc * kActionWidth;
    for (std::size_t k = 0U; k < bk; ++k) {
        for (int r = 0; r < 4; ++r) {
            const auto ur = static_cast<std::size_t>(r);
            const float dz = h_priv_v4[k * 4U + ur];
            h_vrpo_base[k * 4U + ur] = (std::isfinite(dz) ? dz : 0.0F) + log_qk[ur];
        }
        h_vrpo_off[k] = static_cast<std::uint32_t>(k * lc);
        h_vrpo_lc[k] = static_cast<std::uint8_t>(re.lc);
        std::copy_n(re.raw_desc.data(), desc_bytes, h_vrpo_desc.data() + k * desc_bytes);
    }
    cp_async(
        d_vrpo_base_logits,
        h_vrpo_base.data(),
        bk * 4U * sizeof(float),
        cudaMemcpyHostToDevice,
        stream
    );
    cp_async(d_vrpo_desc, h_vrpo_desc.data(), bk * desc_bytes, cudaMemcpyHostToDevice, stream);
    cp_async(
        d_vrpo_off,
        h_vrpo_off.data(),
        bk * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice,
        stream
    );
    cp_async(d_vrpo_lc, h_vrpo_lc.data(), bk, cudaMemcpyHostToDevice, stream);

    kernels::V71VrpoQHeadConfig qcfg{};
    qcfg.batch = max_k;
    qcfg.cand_cap = static_cast<int>(total_qa);
    qcfg.priv_dim = kPrivFeatDim;
    qcfg.act_dim = kActionWidth;
    qcfg.rank = vrpo_rank;
    qcfg.ppo_lambda = ppo_lambda;
    qcfg.ppo_lambda_lg = -1.0F;
    qcfg.use_sigma_sp_centered = false;

    kernels::V71VrpoQHeadViews qv{};
    qv.priv_f32 = d_priv_feat_f32;
    qv.desc_i8 = d_vrpo_desc;
    qv.offsets = d_vrpo_off;
    qv.legal_count = d_vrpo_lc;
    qv.w_priv = d_vrpo_ema;
    qv.w_act = d_vrpo_ema + vrpo_off_w_act;
    qv.u_priv = (vrpo_rank > 0) ? (d_vrpo_ema + vrpo_off_u_priv) : nullptr;
    qv.u_act = (vrpo_rank > 0) ? (d_vrpo_ema + vrpo_off_u_act) : nullptr;
    qv.bias = d_vrpo_ema + vrpo_off_bias;
    qv.base_logits_v4 = d_vrpo_base_logits;
    qv.q_pred_out = d_vrpo_q_pred;
    kernels::launch_v71_vrpo_q_head_fwd(qcfg, qv, stream);
    cp_async(
        h_vrpo_q.data(),
        d_vrpo_q_pred,
        total_qa * sizeof(float),
        cudaMemcpyDeviceToHost,
        stream
    );
    cuda_check(cudaStreamSynchronize(stream), "r1 vrpo q d2h sync");
}

std::vector<float> V71Rung1SearchRunner::Impl::eval_magnet_root_logp(int lc) {
    if (!magnet_model || lc <= 0) {
        return {};
    }
    roll_ws.bind_for(*magnet_model);
    V71ForwardInputs mfi{};
    mfi.tokens_f32 = root_gv.dst_tok_f32;
    mfi.desc_i8 = root_gv.dst_desc;
    mfi.offsets = root_gv.dst_off;
    mfi.legal_count = root_gv.dst_lc;
    mfi.batch = 1;
    mfi.total_cands = lc;
    mfi.cand_cap = lc;
    mfi.expect_backward = false;
    mfi.run_critic = false;
    mfi.run_value_hl = false;
    V71ForwardOutputs mfo{};
    mfo.logits_out = d_root_logits;
    runner.forward(*magnet_model, roll_ws.workspace(), mfi, mfo, stream);
    std::vector<float> h_mz(static_cast<std::size_t>(lc), 0.0F);
    cp_async(
        h_mz.data(),
        d_root_logits,
        h_mz.size() * sizeof(float),
        cudaMemcpyDeviceToHost,
        stream
    );
    cuda_check(cudaStreamSynchronize(stream), "r1 magnet d2h sync");
    return log_softmax_vec(h_mz);
}

void V71Rung1SearchRunner::Impl::stage_ready_priv_leaves(
    const std::vector<std::pair<int, int>>& ready_r_sl,
    std::vector<int>& priv_lanes
) {
    if (ready_r_sl.empty()) {
        return;
    }
    const auto nr = static_cast<int>(ready_r_sl.size());
    const auto dst_offset = static_cast<int>(priv_lanes.size());
    for (int i = 0; i < nr; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        h_ready_r[ui] = ready_r_sl[ui].first;
        h_ready_sl[ui] = ready_r_sl[ui].second;
        priv_lanes.push_back(ready_r_sl[ui].second);
    }
    mahcu::PrivBeliefV71Views pv{};
    pv.priv_f32 = d_roll_priv_f32;
    tiled_batch.extract_v71_priv_and_belief_async(pv, stream);
    cp_async(
        d_ready_r,
        h_ready_r.data(),
        static_cast<std::size_t>(nr) * sizeof(int),
        cudaMemcpyHostToDevice,
        stream
    );
    cp_async(
        d_ready_sl,
        h_ready_sl.data(),
        static_cast<std::size_t>(nr) * sizeof(int),
        cudaMemcpyHostToDevice,
        stream
    );
    kernels::V71StagePrivLeavesViews sv{};
    sv.src_r = d_ready_r;
    sv.src_sl = d_ready_sl;
    sv.src_tok = roll_gv.dst_tok_f32;
    sv.src_priv = d_roll_priv_f32;
    sv.dst_tok = d_priv_tok_f32;
    sv.dst_priv = d_priv_feat_f32;
    sv.n_ready = nr;
    sv.dst_offset = dst_offset;
    sv.tok_floats = static_cast<int>(kTokFloats);
    sv.priv_dim = static_cast<int>(kPrivFeatDim);
    kernels::launch_v71_stage_priv_leaves(sv, stream);
}

void V71Rung1SearchRunner::Impl::eval_staged_priv_leaves(
    const std::vector<int>& priv_lanes,
    const std::array<float, 4>& qk_start,
    float ppo_lambda,
    float public_leaf_blend,
    std::vector<float>& lane_util
) {
    if (priv_lanes.empty()) {
        return;
    }
    const auto np = static_cast<int>(priv_lanes.size());
    const float w_pub = std::clamp(public_leaf_blend, 0.0F, 1.0F);
    const float w_priv = 1.0F - w_pub;
    std::vector<float> u_priv(priv_lanes.size(), 0.0F);
    if (w_priv > 0.0F) {
        roll_ws.bind_for(*priv);
        V71ForwardInputs pfi{};
        pfi.tokens_f32 = d_priv_tok_f32;
        pfi.priv_feats_f32 = d_priv_feat_f32;
        pfi.batch = np;
        pfi.expect_backward = false;
        pfi.run_critic = true;
        pfi.run_value_hl = false;
        V71ForwardOutputs pfo{};
        pfo.value_4c_out = d_priv_v4_out;
        runner.forward(*priv, roll_ws.workspace(), pfi, pfo, stream);
        cp_async(
            h_priv_v4.data(),
            d_priv_v4_out,
            static_cast<std::size_t>(np) * 4U * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 priv sync");
        for (std::size_t i = 0U; i < priv_lanes.size(); ++i) {
            const std::array<float, 4> p4 = residual_softmax4(h_priv_v4.data() + i * 4U, qk_start);
            u_priv[i] = p4_util_10d(p4, ppo_lambda);
        }
    }
    if (w_pub > 0.0F) {
        roll_ws.bind_for(*actor);
        V71ForwardInputs afi{};
        afi.tokens_f32 = d_priv_tok_f32;
        afi.priv_feats_f32 = nullptr;
        afi.batch = np;
        afi.expect_backward = false;
        afi.run_critic = true;
        afi.run_value_hl = false;
        V71ForwardOutputs afo{};
        afo.value_4c_out = d_priv_v4_out;
        runner.forward(*actor, roll_ws.workspace(), afi, afo, stream);
        cp_async(
            h_priv_v4.data(),
            d_priv_v4_out,
            static_cast<std::size_t>(np) * 4U * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 pub leaf sync");
        const std::array<float, 4> no_res{0.0F, 0.0F, 0.0F, 0.0F};
        for (std::size_t i = 0U; i < priv_lanes.size(); ++i) {
            const std::array<float, 4> p4 = residual_softmax4(h_priv_v4.data() + i * 4U, no_res);
            const float up = p4_util_10d(p4, ppo_lambda);
            lane_util[static_cast<std::size_t>(priv_lanes[i])] = w_priv * u_priv[i] + w_pub * up;
        }
    } else {
        for (std::size_t i = 0U; i < priv_lanes.size(); ++i) {
            lane_util[static_cast<std::size_t>(priv_lanes[i])] = u_priv[i];
        }
    }
}

int V71Rung1SearchRunner::Impl::score_settled_rollout_lanes(
    int total_b,
    int hero,
    int root_round,
    int root_honba,
    float ppo_lambda,
    std::vector<std::uint8_t>& lane_scored,
    std::vector<float>& lane_util
) const {
    int newly_scored = 0;
    for (int l = 0; l < total_b; ++l) {
        const auto ul = static_cast<std::size_t>(l);
        if (lane_scored[ul] != 0U) {
            continue;
        }
        const mahcu::LaneRolloutMeta& lm = h_lane_meta[ul];
        if (lm.done != 0U) {
            const V71KyokuState ks_end = kyoku_state_from_lane_meta(lm);
            const int rk = oorasu_rank_of_seat(ks_end.scores, ks_end.init_wind, hero);
            lane_util[ul] = rank_util_10d(rk, ppo_lambda);
            lane_scored[ul] = 1U;
            ++newly_scored;
        } else if (
            static_cast<int>(lm.round) != root_round || static_cast<int>(lm.honba) != root_honba
        ) {
            const std::array<float, 4> p4 = oorasu.lookup_p4(kyoku_state_from_lane_meta(lm), hero);
            lane_util[ul] = p4_util_10d(p4, ppo_lambda);
            lane_scored[ul] = 1U;
            ++newly_scored;
        }
    }
    return newly_scored;
}

void V71Rung1SearchRunner::Impl::add_vrpo_shortlist_boost(
    const RootEvalOut& re,
    float tau_search,
    std::vector<float>& shortlist_logits
) const {
    const auto k_sz = static_cast<std::size_t>(max_k);
    const auto lc_sz = static_cast<std::size_t>(re.lc);
    const float tau = std::max(tau_search, 1.0e-3F);
    double q0_sum = 0.0;
    for (std::size_t k = 0U; k < k_sz; ++k) {
        q0_sum += static_cast<double>(h_vrpo_q[k * lc_sz + static_cast<std::size_t>(re.top1)]);
    }
    const double q0_mean = q0_sum / static_cast<double>(k_sz);
    for (std::size_t c = 0U; c < lc_sz; ++c) {
        double q_sum = 0.0;
        for (std::size_t k = 0U; k < k_sz; ++k) {
            q_sum += static_cast<double>(h_vrpo_q[k * lc_sz + c]);
        }
        const auto dq = static_cast<float>(q_sum / static_cast<double>(k_sz) - q0_mean);
        shortlist_logits[c] += dq / tau;
    }
}

int V71Rung1SearchRunner::Impl::select_vrpo_only_action(
    const mahcu::State& root,
    int hero,
    const RootEvalOut& re,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    const auto k_sz = static_cast<std::size_t>(max_k);
    const auto lc_sz = static_cast<std::size_t>(re.lc);
    if (lc_sz == 0U || re.top1 < 0 || std::cmp_greater_equal(re.top1, lc_sz)) {
        return re.top1;
    }
    const std::vector<float> sir_w = compute_sir_riichi_weights(root, hero, max_k, cfg, stats);
    std::vector<int> all_cands(lc_sz);
    std::ranges::iota(all_cands, 0);
    std::iter_swap(all_cands.begin(), all_cands.begin() + re.top1);
    std::vector<float> lane_util(lc_sz * k_sz, 0.0F);
    for (std::size_t a = 0U; a < lc_sz; ++a) {
        const auto orig_k = static_cast<std::size_t>(all_cands[a]);
        for (std::size_t k = 0U; k < k_sz; ++k) {
            lane_util[a * k_sz + k] = h_vrpo_q[k * lc_sz + orig_k];
        }
    }
    return select_god_equation_sparta(
        re.raw_logits,
        {},
        all_cands,
        lane_util,
        max_k,
        sir_w,
        1,
        max_k,
        1,
        cfg,
        stats
    );
}

bool V71Rung1SearchRunner::Impl::try_load_pondered_worlds(
    std::uint32_t ponder_slot,
    const mahcu::State& root,
    int hero,
    std::uint64_t seed,
    V71Rung1SearchStats& stats
) {
    if (ponder_slot == V71Rung1SearchRunner::kUnsetPonderSlot) {
        return false;
    }
    const auto it = ponder_slots.find(ponder_slot);
    if (it == ponder_slots.end() || !it->second.valid || it->second.worlds.num_worlds != max_k) {
        return false;
    }
    V71BeliefSampleResult adapted{};
    const int surv =
        adapt_v71_pondered_worlds(root, hero, it->second.key, it->second.worlds, seed, adapted);
    it->second.valid = false;
    if (surv < 0) {
        return false;
    }
    sampled = std::move(adapted);
    upload_and_inject_sampled_worlds(root, hero, max_k);
    ++stats.ponder_hits;
    return true;
}

int V71Rung1SearchRunner::Impl::run_ponder_step(
    std::uint32_t slot,
    const mahcu::State& pub_state,
    int mcmc_steps,
    std::uint64_t seed,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    if (max_k < 4 || mcmc_steps <= 0 || tables_ptr == nullptr) {
        return 0;
    }
    const int hero = static_cast<int>(pub_state.current_player) & 3;
    mahcu::State probe = pub_state;
    bool any_legal = false;
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        if (probe.legal_action_mask[a] != 0) {
            any_legal = true;
            break;
        }
    }
    if (!any_legal) {
        probe.legal_action_mask[mahcu::kActionPass] = 1;
        probe.players.legal_action_mask[hero][mahcu::kActionPass] = 1;
    }
    const RootEvalOut re = eval_root_with_beliefs(probe, hero, /*is_all_last=*/false);
    const V71PonderSlotKey cur_key = make_v71_ponder_key(pub_state, hero);
    PonderSlotState& ps = ponder_slots[slot];
    const bool same_state = ps.valid && ps.worlds.num_worlds == max_k &&
        ps.key.hero_seat == cur_key.hero_seat && ps.key.round == cur_key.round &&
        ps.key.honba == cur_key.honba && ps.key.live_wall == cur_key.live_wall &&
        ps.key.total_discards == cur_key.total_discards &&
        ps.key.total_melds == cur_key.total_melds && ps.key.dora_len == cur_key.dora_len &&
        ps.key.riichi_mask == cur_key.riichi_mask && ps.key.river_hash == cur_key.river_hash &&
        ps.key.hero_hand37 == cur_key.hero_hand37;
    if (same_state) {
        sampled = ps.worlds;
    } else {
        sample_v71_belief_worlds_host(
            pub_state,
            hero,
            re.has_beliefs ? re.b1.data() : nullptr,
            re.has_beliefs ? re.b2a.data() : nullptr,
            re.has_beliefs ? re.b2b.data() : nullptr,
            max_k,
            seed,
            sampled
        );
        ps.sweeps = 0;
    }
    V71Rung1SearchConfig pcfg = cfg;
    pcfg.mcmc_steps = mcmc_steps;
    pcfg.mcmc_tedashi = true;
    pcfg.mcmc_anchor_frac = std::clamp(cfg.mcmc_anchor_frac, 0.0F, 0.5F);
    refine_worlds_mcmc(pub_state, hero, re, seed, max_k, pcfg, stats);
    ps.key = cur_key;
    ps.worlds = sampled;
    ps.sweeps += mcmc_steps;
    ps.valid = true;
    ++stats.ponder_steps;
    return ps.sweeps;
}

}  // namespace hydra3::v71
