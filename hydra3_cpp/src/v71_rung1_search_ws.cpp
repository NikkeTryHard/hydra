#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v71/checkpoint.hpp"
#include "v71_rung1_search_internal.hpp"

namespace hydra3::v71 {

using rung1_detail::compute_rung1_max_b;
using rung1_detail::convert_oorasu_meta;
using rung1_detail::cp_async;
using rung1_detail::kDescKindCallFirst;
using rung1_detail::kDescKindCallLast;
using rung1_detail::kDescKindRiichi;
using rung1_detail::kDescKindRon;
using rung1_detail::kDescKindTsumo;
using rung1_detail::kMaxCandPerDec;
using rung1_detail::kTokFloats;
using rung1_detail::RootEvalOut;

namespace {

[[nodiscard]] V71OorasuOptions apply_rules_to_oorasu_opt(
    V71OorasuOptions o,
    const V71Rung1SearchConfig& cfg
) noexcept {
    o.rules = cfg.rules;
    o.round_limit = cfg.round_limit;
    return o;
}

[[nodiscard]] V71OorasuDecisionMeta enrich_oorasu_meta(
    V71OorasuDecisionMeta dst,
    const mahcu::State& root,
    int hero
) noexcept {
    std::uint8_t rii_mask = 0U;
    const int hero_s = hero & 3;
    for (int p = 0; p < 4; ++p) {
        if (p != hero_s && root.players.riichi[p] != 0) {
            rii_mask |= static_cast<std::uint8_t>(1U << static_cast<unsigned int>(p));
        }
    }
    dst.opp_riichi_mask = rii_mask;
    if (root.round.round_limit > 0) {
        dst.round_limit = static_cast<std::int8_t>(root.round.round_limit);
    }
    return dst;
}

}  // namespace

V71Rung1SearchRunner::Impl::Impl(
    const mahcu::Tables& tables,
    const V71PolicyParams& actor_in,
    const V71PolicyParams* priv_in,
    const V71Rung1SearchConfig& cfg,
    cudaStream_t stream_in
)
    : tables_ptr(&tables),
      actor(&actor_in),
      priv(priv_in),
      stream(stream_in),
      max_k(std::max(1, cfg.num_worlds)),
      max_m(
          (cfg.enable_1orbit_rollout && priv_in != nullptr) ? std::max(1, cfg.max_candidates) : 1
      ),
      max_b(compute_rung1_max_b(max_k, max_m, cfg, priv_in != nullptr)),
      roll_act_cap(max_b * kMaxLegalCandsV71),
      root_ws(
          actor_in.config(),
          1,
          static_cast<int>(kMaxCandPerDec),
          cfg.precision,
          cfg.prefer_bf16_vbank
      ),
      roll_ws(
          actor_in.config(),
          max_b,
          roll_act_cap,
          cfg.precision,
          priv_in != nullptr,
          cfg.prefer_bf16_vbank
      ),
      oorasu(apply_rules_to_oorasu_opt(make_oorasu_opt(cfg), cfg), 16),
      root_batch(tables, make_eng_cfg(), 1, 0x524F4F54ULL),
      worlds_batch(tables, make_eng_cfg(), max_k, 0x574F524CULL),
      tiled_batch(tables, make_eng_cfg(), max_b, 0x54494C45ULL),
      h_bcur_pin(3U),
      h_lane_meta(static_cast<std::size_t>(max_b)),
      h_ready_r(static_cast<std::size_t>(max_b)),
      h_ready_sl(static_cast<std::size_t>(max_b)),
      h_roll_slot(static_cast<std::size_t>(max_b)),
      h_roll_off(static_cast<std::size_t>(max_b)),
      h_roll_lc(static_cast<std::size_t>(max_b)),
      h_roll_desc(static_cast<std::size_t>(roll_act_cap) * kActionWidth),
      h_roll_logits(static_cast<std::size_t>(roll_act_cap)),
      h_roll_actions(static_cast<std::size_t>(max_b)),
      h_priv_v4(static_cast<std::size_t>(max_b) * 4U) {
    if (actor_in.precision() != cfg.precision) {
        throw std::invalid_argument("V71Rung1SearchRunner: actor precision mismatch");
    }
    if (priv_in != nullptr && priv_in->precision() != cfg.precision) {
        throw std::invalid_argument("V71Rung1SearchRunner: priv_critic precision mismatch");
    }
    allocate_arena_views();
    load_aux_models(cfg);
    cuda_check(cudaStreamSynchronize(stream), "v71 rung1 init sync");
}

void V71Rung1SearchRunner::Impl::allocate_arena_views() {
    const auto bk = static_cast<std::size_t>(max_k);
    const auto bb = static_cast<std::size_t>(max_b);
    const auto ra = static_cast<std::size_t>(roll_act_cap);

    ArenaPlanner p;
    const std::size_t o_rtok_u16 = p.reserve<std::uint16_t>(kTokFloats + 2U, 64U);
    const std::size_t o_rdesc = p.reserve<std::int8_t>(kMaxCandPerDec * kActionWidth * 2U, 64U);
    const std::size_t o_ru32 = p.reserve<std::uint32_t>(16U, 64U);
    const std::size_t o_ru8 = p.reserve<std::uint8_t>(16U, 64U);
    const std::size_t o_rf32 =
        p.reserve<float>(kTokFloats + kMaxCandPerDec + 34U * 4U + 3U + 3U * 34U, 64U);
    const std::size_t o_ometa = p.reserve<mahcu::MahcuOorasuMeta>(1U, 64U);

    const std::size_t o_oh = p.reserve<std::uint8_t>(bk * 3U * 34U, 64U);
    const std::size_t o_oa = p.reserve<std::uint8_t>(bk * 3U * 3U, 64U);
    const std::size_t o_wb = p.reserve<std::uint8_t>(bk * 34U, 64U);
    const std::size_t o_wa = p.reserve<std::uint8_t>(bk * 3U, 64U);
    const std::size_t o_ws = p.reserve<std::uint64_t>(bk, 64U);
    const std::size_t o_dt = p.reserve<mahcu::DealInTable34>(1U, 64U);

    const std::size_t o_btok_u16 = p.reserve<std::uint16_t>(bb * (kTokFloats + 1U), 64U);
    const std::size_t o_bdesc = p.reserve<std::int8_t>(ra * kActionWidth * 2U, 64U);
    const std::size_t o_bu32 = p.reserve<std::uint32_t>(bb * 3U + 12U, 64U);
    const std::size_t o_bu8 = p.reserve<std::uint8_t>(bb * 5U, 64U);
    const std::size_t o_bact = p.reserve<mahcu::i32>(bb, 64U);
    const std::size_t o_bf32 = p.reserve<float>(bb * kTokFloats + ra + bb * kPrivFeatDim, 64U);
    const std::size_t o_pf32 = p.reserve<float>(bb * kTokFloats + bb * kPrivFeatDim + bb * 4U, 64U);
    const std::size_t o_lmeta = p.reserve<mahcu::LaneRolloutMeta>(bb, 64U);
    const std::size_t o_ridx = p.reserve<int>(bb * 2U, 64U);

    arena.allocate(p.total_bytes(256U));
    arena.zero_async(stream);

    auto* rt16 = arena.at<std::uint16_t>(o_rtok_u16);
    auto* rdi8 = arena.at<std::int8_t>(o_rdesc);
    auto* ru32 = arena.at<std::uint32_t>(o_ru32);
    auto* ru8 = arena.at<std::uint8_t>(o_ru8);
    auto* rf32 = arena.at<float>(o_rf32);
    root_turn.tokens = rt16;
    root_turn.slot = rt16 + kTokFloats;
    d_root_slot0 = rt16 + kTokFloats + 1U;
    root_turn.desc_i8 = rdi8;
    root_turn.offsets = ru32;
    root_turn.d_dec_cursor = ru32 + 4U;
    root_turn.d_act_cursor = ru32 + 5U;
    root_turn.d_turn_active = ru32 + 6U;
    d_root_idx = ru32 + 7U;
    d_root_row0 = ru32 + 8U;
    d_oorasu_any = ru32 + 9U;
    root_turn.legal_count = ru8;
    root_turn.seat = ru8 + 1U;
    root_turn.step_flags = ru8 + 2U;
    root_turn.round_id = ru8 + 3U;
    d_root_seat0 = ru8 + 4U;
    root_turn.cap_dec = 1U;
    root_turn.cap_act = static_cast<std::uint32_t>(kMaxCandPerDec);

    root_gv.row_idx = d_root_idx;
    root_gv.src_tok = root_turn.tokens;
    root_gv.src_desc = root_turn.desc_i8;
    root_gv.src_off = root_turn.offsets;
    root_gv.src_lc = root_turn.legal_count;
    root_gv.dst_tok_f32 = rf32;
    root_gv.dst_desc = rdi8 + kMaxCandPerDec * kActionWidth;
    root_gv.dst_off = ru32 + 1U;
    root_gv.dst_lc = ru8 + 5U;
    root_gv.dst_total_cands = ru32 + 10U;
    root_gv.dst_overflow_cnt = ru32 + 11U;

    d_root_logits = rf32 + kTokFloats;
    d_b1_logits = d_root_logits + kMaxCandPerDec;
    d_b2a_logits = d_b1_logits + 34U * 4U;
    d_b2b_logits = d_b2a_logits + 3U;
    d_oorasu_meta = arena.at<mahcu::MahcuOorasuMeta>(o_ometa);

    d_opp_hands = arena.at<std::uint8_t>(o_oh);
    d_opp_aka = arena.at<std::uint8_t>(o_oa);
    d_wall_bag = arena.at<std::uint8_t>(o_wb);
    d_wall_aka = arena.at<std::uint8_t>(o_wa);
    d_world_seeds = arena.at<std::uint64_t>(o_ws);
    d_dealin = arena.at<mahcu::DealInTable34>(o_dt);

    auto* bt16 = arena.at<std::uint16_t>(o_btok_u16);
    auto* bdi8 = arena.at<std::int8_t>(o_bdesc);
    auto* bu32 = arena.at<std::uint32_t>(o_bu32);
    auto* bu8 = arena.at<std::uint8_t>(o_bu8);
    auto* bf32 = arena.at<float>(o_bf32);
    roll_turn.tokens = bt16;
    roll_turn.slot = bt16 + bb * kTokFloats;
    roll_turn.desc_i8 = bdi8;
    roll_turn.offsets = bu32;
    d_seq_idx = bu32 + bb;
    roll_turn.d_dec_cursor = bu32 + bb * 3U;
    roll_turn.d_act_cursor = roll_turn.d_dec_cursor + 1U;
    roll_turn.d_turn_active = roll_turn.d_dec_cursor + 2U;
    roll_turn.legal_count = bu8;
    roll_turn.seat = bu8 + bb;
    roll_turn.step_flags = bu8 + bb * 2U;
    roll_turn.round_id = bu8 + bb * 3U;
    roll_turn.cap_dec = static_cast<std::uint32_t>(max_b);
    roll_turn.cap_act = static_cast<std::uint32_t>(roll_act_cap);

    roll_gv.row_idx = d_seq_idx;
    roll_gv.src_tok = roll_turn.tokens;
    roll_gv.src_desc = roll_turn.desc_i8;
    roll_gv.src_off = roll_turn.offsets;
    roll_gv.src_lc = roll_turn.legal_count;
    roll_gv.dst_tok_f32 = bf32;
    roll_gv.dst_desc = bdi8 + ra * kActionWidth;
    roll_gv.dst_off = bu32 + bb * 2U;
    roll_gv.dst_lc = bu8 + bb * 4U;
    roll_gv.dst_total_cands = roll_turn.d_dec_cursor + 4U;
    roll_gv.dst_overflow_cnt = roll_turn.d_dec_cursor + 5U;

    d_roll_logits = bf32 + bb * kTokFloats;
    d_roll_priv_f32 = d_roll_logits + ra;
    d_roll_actions = arena.at<mahcu::i32>(o_bact);

    auto* pf32 = arena.at<float>(o_pf32);
    d_priv_tok_f32 = pf32;
    d_priv_feat_f32 = pf32 + bb * kTokFloats;
    d_priv_v4_out = d_priv_feat_f32 + bb * kPrivFeatDim;
    d_lane_meta = arena.at<mahcu::LaneRolloutMeta>(o_lmeta);
    d_ready_r = arena.at<int>(o_ridx);
    d_ready_sl = d_ready_r + bb;

    std::vector<std::uint32_t> seq(bb);
    std::ranges::iota(seq, 0U);
    cp_async(
        d_seq_idx,
        seq.data(),
        seq.size() * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice,
        stream
    );
}

void V71Rung1SearchRunner::Impl::load_aux_models(const V71Rung1SearchConfig& cfg) {
    if (!cfg.vrpo_q_ckpt.empty()) {
        load_vrpo_q_head(cfg.vrpo_q_ckpt);
    }
    if (!cfg.magnet_ckpt.empty()) {
        magnet_model = load_v71_checkpoint_new(cfg.magnet_ckpt, cfg.precision);
    }
    opp_models.reserve(cfg.opp_ckpts.size());
    for (const std::string& opp_path : cfg.opp_ckpts) {
        opp_models.push_back(load_v71_checkpoint_new(opp_path, cfg.precision));
    }
    hero_cont_ptrs.reserve(cfg.hero_cont_ckpts.size());
    for (const std::string& hc_path : cfg.hero_cont_ckpts) {
        const V71PolicyParams* shared = nullptr;
        for (std::size_t oi = 0U; oi < cfg.opp_ckpts.size(); ++oi) {
            if (cfg.opp_ckpts[oi] == hc_path) {
                shared = opp_models[oi].get();
                break;
            }
        }
        if (shared != nullptr) {
            hero_cont_ptrs.push_back(shared);
        } else {
            hero_cont_owned.push_back(load_v71_checkpoint_new(hc_path, cfg.precision));
            hero_cont_ptrs.push_back(hero_cont_owned.back().get());
        }
    }
}

namespace {

void populate_root_summary(RootEvalOut& out) {
    const int lc = out.lc;
    out.cand_act.resize(static_cast<std::size_t>(lc));
    out.cand_kind.resize(static_cast<std::size_t>(lc));
    for (int k = 0; k < lc; ++k) {
        const auto uk = static_cast<std::size_t>(k);
        out.cand_act[uk] =
            static_cast<int>(static_cast<std::uint8_t>(out.raw_desc[uk * kActionWidth]));
        out.cand_kind[uk] = static_cast<std::uint8_t>(out.raw_desc[uk * kActionWidth + 1U]);
        if (out.cand_kind[uk] == kDescKindRon || out.cand_kind[uk] == kDescKindTsumo) {
            out.can_win = true;
        }
        if (out.cand_kind[uk] == kDescKindRiichi ||
            (out.cand_kind[uk] >= kDescKindCallFirst && out.cand_kind[uk] <= kDescKindCallLast)) {
            out.has_call_or_riichi = true;
        }
        const float z = out.raw_logits[uk];
        if (std::isfinite(z)) {
            if (z > out.top1_z) {
                out.top2_z = out.top1_z;
                out.top1_z = z;
                out.top1 = k;
            } else if (z > out.top2_z) {
                out.top2_z = z;
            }
        }
    }
}

}  // namespace

V71OorasuDecisionMeta V71Rung1SearchRunner::Impl::extract_root_oorasu_only(
    const mahcu::State& root,
    int hero
) {
    root_batch.upload_state_broadcast_async(root, 1, stream);
    const std::uint32_t z32 = 0U;
    const std::uint16_t z16 = 0U;
    const auto hs8 = static_cast<std::uint8_t>(hero);
    cp_async(d_root_row0, &z32, sizeof(z32), cudaMemcpyHostToDevice, stream);
    cp_async(d_root_slot0, &z16, sizeof(z16), cudaMemcpyHostToDevice, stream);
    cp_async(d_root_seat0, &hs8, sizeof(hs8), cudaMemcpyHostToDevice, stream);
    cuda_check(cudaMemsetAsync(d_oorasu_any, 0, sizeof(std::uint32_t), stream), "r1 oorasu zero");
    root_batch.extract_v71_oorasu_meta_async(
        d_root_row0,
        d_root_slot0,
        d_root_seat0,
        1,
        d_oorasu_meta,
        d_oorasu_any,
        stream
    );
    mahcu::MahcuOorasuMeta h_ometa{};
    cp_async(&h_ometa, d_oorasu_meta, sizeof(h_ometa), cudaMemcpyDeviceToHost, stream);
    cuda_check(cudaStreamSynchronize(stream), "r1 oorasu only sync");
    return enrich_oorasu_meta(convert_oorasu_meta(h_ometa), root, hero);
}

RootEvalOut V71Rung1SearchRunner::Impl::hydrate_precomputed_root(
    const mahcu::State& root,
    int hero,
    bool is_all_last,
    bool need_root_tok,
    const V71PrecomputedRoot& pre
) {
    RootEvalOut out{};
    out.lc = pre.lc;
    out.has_beliefs = pre.has_beliefs;
    out.raw_logits = pre.raw_logits;
    out.raw_desc = pre.raw_desc;
    out.b1 = pre.b1;
    out.b2a = pre.b2a;
    out.b2b = pre.b2b;
    populate_root_summary(out);
    if (is_all_last) {
        out.ometa = extract_root_oorasu_only(root, hero);
    }
    if (need_root_tok && out.lc > 0) {
        root_batch.upload_state_broadcast_async(root, 1, stream);
        cuda_check(
            cudaMemsetAsync(root_turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
            "r1 mag root zero"
        );
        root_batch.encode_packet_v71_async(root_turn, stream);
        kernels::launch_v71_bc_gather_minibatch(
            {1, static_cast<int>(kTokFloats), static_cast<int>(kMaxCandPerDec)},
            root_gv,
            stream
        );
    }
    return out;
}

RootEvalOut V71Rung1SearchRunner::Impl::eval_root_with_beliefs(
    const mahcu::State& root,
    int hero,
    bool is_all_last
) {
    RootEvalOut out{};
    root_batch.upload_state_broadcast_async(root, 1, stream);
    cuda_check(
        cudaMemsetAsync(root_turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
        "r1 root zero"
    );
    root_batch.encode_packet_v71_async(root_turn, stream);

    std::array<std::uint32_t, 3> h_rcur{};
    cp_async(
        h_rcur.data(),
        root_turn.d_dec_cursor,
        3U * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost,
        stream
    );
    cuda_check(cudaStreamSynchronize(stream), "r1 root cur sync");
    const int lc = static_cast<int>(h_rcur[1]);
    if (h_rcur[0] == 0U || lc <= 0) {
        return out;
    }
    out.lc = lc;

    kernels::launch_v71_bc_gather_minibatch(
        {1, static_cast<int>(kTokFloats), static_cast<int>(kMaxCandPerDec)},
        root_gv,
        stream
    );
    V71ForwardInputs rfi{};
    rfi.tokens_f32 = root_gv.dst_tok_f32;
    rfi.desc_i8 = root_gv.dst_desc;
    rfi.offsets = root_gv.dst_off;
    rfi.legal_count = root_gv.dst_lc;
    rfi.batch = 1;
    rfi.total_cands = lc;
    rfi.cand_cap = lc;
    rfi.expect_backward = false;
    rfi.run_critic = false;
    rfi.run_value_hl = false;

    V71ForwardOutputs rfo{};
    rfo.logits_out = d_root_logits;
    out.has_beliefs = actor->config().enable_belief_heads;
    if (out.has_beliefs) {
        rfo.b1_logits_out = d_b1_logits;
        rfo.b2a_logits_out = d_b2a_logits;
        rfo.b2b_logits_out = d_b2b_logits;
    }
    runner.forward(*actor, root_ws, rfi, rfo, stream);

    out.raw_logits.assign(static_cast<std::size_t>(lc), 0.0F);
    out.raw_desc.assign(static_cast<std::size_t>(lc) * kActionWidth, 0);
    cp_async(
        out.raw_logits.data(),
        d_root_logits,
        out.raw_logits.size() * sizeof(float),
        cudaMemcpyDeviceToHost,
        stream
    );
    cp_async(
        out.raw_desc.data(),
        root_gv.dst_desc,
        out.raw_desc.size(),
        cudaMemcpyDeviceToHost,
        stream
    );
    if (out.has_beliefs) {
        cp_async(
            out.b1.data(),
            d_b1_logits,
            out.b1.size() * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cp_async(
            out.b2a.data(),
            d_b2a_logits,
            out.b2a.size() * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cp_async(
            out.b2b.data(),
            d_b2b_logits,
            out.b2b.size() * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
    }

    mahcu::MahcuOorasuMeta h_ometa{};
    if (is_all_last) {
        const std::uint32_t z32 = 0U;
        const std::uint16_t z16 = 0U;
        const auto hs8 = static_cast<std::uint8_t>(hero);
        cp_async(d_root_row0, &z32, sizeof(z32), cudaMemcpyHostToDevice, stream);
        cp_async(d_root_slot0, &z16, sizeof(z16), cudaMemcpyHostToDevice, stream);
        cp_async(d_root_seat0, &hs8, sizeof(hs8), cudaMemcpyHostToDevice, stream);
        cuda_check(
            cudaMemsetAsync(d_oorasu_any, 0, sizeof(std::uint32_t), stream),
            "r1 oorasu zero"
        );
        root_batch.extract_v71_oorasu_meta_async(
            d_root_row0,
            d_root_slot0,
            d_root_seat0,
            1,
            d_oorasu_meta,
            d_oorasu_any,
            stream
        );
        cp_async(&h_ometa, d_oorasu_meta, sizeof(h_ometa), cudaMemcpyDeviceToHost, stream);
    }
    cuda_check(cudaStreamSynchronize(stream), "r1 root d2h sync");
    out.ometa = enrich_oorasu_meta(convert_oorasu_meta(h_ometa), root, hero);
    populate_root_summary(out);
    return out;
}

void V71Rung1SearchRunner::Impl::upload_and_inject_sampled_worlds(
    const mahcu::State& root,
    int hero,
    int eff_k
) {
    worlds_batch.upload_state_broadcast_async(root, eff_k, stream);
    cp_async(
        d_opp_hands,
        sampled.opp_hands_3x34.data(),
        sampled.opp_hands_3x34.size(),
        cudaMemcpyHostToDevice,
        stream
    );
    cp_async(
        d_opp_aka,
        sampled.opp_aka_3x3.data(),
        sampled.opp_aka_3x3.size(),
        cudaMemcpyHostToDevice,
        stream
    );
    cp_async(
        d_wall_bag,
        sampled.wall_bag_34.data(),
        sampled.wall_bag_34.size(),
        cudaMemcpyHostToDevice,
        stream
    );
    cp_async(
        d_wall_aka,
        sampled.wall_aka_3.data(),
        sampled.wall_aka_3.size(),
        cudaMemcpyHostToDevice,
        stream
    );
    cp_async(
        d_world_seeds,
        sampled.world_seeds.data(),
        sampled.world_seeds.size() * sizeof(std::uint64_t),
        cudaMemcpyHostToDevice,
        stream
    );
    mahcu::BeliefWorldInjectViews iv{};
    iv.opp_hands_3x34 = d_opp_hands;
    iv.opp_aka_3x3 = d_opp_aka;
    iv.wall_bag_34 = d_wall_bag;
    iv.wall_aka_3 = d_wall_aka;
    iv.world_seeds = d_world_seeds;
    iv.hero_seat = hero;
    iv.num_worlds = eff_k;
    worlds_batch.inject_belief_worlds_async(iv, stream);
}

void V71Rung1SearchRunner::Impl::sample_crn_grouped_worlds(
    const mahcu::State& root,
    int hero,
    const RootEvalOut& re,
    std::uint64_t turn_seed,
    int cur_k,
    int n_groups
) {
    const int eff_k = std::clamp(cur_k, 1, max_k);
    const int g_n = std::clamp(n_groups, 1, eff_k);
    const int base_k = std::max(1, eff_k / g_n);
    V71BeliefSampleResult base{};
    sample_v71_belief_worlds_host(
        root,
        hero,
        re.has_beliefs ? re.b1.data() : nullptr,
        re.has_beliefs ? re.b2a.data() : nullptr,
        re.has_beliefs ? re.b2b.data() : nullptr,
        base_k,
        turn_seed,
        base
    );
    const auto ek = static_cast<std::size_t>(eff_k);
    sampled.num_worlds = eff_k;
    sampled.opp_hands_3x34.resize(ek * 3U * mahcu::kTileTypes);
    sampled.opp_aka_3x3.resize(ek * 3U * 3U);
    sampled.wall_bag_34.resize(ek * mahcu::kTileTypes);
    sampled.wall_aka_3.resize(ek * 3U);
    sampled.world_seeds.resize(ek);
    sampled.tenpai_worlds = base.tenpai_worlds;
    sampled.adapted_survivors = -1;
    for (int k = 0; k < eff_k; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        const auto bu = static_cast<std::size_t>(k % base_k);
        std::copy_n(
            base.opp_hands_3x34.data() + bu * 3U * mahcu::kTileTypes,
            3U * mahcu::kTileTypes,
            sampled.opp_hands_3x34.data() + ku * 3U * mahcu::kTileTypes
        );
        std::copy_n(
            base.opp_aka_3x3.data() + bu * 3U * 3U,
            3U * 3U,
            sampled.opp_aka_3x3.data() + ku * 3U * 3U
        );
        std::copy_n(
            base.wall_bag_34.data() + bu * mahcu::kTileTypes,
            mahcu::kTileTypes,
            sampled.wall_bag_34.data() + ku * mahcu::kTileTypes
        );
        std::copy_n(base.wall_aka_3.data() + bu * 3U, 3U, sampled.wall_aka_3.data() + ku * 3U);
        sampled.world_seeds[ku] = base.world_seeds[bu];
    }
    upload_and_inject_sampled_worlds(root, hero, eff_k);
}

}  // namespace hydra3::v71
