#pragma once

#include "mahcu_tpu_belief_search.hpp"
#include "nb_common.hpp"
#include "nb_views.hpp"

namespace hydra3::tpu_nb {

inline nb::dict sampled_worlds_to_dict(const hydra3::tpu_host::SampledWorldsResult& r) {
    const auto ku = static_cast<std::size_t>(r.K);
    nb::dict d;
    d["worlds_4x37"] = copy_ptr_nd(r.worlds_4x37.data(), r.worlds_4x37.size(), {ku, 4U, 37U});
    d["world_valid"] = copy_ptr_nd(r.world_valid.data(), r.world_valid.size(), {ku});
    d["sampled_waits"] = copy_ptr_nd(r.sampled_waits.data(), r.sampled_waits.size(), {ku, 3U});
    std::int32_t u37[37];
    std::int32_t z4[4];
    for (int i = 0; i < 37; ++i) {
        u37[i] = static_cast<std::int32_t>(r.unseen_37[i]);
    }
    for (int i = 0; i < 4; ++i) {
        z4[i] = static_cast<std::int32_t>(r.zone_sz[i]);
    }
    d["unseen_37"] = copy_ptr_nd(u37, 37U, {37U});
    d["zone_sz"] = copy_ptr_nd(z4, 4U, {4U});
    d["riichi_mask"] = nb::int_(r.riichi_mask);
    return d;
}

inline nb::dict priv_and_dealin_to_dict(const hydra3::tpu_host::WorldsPrivAndDealInResult& r) {
    const auto ku = static_cast<std::size_t>(r.K);
    nb::dict d;
    d["priv_extra_u16"] = view_nd(r.priv_extra_u16, {ku, 39U, 16U});
    d["deal_in_prob"] = copy_ptr_nd(r.deal_in_prob, 34U, {34U});
    d["expected_ron_pts"] = copy_ptr_nd(r.expected_ron_pts, 34U, {34U});
    d["expected_ron_pts_red5"] = copy_ptr_nd(r.expected_ron_pts_red5, 3U, {3U});
    d["opp_ron_prob"] = copy_ptr_nd(&r.opp_ron_prob[0][0], 102U, {34U, 3U});
    d["ron_util_delta"] = copy_ptr_nd(r.ron_util_delta, 34U, {34U});
    d["ron_util_delta_red5"] = copy_ptr_nd(r.ron_util_delta_red5, 3U, {3U});
    d["valid_worlds"] = nb::int_(r.valid_worlds);
    return d;
}

inline nb::dict repair_validate_batch_to_dict(
    const hydra3::tpu_host::RepairValidateRiichiBatchResult& r
) {
    const auto gu = static_cast<std::size_t>(r.G);
    const auto ku = static_cast<std::size_t>(r.K);
    nb::dict d;
    d["worlds_4x37"] = view_nd_or_empty(r.worlds_4x37, {gu, ku, 4U, 37U});
    d["world_valid"] = view_nd_or_empty(r.world_valid, {gu, ku});
    d["raw_riichi_invalid"] = nb::int_(r.raw_riichi_invalid);
    d["furiten_penalty"] = view_nd_or_empty(r.furiten_penalty, {gu, ku});
    return d;
}

inline nb::dict inject_worlds_batch_to_dict(const hydra3::tpu_host::InjectWorldsBatchResult& r) {
    const auto gu = static_cast<std::size_t>(r.G);
    const auto ku = static_cast<std::size_t>(r.K);
    const std::size_t pe_k = (r.priv_extra_u16.count > 0U) ? ku : 0U;
    nb::dict d;
    d["priv_extra_u16"] = view_nd_or_empty(r.priv_extra_u16, {gu, pe_k, 39U, 16U});
    d["deal_in_prob"] = view_nd_or_empty(r.deal_in_prob, {gu, 34U});
    d["expected_ron_pts"] = view_nd_or_empty(r.expected_ron_pts, {gu, 34U});
    d["ron_util_delta"] = view_nd_or_empty(r.ron_util_delta, {gu, 34U});
    d["ron_util_delta_red5"] = view_nd_or_empty(r.ron_util_delta_red5, {gu, 3U});
    d["oorasu_ron_ev"] = view_nd_or_empty(r.oorasu_ron_ev, {gu, 34U});
    return d;
}

inline nb::dict live_wall_le3_batch_to_dict(const hydra3::tpu_host::LiveWallLe3BatchResult& r) {
    const auto gu = static_cast<std::size_t>(r.G);
    const auto ku = static_cast<std::size_t>(r.K);
    nb::dict d;
    d["is_active"] = view_nd_or_empty(r.is_active, {gu});
    d["live_wall"] = view_nd_or_empty(r.live_wall, {gu});
    d["action_util"] = view_nd_or_empty(r.action_util, {gu, ku, 32U});
    d["mean_util"] = view_nd_or_empty(r.mean_util, {gu, 32U});
    d["action_delta"] = view_nd_or_empty(r.action_delta, {gu, 32U});
    d["best_cand_idx"] = view_nd_or_empty(r.best_cand_idx, {gu});
    d["keiten_tenpai_mask"] = view_nd_or_empty(r.keiten_tenpai_mask, {gu, 32U});
    return d;
}

inline nb::dict sampled_worlds_batch_to_dict(const hydra3::tpu_host::SampleWorldsBatchResult& r) {
    const auto gu = static_cast<std::size_t>(r.G);
    const auto ku = static_cast<std::size_t>(r.K);
    nb::dict d;
    d["worlds_4x37"] = view_nd_or_empty(r.worlds_4x37, {gu, ku, 4U, 37U});
    d["world_valid"] = view_nd_or_empty(r.world_valid, {gu, ku});
    d["log_lik_delta"] = view_nd_or_empty(r.log_lik_delta, {gu, ku});
    d["riichi_mask"] = view_nd_or_empty(r.riichi_mask, {gu});
    d["zone_sz"] = view_nd_or_empty(r.zone_sz, {gu, 4U});
    d["unseen_37"] = view_nd_or_empty(r.unseen_37, {gu, 37U});
    d["raw_riichi_invalid"] = nb::int_(r.raw_riichi_invalid);
    return d;
}

inline nb::dict extract_true_worlds_batch_to_dict(
    const hydra3::tpu_host::ExtractTrueWorldsBatchResult& r
) {
    const auto gu = static_cast<std::size_t>(r.G);
    nb::dict d;
    d["worlds_4x37"] = view_nd_or_empty(r.worlds_4x37, {gu, 1U, 4U, 37U});
    d["world_valid"] = view_nd_or_empty(r.world_valid, {gu, 1U});
    return d;
}

inline nb::dict true_ron_settlement_batch_to_dict(
    const hydra3::tpu_host::TrueRonSettlementBatchResult& r
) {
    const auto gu = static_cast<std::size_t>(r.G);
    nb::dict d;
    d["ron_tier_u8"] = view_nd_or_empty(r.ron_tier_u8, {gu, 3U, 34U});
    d["ron_pts_f32"] = view_nd_or_empty(r.ron_pts_f32, {gu, 3U, 34U});
    d["opp_is_dealer_u8"] = view_nd_or_empty(r.opp_is_dealer_u8, {gu, 3U});
    d["opp_is_riichi_u8"] = view_nd_or_empty(r.opp_is_riichi_u8, {gu, 3U});
    d["valid_u8"] = view_nd_or_empty(r.valid_u8, {gu});
    return d;
}

inline nb::dict safebayes_riichi_batch_to_dict(
    const hydra3::tpu_host::SafeBayesRiichiBatchResult& r
) {
    const auto nu = static_cast<std::size_t>(r.n_items);
    const auto gu = static_cast<std::size_t>(r.G);
    const auto ku = static_cast<std::size_t>(r.K);
    const auto evu = static_cast<std::size_t>(r.max_events);
    nb::dict d;
    d["n_items"] = nb::int_(r.n_items);
    d["tok_pad128_u16"] = view_nd_or_empty(r.tok_pad128_u16, {nu, 39U, 128U});
    d["events_u32"] = view_nd_or_empty(r.events_u32, {nu, evu});
    d["event_lens"] = view_nd_or_empty(r.event_lens, {nu});
    d["desc_bk"] = view_nd_or_empty(r.desc_bk, {nu, 32U, 16U});
    d["legal_counts"] = view_nd_or_empty(r.legal_counts, {nu});
    if (hydra3::tpu_host::wire_has_tok_ext(r.wire_version)) {
        d["tok_ext_u16"] = view_nd_or_empty(
            r.tok_ext_u16,
            {nu, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)}
        );
    }
    if (hydra3::tpu_host::wire_has_cand_feat(r.wire_version)) {
        d["cand_feat_u16"] = view_nd_or_empty(
            r.cand_feat_u16,
            {nu, 32U, static_cast<std::size_t>(mahcu::kCandFeatColsV73)}
        );
    }
    d["item_g"] = view_nd_or_empty(r.item_g, {nu});
    d["item_k"] = view_nd_or_empty(r.item_k, {nu});
    d["target_c_idx"] = view_nd_or_empty(r.target_c_idx, {nu});
    d["has_riichi_mask"] = view_nd_or_empty(r.has_riichi_mask, {gu});
    d["post_tR_furiten_pen"] = view_nd_or_empty(r.post_tR_furiten_pen, {gu, ku});
    return d;
}

}  // namespace hydra3::tpu_nb
