#pragma once

#include "mahcu_tpu_pool.hpp"
#include "nb_common.hpp"
#include "nb_views.hpp"

namespace hydra3::tpu_nb {

inline nb::dict imag_deal_batch_to_dict(const hydra3::tpu_host::ImagDealBatch& ib) {
    const std::size_t N = static_cast<std::size_t>(ib.n_imag);
    nb::dict d;
    d["n_imag"] = nb::int_(ib.n_imag);
    d["n_kyoku"] = nb::int_(ib.n_kyoku);
    d["imag_deal_m"] = nb::int_(ib.imag_deal_m);
    d["include_real"] = nb::bool_(ib.include_real);
    d["cohort_ids"] = view_nd(ib.cohort_ids, {N});
    d["tick_ids"] = view_nd(ib.tick_ids, {N});
    d["game_ids"] = view_nd(ib.game_ids, {N});
    d["seat_ids"] = view_nd(ib.seat_ids, {N});
    d["draw_idx"] = view_nd(ib.draw_idx, {N});
    d["tok_pub_u16"] = view_nd(
        ib.tok_pub_u16,
        {N, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)}
    );
    d["tok_pub_pad128_u16"] = view_nd(ib.tok_pub_pad128_u16, {N, 39U, 128U});
    d["priv_extra_u16"] = view_nd(
        ib.priv_extra_u16,
        {N, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuPrivExtraColsV72)}
    );
    if (hydra3::tpu_host::wire_has_tok_ext(ib.wire_version)) {
        d["tok_ext_u16"] =
            view_nd(ib.tok_ext_u16, {N, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)});
    }
    d["events_u32"] = view_nd(ib.events_u32, {N, static_cast<std::size_t>(ib.max_events)});
    d["event_lens"] = view_nd(ib.event_lens, {N});
    return d;
}

inline nb::dict get_cohort_views(hydra3::tpu_host::MahCuTpuPool& pool, int cohort) {
    hydra3::tpu_host::CohortBuffers& bf = pool.buffers(cohort);
    const std::size_t B = static_cast<std::size_t>(bf.batch);
    const std::size_t M = static_cast<std::size_t>(bf.max_tc);
    nb::dict d;
    if (bf.packed_tok_pub) {
        d["tok_tile_u32"] = view_nd(
            bf.tok_tile_u32,
            {B, static_cast<std::size_t>(hydra3::tpu_host::kTokTileU32Words)}
        );
        d["tok_meta_u16"] = view_nd(
            bf.tok_meta_u16,
            {B,
             static_cast<std::size_t>(hydra3::tpu_host::kTokMetaRows),
             static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)}
        );
        d["packed_tok_pub"] = nb::bool_(true);
    } else {
        d["tok_pub_u16"] = view_nd(
            bf.tok_pub,
            {B, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)}
        );
        d["tok_pub_pad128_u16"] = view_nd(bf.tok_pub_pad128, {B, 39U, 128U});
    }
    d["priv_extra_u16"] = view_nd(
        bf.priv_extra,
        {B, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuPrivExtraColsV72)}
    );
    if (hydra3::tpu_host::wire_has_tok_ext(bf.wire_version)) {
        d["tok_ext_u16"] =
            view_nd(bf.tok_ext, {B, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)});
    }
    if (hydra3::tpu_host::wire_has_cand_feat(bf.wire_version)) {
        d["cand_feat_u16"] =
            view_nd(bf.cand_feat, {B, 32U, static_cast<std::size_t>(mahcu::kCandFeatColsV73)});
    }
    d["events_u32"] = view_nd(bf.events_u32, {B, static_cast<std::size_t>(bf.max_events)});
    d["event_lens"] = view_nd(bf.event_lens, {B});
    d["desc_compact"] = view_nd(bf.desc_compact, {M, 16U});
    d["desc_bk"] = view_nd(bf.desc_bk, {B, 32U, 16U});
    d["cand_action_id_bk"] = view_nd(bf.cand_action_id_bk, {B, 32U});
    d["cand_game_id"] = view_nd(bf.cand_game_id, {M});
    d["cand_action_id"] = view_nd(bf.cand_action_id, {M});
    d["cand_offsets"] = view_nd(bf.cand_offsets, {B});
    d["legal_counts"] = view_nd(bf.legal_counts, {B});
    d["b1_cd1_u8"] = view_nd(bf.b1_cd1_u8, {B, 4U, 37U});
    d["b2_wait_u64"] = view_nd(bf.b2_wait_u64, {B, 3U});
    d["b2_danger_u64"] = view_nd(bf.b2_danger_u64, {B, 3U});
    d["actor_seat"] = view_nd(bf.actor_seat, {B});
    d["prev_actor_seat"] = view_nd(bf.prev_actor_seat, {B});
    d["term_done"] = view_nd(bf.term_done, {B});
    d["kyoku_done"] = view_nd(bf.kyoku_done, {B});
    d["kyoku_open_mask"] = view_nd(bf.kyoku_open_mask, {B});
    d["kyoku_dama_win_mask"] = view_nd(bf.kyoku_dama_win_mask, {B, 4U});
    d["kyoku_open_win_mask"] = view_nd(bf.kyoku_open_win_mask, {B, 4U});
    d["term_rank4"] = view_nd(bf.term_rank4, {B, 4U});
    d["ds4_pts"] = view_nd(bf.ds4_pts, {B, 4U});
    d["scores4"] = view_nd(bf.scores4, {B, 4U});
    d["game_wall_seed"] = view_nd(bf.game_wall_seed, {B});
    d["quad_gen"] = view_nd(bf.quad_gen, {B});
    d["round_key"] = view_nd(bf.round_key, {B});
    d["round_dealer"] = view_nd(bf.round_dealer, {B});
    d["init_dealer"] = view_nd(bf.init_dealer, {B});
    d["kyotaku"] = view_nd(bf.kyotaku, {B});
    d["step_call_opp"] = view_nd(bf.step_call_opp, {B});
    d["step_call_chosen"] = view_nd(bf.step_call_chosen, {B});
    d["step_riichi_opp"] = view_nd(bf.step_riichi_opp, {B});
    d["step_riichi_ch"] = view_nd(bf.step_riichi_ch, {B});
    d["step_win_legal"] = view_nd(bf.step_win_legal, {B});
    d["step_win_chosen"] = view_nd(bf.step_win_chosen, {B});
    d["step_ron"] = view_nd(bf.step_ron, {B});
    d["step_tsumo"] = view_nd(bf.step_tsumo, {B});
    d["is_terminated"] = view_nd(bf.is_terminated, {B});
    d["fork_frozen"] = view_nd(bf.fork_frozen, {B});
    d["call_opp_u8"] = view_nd(bf.call_opp_u8, {B});
    d["riichi_opp_u8"] = view_nd(bf.riichi_opp_u8, {B});
    d["win_opp_u8"] = view_nd(bf.win_opp_u8, {B});
    d["tv_weight_f32"] = view_nd(bf.tv_weight_f32, {B});
    d["raw1_u32"] = view_nd(bf.raw1_u32, {bf.raw1_layout.total_words});
    d["step_stats_u32"] = view_nd(bf.step_stats_u32, {10U});
    d["step_stats_ext_u32"] =
        view_nd(bf.step_stats_ext_u32, {hydra3::tpu_host::kStepStatsExtCount});
    if (bf.aivat_step_delta.ptr != nullptr) {
        const std::size_t C20 = static_cast<std::size_t>(mahcu::kAivatChannels);
        d["aivat_step_delta"] = view_nd(bf.aivat_step_delta, {B, 4U, C20});
        d["aivat_kyoku_ch20"] = view_nd(bf.aivat_kyoku_ch20, {B, 4U, C20});
    }
    if (bf.aivat_delta28.ptr != nullptr) {
        const std::size_t C28 = static_cast<std::size_t>(hydra3::tpu_host::kAivat28Channels);
        d["aivat_delta28"] = view_nd(bf.aivat_delta28, {B, 4U, C28});
        d["aivat_kyoku_ch28"] = view_nd(bf.aivat_kyoku_ch28, {B, 4U, C28});
    }
    if (bf.draw_u37_u8.ptr != nullptr) {
        d["draw_u37_u8"] =
            view_nd(bf.draw_u37_u8, {B, static_cast<std::size_t>(mahcu::kTileTypesWithRed)});
        d["draw_obs_tile37"] = view_nd(bf.draw_obs_tile37, {B});
        d["draw_is_new"] = view_nd(bf.draw_is_new, {B});
        d["draw_seat"] = view_nd(bf.draw_seat, {B});
        d["draw_is_rinshan"] = view_nd(bf.draw_is_rinshan, {B});
    }
    d["actual_tc"] = nb::int_(bf.actual_tc);
    d["overflow_count"] = nb::int_(bf.overflow_count);
    return d;
}

inline nb::dict get_partition_views(hydra3::tpu_host::MahCuTpuPool& pool, int cohort) {
    hydra3::tpu_host::CohortBuffers& bf = pool.buffers(cohort);
    auto& pt = bf.part;
    const std::size_t B = static_cast<std::size_t>(bf.batch);
    const std::size_t BM = static_cast<std::size_t>(pt.b_maj);
    const std::size_t BN = static_cast<std::size_t>(pt.b_min);
    const std::size_t EV = static_cast<std::size_t>(pt.max_events);
    nb::dict d;
    d["maj_tok_u16"] = view_nd(
        pt.maj_tok_u16,
        {BM, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)}
    );
    d["maj_tok_pad128_u16"] = view_nd(pt.maj_tok_pad128_u16, {BM, 39U, 128U});
    if (hydra3::tpu_host::wire_has_tok_ext(pt.wire_version)) {
        d["maj_tok_ext_u16"] =
            view_nd(pt.maj_tok_ext_u16, {BM, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)});
    }
    if (hydra3::tpu_host::wire_has_cand_feat(pt.wire_version)) {
        d["maj_cand_feat_u16"] = view_nd(
            pt.maj_cand_feat_u16,
            {BM, 32U, static_cast<std::size_t>(mahcu::kCandFeatColsV73)}
        );
    }
    d["maj_events_u32"] = view_nd(pt.maj_events_u32, {BM, EV});
    d["maj_event_lens"] = view_nd(pt.maj_event_lens, {BM});
    d["maj_desc_bk"] = view_nd(pt.maj_desc_bk, {BM, 32U, 16U});
    d["maj_legal_counts"] = view_nd(pt.maj_legal_counts, {BM});
    d["maj_cand_offsets"] = view_nd(pt.maj_cand_offsets, {BM});
    d["maj_idx"] = view_nd(pt.maj_idx, {BM});

    d["min_tok_u16"] = view_nd(
        pt.min_tok_u16,
        {BN, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)}
    );
    d["min_tok_pad128_u16"] = view_nd(pt.min_tok_pad128_u16, {BN, 39U, 128U});
    if (hydra3::tpu_host::wire_has_tok_ext(pt.wire_version)) {
        d["min_tok_ext_u16"] =
            view_nd(pt.min_tok_ext_u16, {BN, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)});
    }
    if (hydra3::tpu_host::wire_has_cand_feat(pt.wire_version)) {
        d["min_cand_feat_u16"] = view_nd(
            pt.min_cand_feat_u16,
            {BN, 32U, static_cast<std::size_t>(mahcu::kCandFeatColsV73)}
        );
    }
    d["min_events_u32"] = view_nd(pt.min_events_u32, {BN, EV});
    d["min_event_lens"] = view_nd(pt.min_event_lens, {BN});
    d["min_desc_bk"] = view_nd(pt.min_desc_bk, {BN, 32U, 16U});
    d["min_legal_counts"] = view_nd(pt.min_legal_counts, {BN});
    d["min_cand_offsets"] = view_nd(pt.min_cand_offsets, {BN});
    d["min_idx"] = view_nd(pt.min_idx, {BN});

    d["inv_slot"] = view_nd(pt.inv_slot, {B});
    d["use_minor_u8"] = view_nd(pt.use_minor_u8, {B});
    d["n_maj"] = nb::int_(pt.n_maj);
    d["n_min"] = nb::int_(pt.n_min);
    d["fits"] = nb::bool_(pt.fits);
    return d;
}

}  // namespace hydra3::tpu_nb
