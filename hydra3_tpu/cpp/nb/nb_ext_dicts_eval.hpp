#pragma once

#include "ext_eval_pool_tpu.hpp"
#include "nb_common.hpp"
#include "nb_views.hpp"

namespace hydra3::tpu_nb {

struct OptionalMortalArg {
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hold;
    std::vector<std::int32_t> owned_act;
    const std::int32_t* act_ptr = nullptr;
    const float* q_ptr = nullptr;
    int len = 0;

    void parse(const nb::object& obj, const char* name) {
        if (obj.is_none()) {
            return;
        }
        hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
        const auto dt = hold.dtype();
        if (hold.ndim() == 2U) {
            if (static_cast<int>(hold.shape(1)) != hydra3::tpu_ext::kMortalActSpace ||
                dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) ||
                dt.bits != 32U) {
                throw std::invalid_argument(
                    std::string(name) + " 2D input must be float32[B, 46] Q-values"
                );
            }
            len = static_cast<int>(hold.shape(0));
            q_ptr = static_cast<const float*>(hold.data());
            return;
        }
        if (hold.ndim() != 1U) {
            throw std::invalid_argument(
                std::string(name) + " must be 1D int32[B] act46 or 2D float32[B, 46] q46"
            );
        }
        len = static_cast<int>(hold.shape(0));
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U) {
            act_ptr = static_cast<const std::int32_t*>(hold.data());
            return;
        }
        owned_act.resize(static_cast<std::size_t>(std::max(0, len)));
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 64U) {
            const auto* src = static_cast<const std::int64_t*>(hold.data());
            for (int i = 0; i < len; ++i) {
                owned_act[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(src[i]);
            }
        } else if (
            dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) && dt.bits == 32U
        ) {
            const auto* src = static_cast<const std::uint32_t*>(hold.data());
            for (int i = 0; i < len; ++i) {
                owned_act[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(src[i]);
            }
        } else {
            throw std::invalid_argument(
                std::string(name) + " 1D input must have int32/int64/uint32 dtype"
            );
        }
        act_ptr = owned_act.data();
    }
};

inline nb::tuple eps_slice_tuple(hydra3::tpu_ext::EpsFlatSlice s) {
    return nb::make_tuple(nb::int_(s.start), nb::int_(s.end));
}

inline nb::dict eps_flat_slices_py(
    int bsz,
    int max_ev,
    int max_tr,
    int max_act,
    bool rel_attr_only
) {
    const hydra3::tpu_ext::EpsFlatLayout L =
        hydra3::tpu_ext::compute_eps_flat_layout(bsz, max_ev, max_tr, max_act, rel_attr_only);
    nb::dict d;
    d["round_cat"] = eps_slice_tuple(L.round_cat);
    d["seat_cat"] = eps_slice_tuple(L.seat_cat);
    d["tile_cat"] = eps_slice_tuple(L.tile_cat);
    d["event_cat"] = eps_slice_tuple(L.event_cat);
    d["n_events"] = eps_slice_tuple(L.n_events);
    d["trans_cat"] = eps_slice_tuple(L.trans_cat);
    d["trans_code"] = eps_slice_tuple(L.trans_code);
    d["n_trans"] = eps_slice_tuple(L.n_trans);
    d["action_col"] = eps_slice_tuple(L.action_col);
    d["n_actions"] = eps_slice_tuple(L.n_actions);
    d["total_i32"] = nb::int_(L.total_i32);

    d["round_scalar"] = eps_slice_tuple(L.round_scalar);
    d["seat_scalar"] = eps_slice_tuple(L.seat_scalar);
    d["event_scalar"] = eps_slice_tuple(L.event_scalar);
    d["trans_scalar"] = eps_slice_tuple(L.trans_scalar);
    d["discard_exact"] = eps_slice_tuple(L.discard_exact);
    d["action_exact"] = eps_slice_tuple(L.action_exact);
    d["prior"] = eps_slice_tuple(L.prior);
    d["total_f32"] = nb::int_(L.total_f32);

    d[rel_attr_only ? "rel_attr" : "rel_codes"] = eps_slice_tuple(L.rel);
    d["total_i16"] = nb::int_(L.total_i16);
    return d;
}

inline nb::dict eps_flat_pack_to_dict(const hydra3::tpu_ext::EpsFlatPack& fp) {
    const hydra3::tpu_ext::EpsFlatLayout& L = fp.layout;
    nb::dict d;
    d["flat_i32"] = view_nd(fp.flat_i32, {L.total_i32});
    d["flat_f32"] = view_nd(fp.flat_f32, {L.total_f32});
    d["flat_i16"] = view_nd(fp.flat_i16, {L.total_i16});
    d["bsz"] = nb::int_(L.bsz);
    d["max_ev"] = nb::int_(L.max_ev);
    d["max_tr"] = nb::int_(L.max_tr);
    d["max_act"] = nb::int_(L.max_act);
    d["rel_attr_only"] = nb::bool_(L.rel_attr_only);
    return d;
}

inline nb::dict eps_2d_pack_to_dict(const hydra3::tpu_ext::Eps2DPack& p2d) {
    const hydra3::tpu_ext::Eps2DLayout& L = p2d.layout;
    nb::dict d;
    d["eps_i32_2d"] = view_nd(p2d.i32_2d, {static_cast<std::size_t>(L.total_i32_rows), 256U});
    d["eps_f32_2d"] = view_nd(p2d.f32_2d, {static_cast<std::size_t>(L.total_f32_rows), 256U});
    d["eps_i16_2d"] = view_nd(p2d.i16_2d, {static_cast<std::size_t>(L.total_i16_rows), 256U});
    d["bsz"] = nb::int_(L.bsz);
    d["max_ev"] = nb::int_(L.max_ev);
    d["max_tr"] = nb::int_(L.max_tr);
    d["max_act"] = nb::int_(L.max_act);
    return d;
}

inline nb::dict eps_batch_buf_to_dict(
    const std::shared_ptr<hydra3::tpu_ext::EpsilonBatchBuffers>& eb_ptr,
    std::size_t bo
) {
    const std::shared_ptr<void> owner_sp = std::static_pointer_cast<void>(eb_ptr);
    hydra3::tpu_ext::EpsilonBatchBuffers& eb = *eb_ptr;
    const auto e_max = static_cast<std::size_t>(eb.max_ev);
    const auto s_len = static_cast<std::size_t>(eb.seq_len());
    const auto t_max = static_cast<std::size_t>(eb.max_tr);
    const auto a_max = static_cast<std::size_t>(eb.max_act);

    nb::dict ob;
    ob["round_cat"] = view_shared_nd(
        eb.round_cat.data(),
        owner_sp,
        {bo, static_cast<std::size_t>(hydra3::tpu_ext::kEpsRoundCatW)}
    );
    ob["round_scalar"] = view_shared_nd(eb.round_scalar.data(), owner_sp, {bo, 1U});
    ob["seat_cat"] = view_shared_nd(
        eb.seat_cat.data(),
        owner_sp,
        {bo, 4U, static_cast<std::size_t>(hydra3::tpu_ext::kEpsSeatCatW)}
    );
    ob["seat_scalar"] = view_shared_nd(
        eb.seat_scalar.data(),
        owner_sp,
        {bo, 4U, static_cast<std::size_t>(hydra3::tpu_ext::kEpsSeatScalarW)}
    );
    ob["tile_cat"] = view_shared_nd(
        eb.tile_cat.data(),
        owner_sp,
        {bo, 34U, static_cast<std::size_t>(hydra3::tpu_ext::kEpsTileCatW)}
    );
    ob["event_cat"] = view_shared_nd(
        eb.event_cat.data(),
        owner_sp,
        {bo, e_max, static_cast<std::size_t>(hydra3::tpu_ext::kEpsEventCatW)}
    );
    ob["event_scalar"] = view_shared_nd(eb.event_scalar.data(), owner_sp, {bo, e_max, 1U});
    if (eb.rel_attr_only) {
        ob["rel_attr"] = view_shared_nd(
            eb.rel_attr.data(),
            owner_sp,
            {bo, s_len, static_cast<std::size_t>(hydra3::tpu_ext::kEpsRelAttrW)}
        );
    } else {
        ob["rel_codes"] = view_shared_nd(eb.rel_codes.data(), owner_sp, {bo, s_len, s_len, 2U});
    }
    ob["n_events"] = view_shared_nd(eb.n_events.data(), owner_sp, {bo});
    ob["trans_cat"] = view_shared_nd(
        eb.trans_cat.data(),
        owner_sp,
        {bo, t_max, static_cast<std::size_t>(hydra3::tpu_ext::kEpsTransCatW)}
    );
    ob["trans_scalar"] = view_shared_nd(
        eb.trans_scalar.data(),
        owner_sp,
        {bo, t_max, static_cast<std::size_t>(hydra3::tpu_ext::kEpsTransScalarW)}
    );
    ob["trans_code"] = view_shared_nd(
        eb.trans_code.data(),
        owner_sp,
        {bo, t_max, static_cast<std::size_t>(hydra3::tpu_ext::kEpsFixed)}
    );
    ob["discard_exact"] = view_shared_nd(
        eb.discard_exact.data(),
        owner_sp,
        {bo, t_max, static_cast<std::size_t>(hydra3::tpu_ext::kEpsDiscardExactW)}
    );
    ob["n_trans"] = view_shared_nd(eb.n_trans.data(), owner_sp, {bo});
    ob["action_col"] = view_shared_nd(
        eb.action_col.data(),
        owner_sp,
        {bo, a_max, static_cast<std::size_t>(hydra3::tpu_ext::kEpsActionColW)}
    );
    ob["action_exact"] = view_shared_nd(
        eb.action_exact.data(),
        owner_sp,
        {bo, a_max, static_cast<std::size_t>(hydra3::tpu_ext::kEpsActionExactW)}
    );
    ob["prior"] = view_shared_nd(eb.prior.data(), owner_sp, {bo, a_max});
    ob["n_actions"] = view_shared_nd(eb.n_actions.data(), owner_sp, {bo});
    return ob;
}

inline nb::dict ext_cohort_prep_to_dict(const hydra3::tpu_ext::ExtEvalPool& pool, int cohort_idx) {
    const hydra3::tpu_ext::ExtCohort& coh = pool.cohort(cohort_idx);
    nb::dict d;
    d["cohort_done"] = nb::bool_(coh.cohort_done);
    d["n_hero"] = nb::int_(coh.n_hero);
    d["n_opp"] = nb::int_(coh.n_opp);
    d["b_hero"] = nb::int_(coh.b_hero);
    d["b_opp"] = nb::int_(coh.b_opp);
    d["n_alive"] = nb::int_(coh.n_alive);
    d["n_paused"] = nb::int_(coh.n_paused);
    d["n_quick_bypass"] = nb::int_(coh.n_quick_bypass);
    const std::size_t nh_lanes = static_cast<std::size_t>(
        std::min<int>(std::max(0, coh.n_hero), static_cast<int>(coh.hero_nn_lanes.size()))
    );
    d["hero_nn_lanes"] = copy_ptr_nd(coh.hero_nn_lanes.data(), nh_lanes, {nh_lanes});

    if (coh.n_hero > 0 && coh.b_hero > 0) {
        const auto bh = static_cast<std::size_t>(coh.b_hero);
        d["hero_tok_pad128_u16"] = view_nd(coh.hero_tok_pad128, {bh, 39U, 128U});
        if (coh.hero_needs_tok_ext() && coh.hero_tok_ext.ptr != nullptr) {
            d["hero_tok_ext_u16"] = view_nd(
                coh.hero_tok_ext,
                {bh, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)}
            );
        }
        if (coh.hero_needs_cand_feat() && coh.hero_cand_feat.ptr != nullptr) {
            d["hero_cand_feat_u16"] = view_nd(
                coh.hero_cand_feat,
                {bh, 32U, static_cast<std::size_t>(mahcu::kCandFeatColsV73)}
            );
        }
        d["hero_events_u32"] =
            view_nd(coh.hero_events_u32, {bh, static_cast<std::size_t>(coh.hero_max_events)});
        d["hero_event_lens"] = view_nd(coh.hero_event_lens, {bh});
        d["hero_desc_bk"] = view_nd(coh.hero_desc_bk, {bh, 32U, 16U});
        d["hero_legal_counts"] = view_nd(coh.hero_legal_counts, {bh});
    }
    if (pool.mixed_mode()) {
        const std::size_t nh = coh.hero_slot_policy.size();
        d["hero_slot_policy"] = copy_ptr_nd(coh.hero_slot_policy.data(), nh, {nh});
    }

    if (coh.n_opp > 0 && coh.b_opp > 0) {
        const auto bo = static_cast<std::size_t>(coh.b_opp);
        const hydra3::tpu_ext::ExtOppKind ok = pool.opp_kind();
        if (ok == hydra3::tpu_ext::ExtOppKind::kMortal) {
            if (pool.packed_mortal()) {
                d["opp_obs_bin"] = view_nd(
                    coh.mortal_obs_bin,
                    {bo,
                     static_cast<std::size_t>(hydra3::tpu_ext::kMortalLen),
                     static_cast<std::size_t>(hydra3::tpu_ext::kMortalPackedBinWords)}
                );
                d["opp_obs_cont"] = view_nd(
                    coh.mortal_obs_cont,
                    {bo,
                     static_cast<std::size_t>(hydra3::tpu_ext::kMortalLen),
                     static_cast<std::size_t>(hydra3::tpu_ext::kMortalPackedContCh)}
                );
            } else {
                d["opp_obs"] = view_nd(
                    coh.mortal_obs,
                    {bo,
                     static_cast<std::size_t>(hydra3::tpu_ext::kMortalLen),
                     static_cast<std::size_t>(hydra3::tpu_ext::kMortalInCh)}
                );
            }
            d["opp_mask46"] = view_nd(
                coh.mortal_mask46,
                {bo, static_cast<std::size_t>(hydra3::tpu_ext::kMortalActSpace)}
            );
        } else if (ok == hydra3::tpu_ext::ExtOppKind::kEpsilon) {
            const std::shared_ptr<hydra3::tpu_ext::EpsilonBatchBuffers>& eb_ptr =
                coh.eps_bufs[static_cast<std::size_t>(coh.eps_active_bucket)];
            d["opp_batch"] = eps_batch_buf_to_dict(eb_ptr, bo);
            d["opp_batch_2d"] = coh.eps_2d_main.valid
                ? nb::object(eps_2d_pack_to_dict(coh.eps_2d_main))
                : nb::none();
            d["opp_batch_flat"] = coh.eps_flat_main.valid
                ? nb::object(eps_flat_pack_to_dict(coh.eps_flat_main))
                : nb::none();
            d["eps_max_ev"] = nb::int_(eb_ptr->max_ev);
            d["eps_max_tr"] = nb::int_(eb_ptr->max_tr);
            d["eps_max_act"] = nb::int_(eb_ptr->max_act);
            d["n_opp_main"] = nb::int_(coh.n_opp_main);
            d["n_opp_strag"] = nb::int_(coh.n_opp_strag);
            d["b_opp_strag"] = nb::int_(coh.b_opp_strag);
            if (coh.n_opp_strag > 0 && coh.b_opp_strag > 0 && coh.eps_strag_bucket >= 0) {
                const std::shared_ptr<hydra3::tpu_ext::EpsilonBatchBuffers>& eb_s =
                    coh.eps_bufs[static_cast<std::size_t>(coh.eps_strag_bucket)];
                d["opp_batch_strag"] =
                    eps_batch_buf_to_dict(eb_s, static_cast<std::size_t>(coh.b_opp_strag));
                d["opp_batch_strag_2d"] = coh.eps_2d_strag.valid
                    ? nb::object(eps_2d_pack_to_dict(coh.eps_2d_strag))
                    : nb::none();
                d["opp_batch_strag_flat"] = coh.eps_flat_strag.valid
                    ? nb::object(eps_flat_pack_to_dict(coh.eps_flat_strag))
                    : nb::none();
                d["eps_strag_max_ev"] = nb::int_(eb_s->max_ev);
                d["eps_strag_max_tr"] = nb::int_(eb_s->max_tr);
                d["eps_strag_max_act"] = nb::int_(eb_s->max_act);
            } else {
                d["opp_batch_strag"] = nb::none();
                d["opp_batch_strag_2d"] = nb::none();
                d["opp_batch_strag_flat"] = nb::none();
            }
        } else if (ok == hydra3::tpu_ext::ExtOppKind::kV71) {
            d["opp_tokens"] = view_nd(
                coh.v71_tokens_u16,
                {bo,
                 static_cast<std::size_t>(hydra3::tpu_ext::kV71TokenCount),
                 static_cast<std::size_t>(hydra3::tpu_ext::kV71TokenWidth)}
            );
            d["opp_cands"] = view_nd(
                coh.v71_cands_i8,
                {bo,
                 static_cast<std::size_t>(hydra3::tpu_ext::kV71MaxLegalCands),
                 static_cast<std::size_t>(hydra3::tpu_ext::kV71CandWidth)}
            );
            d["v71_cand_words_u32"] = view_nd(
                coh.v71_cand_words_u32,
                {4U, bo, static_cast<std::size_t>(hydra3::tpu_ext::kV71MaxLegalCands)}
            );
            d["opp_n_legal"] = view_nd(coh.v71_n_legal, {bo});
        } else {
            d["opp_tok_pad128_u16"] = view_nd(coh.opp_v72_tok_pad128, {bo, 39U, 128U});
            if (hydra3::tpu_host::wire_has_tok_ext(coh.opp_wire_version)) {
                d["opp_tok_ext_u16"] = view_nd(
                    coh.opp_v72_tok_ext,
                    {bo, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)}
                );
            }
            if (hydra3::tpu_host::wire_has_cand_feat(coh.opp_wire_version)) {
                d["opp_cand_feat_u16"] = view_nd(
                    coh.opp_v72_cand_feat,
                    {bo, 32U, static_cast<std::size_t>(mahcu::kCandFeatColsV73)}
                );
            }
            d["opp_events_u32"] =
                view_nd(coh.opp_v72_events_u32, {bo, static_cast<std::size_t>(coh.opp_max_events)});
            d["opp_event_lens"] = view_nd(coh.opp_v72_event_lens, {bo});
            d["opp_desc_bk"] = view_nd(coh.opp_v72_desc_bk, {bo, 32U, 16U});
            d["opp_legal_counts"] = view_nd(coh.opp_v72_legal_counts, {bo});
        }
    }
    return d;
}

inline nb::dict ext_mortal_p2_to_dict(const hydra3::tpu_ext::ExtEvalPool& pool, int cohort_idx) {
    const hydra3::tpu_ext::ExtCohort& coh = pool.cohort(cohort_idx);
    nb::dict d;
    d["n_pass2"] = nb::int_(coh.n_pass2);
    d["b_pass2"] = nb::int_(coh.b_pass2);
    if (coh.n_pass2 > 0 && coh.b_pass2 > 0) {
        const auto bp2 = static_cast<std::size_t>(coh.b_pass2);
        if (pool.packed_mortal()) {
            d["obs_bin"] = view_nd(
                coh.p2_obs_bin,
                {bp2,
                 static_cast<std::size_t>(hydra3::tpu_ext::kMortalLen),
                 static_cast<std::size_t>(hydra3::tpu_ext::kMortalPackedBinWords)}
            );
            d["obs_cont"] = view_nd(
                coh.p2_obs_cont,
                {bp2,
                 static_cast<std::size_t>(hydra3::tpu_ext::kMortalLen),
                 static_cast<std::size_t>(hydra3::tpu_ext::kMortalPackedContCh)}
            );
        } else {
            d["obs"] = view_nd(
                coh.p2_obs,
                {bp2,
                 static_cast<std::size_t>(hydra3::tpu_ext::kMortalLen),
                 static_cast<std::size_t>(hydra3::tpu_ext::kMortalInCh)}
            );
        }
        d["mask46"] = view_nd(
            coh.p2_mask46,
            {bp2, static_cast<std::size_t>(hydra3::tpu_ext::kMortalActSpace)}
        );
    }
    return d;
}

inline nb::dict ext_harvest_to_dict(const hydra3::tpu_ext::ExtHarvestResult& h) {
    const auto q1 = static_cast<std::size_t>(h.n_quads_1v3);
    const auto q3 = static_cast<std::size_t>(h.n_quads_3v1);
    const auto c20 = static_cast<std::size_t>(mahcu::kAivatChannels);
    const auto cs = static_cast<std::size_t>(hydra3::tpu_ext::kExtCombatSlots);

    std::int64_t cb1[hydra3::tpu_ext::kExtCombatSlots];
    std::int64_t cb3[hydra3::tpu_ext::kExtCombatSlots];
    for (int i = 0; i < hydra3::tpu_ext::kExtCombatSlots; ++i) {
        cb1[i] = static_cast<std::int64_t>(h.combat_1v3[static_cast<std::size_t>(i)]);
        cb3[i] = static_cast<std::int64_t>(h.combat_3v1[static_cast<std::size_t>(i)]);
    }

    nb::dict d;
    d["quads_1v3_p"] = copy_ptr_nd(h.quads_1v3_p.data(), h.quads_1v3_p.size(), {q1, 4U});
    d["quads_1v3_score"] = copy_ptr_nd(h.quads_1v3_score.data(), h.quads_1v3_score.size(), {q1});
    d["quads_1v3_cv"] = copy_ptr_nd(h.quads_1v3_cv.data(), h.quads_1v3_cv.size(), {q1, c20});
    d["quads_3v1_p"] = copy_ptr_nd(h.quads_3v1_p.data(), h.quads_3v1_p.size(), {q3, 4U});
    d["quads_3v1_score"] = copy_ptr_nd(h.quads_3v1_score.data(), h.quads_3v1_score.size(), {q3});
    d["quads_3v1_cv"] = copy_ptr_nd(h.quads_3v1_cv.data(), h.quads_3v1_cv.size(), {q3, c20});
    d["combat_1v3"] = copy_ptr_nd(cb1, cs, {cs});
    d["combat_3v1"] = copy_ptr_nd(cb3, cs, {cs});
    d["games_finished"] = nb::int_(h.games_finished);
    d["games_timed_out"] = nb::int_(h.games_timed_out);
    return d;
}

inline nb::dict ext_mixed_records_to_dict(
    const std::vector<hydra3::tpu_ext::MixedGameRecord>& recs
) {
    const std::size_t n = recs.size();
    constexpr std::size_t kC20 = 20U;
    std::vector<std::int32_t> quad(n);
    std::vector<std::uint8_t> seat_o(n);
    std::vector<std::uint8_t> seat_policy(n * 4U);
    std::vector<std::uint8_t> rank4(n * 4U);
    std::vector<std::int32_t> score4(n * 4U);
    std::vector<float> cv_o(n * kC20);
    for (std::size_t i = 0U; i < n; ++i) {
        const hydra3::tpu_ext::MixedGameRecord& r = recs[i];
        quad[i] = static_cast<std::int32_t>(r.quad);
        seat_o[i] = r.seat_o;
        for (std::size_t p = 0U; p < 4U; ++p) {
            seat_policy[i * 4U + p] = r.seat_policy[p];
            rank4[i * 4U + p] = r.rank4[p];
            score4[i * 4U + p] = r.score4[p];
        }
        std::memcpy(cv_o.data() + i * kC20, r.cv_o.data(), kC20 * sizeof(float));
    }
    nb::dict d;
    d["quad"] = copy_ptr_nd(quad.data(), n, {n});
    d["seat_o"] = copy_ptr_nd(seat_o.data(), n, {n});
    d["seat_policy"] = copy_ptr_nd(seat_policy.data(), n * 4U, {n, 4U});
    d["rank4"] = copy_ptr_nd(rank4.data(), n * 4U, {n, 4U});
    d["score4"] = copy_ptr_nd(score4.data(), n * 4U, {n, 4U});
    d["cv_o"] = copy_ptr_nd(cv_o.data(), n * kC20, {n, kC20});
    return d;
}

inline nb::dict ext_cohort_terminal_results_to_dict(
    const hydra3::tpu_ext::ExtCohortTerminalResults& r
) {
    const auto bu = static_cast<std::size_t>(std::max(0, r.batch));
    nb::dict d;
    d["terminated"] = copy_ptr_nd(r.terminated.data(), bu, {bu});
    d["rank4"] = copy_ptr_nd(r.rank4.data(), bu * 4U, {bu, 4U});
    d["score4"] = copy_ptr_nd(r.score4.data(), bu * 4U, {bu, 4U});
    d["lane_quad"] = copy_ptr_nd(r.lane_quad.data(), bu, {bu});
    d["lane_dir"] = copy_ptr_nd(r.lane_dir.data(), bu, {bu});
    d["lane_seat"] = copy_ptr_nd(r.lane_seat.data(), bu, {bu});
    d["lane_step_count"] = copy_ptr_nd(r.lane_step_count.data(), bu, {bu});
    return d;
}

}  // namespace hydra3::tpu_nb
