#pragma once

#include "ext_eval_pool_tpu.hpp"
#include "nb_common.hpp"
#include "nb_views.hpp"

namespace hydra3::tpu_nb {

inline nb::dict epsilon_single_row_to_dict(const hydra3::tpu_ext::EpsilonSingleRow& r) {
    const auto ne = static_cast<std::size_t>(r.n_events);
    const auto seq = static_cast<std::size_t>(hydra3::tpu_ext::kEpsFixed + r.n_events);
    const auto nt = static_cast<std::size_t>(r.n_trans);
    const auto na = static_cast<std::size_t>(r.n_actions);

    nb::dict d;
    d["round_cat"] = copy_ptr_nd(
        r.round_cat.data(),
        r.round_cat.size(),
        {static_cast<std::size_t>(hydra3::tpu_ext::kEpsRoundCatW)}
    );
    d["round_scalar"] = nb::float_(static_cast<double>(r.round_scalar));
    d["seat_cat"] = copy_ptr_nd(
        r.seat_cat.data(),
        r.seat_cat.size(),
        {4U, static_cast<std::size_t>(hydra3::tpu_ext::kEpsSeatCatW)}
    );
    d["seat_scalar"] = copy_ptr_nd(
        r.seat_scalar.data(),
        r.seat_scalar.size(),
        {4U, static_cast<std::size_t>(hydra3::tpu_ext::kEpsSeatScalarW)}
    );
    d["tile_cat"] = copy_ptr_nd(
        r.tile_cat.data(),
        r.tile_cat.size(),
        {34U, static_cast<std::size_t>(hydra3::tpu_ext::kEpsTileCatW)}
    );
    d["event_cat"] = copy_ptr_nd(
        r.event_cat.data(),
        r.event_cat.size(),
        {ne, static_cast<std::size_t>(hydra3::tpu_ext::kEpsEventCatW)}
    );
    d["event_scalar"] = copy_ptr_nd(r.event_scalar.data(), r.event_scalar.size(), {ne});
    d["rel_codes"] = copy_ptr_nd(r.rel_codes.data(), r.rel_codes.size(), {seq, seq, 2U});
    d["trans_cat"] = copy_ptr_nd(
        r.trans_cat.data(),
        r.trans_cat.size(),
        {nt, static_cast<std::size_t>(hydra3::tpu_ext::kEpsTransCatW)}
    );
    d["trans_scalar"] = copy_ptr_nd(
        r.trans_scalar.data(),
        r.trans_scalar.size(),
        {nt, static_cast<std::size_t>(hydra3::tpu_ext::kEpsTransScalarW)}
    );
    d["trans_code"] = copy_ptr_nd(
        r.trans_code.data(),
        r.trans_code.size(),
        {nt, static_cast<std::size_t>(hydra3::tpu_ext::kEpsFixed)}
    );
    d["discard_exact"] = copy_ptr_nd(
        r.discard_exact.data(),
        r.discard_exact.size(),
        {nt, static_cast<std::size_t>(hydra3::tpu_ext::kEpsDiscardExactW)}
    );
    d["action_col"] = copy_ptr_nd(
        r.action_col.data(),
        r.action_col.size(),
        {na, static_cast<std::size_t>(hydra3::tpu_ext::kEpsActionColW)}
    );
    d["action_exact"] = copy_ptr_nd(
        r.action_exact.data(),
        r.action_exact.size(),
        {na, static_cast<std::size_t>(hydra3::tpu_ext::kEpsActionExactW)}
    );
    d["prior"] = copy_ptr_nd(r.prior.data(), r.prior.size(), {na});
    d["cand_mahcu_actions"] =
        copy_ptr_nd(r.cand_mahcu_actions.data(), r.cand_mahcu_actions.size(), {na});
    d["n_events"] = nb::int_(r.n_events);
    d["n_trans"] = nb::int_(r.n_trans);
    d["n_actions"] = nb::int_(r.n_actions);
    d["is_trivial"] = nb::bool_(r.is_trivial);
    d["quick_action"] = nb::int_(r.quick_action);
    d["overflow"] = nb::bool_(r.overflow);
    return d;
}

inline nb::dict sampled_batch_to_dict(
    const hydra3::tpu_ext::ExtParityHelper::SampledBatch& sb,
    bool include_nchw
) {
    const auto nu = static_cast<std::size_t>(sb.n);
    nb::list infos;
    nb::list state_bytes_list;
    nb::list eps_rows;
    for (int i = 0; i < sb.n; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const auto& inf = sb.infos[iu];
        nb::dict id;
        id["terminated"] = nb::bool_(inf.terminated);
        id["current_player"] = nb::int_(inf.current_player);
        id["round"] = nb::int_(inf.round);
        id["honba"] = nb::int_(inf.honba);
        id["kyotaku"] = nb::int_(inf.kyotaku);
        id["dealer"] = nb::int_(inf.dealer);
        id["live_wall"] = nb::int_(inf.live_wall);
        nb::list sc;
        for (int p = 0; p < 4; ++p) {
            sc.append(nb::int_(inf.scores4[static_cast<std::size_t>(p)]));
        }
        id["scores4"] = std::move(sc);
        id["mortal_quick_action"] = nb::int_(inf.mortal_quick_action);
        id["single_legal_action"] = nb::int_(inf.single_legal_action);
        nb::list la;
        for (int a : inf.legal_actions) {
            la.append(nb::int_(a));
        }
        id["legal_actions"] = std::move(la);
        infos.append(std::move(id));

        const std::string& raw_b = sb.state_bytes[iu];
        state_bytes_list.append(nb::bytes(raw_b.data(), raw_b.size()));
        eps_rows.append(epsilon_single_row_to_dict(sb.epsilon_rows[iu]));
    }

    nb::dict d;
    d["n"] = nb::int_(sb.n);
    d["states_info"] = std::move(infos);
    d["state_bytes"] = std::move(state_bytes_list);
    d["mortal_obs_nlc"] = copy_ptr_nd(
        sb.mortal_obs_nlc.data(),
        sb.mortal_obs_nlc.size(),
        {nu,
         static_cast<std::size_t>(hydra3::tpu_ext::kMortalLen),
         static_cast<std::size_t>(hydra3::tpu_ext::kMortalInCh)}
    );
    if (include_nchw) {
        d["mortal_obs_nchw"] = copy_ptr_nd(
            sb.mortal_obs_nchw.data(),
            sb.mortal_obs_nchw.size(),
            {nu,
             static_cast<std::size_t>(hydra3::tpu_ext::kMortalInCh),
             static_cast<std::size_t>(hydra3::tpu_ext::kMortalLen)}
        );
    }
    d["mortal_mask46"] = copy_ptr_nd(
        sb.mortal_mask46.data(),
        sb.mortal_mask46.size(),
        {nu, static_cast<std::size_t>(hydra3::tpu_ext::kMortalActSpace)}
    );
    d["epsilon_rows"] = std::move(eps_rows);
    d["v71_tok_39x64"] = copy_ptr_nd(
        sb.v71_tok_39x64.data(),
        sb.v71_tok_39x64.size(),
        {nu,
         static_cast<std::size_t>(hydra3::tpu_ext::kV71TokenCount),
         static_cast<std::size_t>(hydra3::tpu_ext::kV71TokenWidth)}
    );
    d["v71_cands_40x16"] = copy_ptr_nd(
        sb.v71_cands_40x16.data(),
        sb.v71_cands_40x16.size(),
        {nu,
         static_cast<std::size_t>(hydra3::tpu_ext::kV71MaxLegalCands),
         static_cast<std::size_t>(hydra3::tpu_ext::kV71CandWidth)}
    );
    d["v71_cand_actions"] = copy_ptr_nd(
        sb.v71_cand_actions.data(),
        sb.v71_cand_actions.size(),
        {nu, static_cast<std::size_t>(hydra3::tpu_ext::kV71MaxLegalCands)}
    );
    d["v71_n_legal"] = copy_ptr_nd(sb.v71_n_legal.data(), sb.v71_n_legal.size(), {nu});
    d["v72_tok_pad128_u16"] =
        copy_ptr_nd(sb.v72_tok_pad128.data(), sb.v72_tok_pad128.size(), {nu, 39U, 128U});
    d["v72_events_u32"] =
        copy_ptr_nd(sb.v72_events_u32.data(), sb.v72_events_u32.size(), {nu, 72U});
    d["v72_event_lens"] = copy_ptr_nd(sb.v72_event_lens.data(), sb.v72_event_lens.size(), {nu});
    d["v72_desc_bk"] = copy_ptr_nd(sb.v72_desc_bk.data(), sb.v72_desc_bk.size(), {nu, 32U, 16U});
    d["v72_cand_actions"] =
        copy_ptr_nd(sb.v72_cand_actions.data(), sb.v72_cand_actions.size(), {nu, 32U});
    d["v72_n_legal"] = copy_ptr_nd(sb.v72_n_legal.data(), sb.v72_n_legal.size(), {nu});
    return d;
}

}  // namespace hydra3::tpu_nb
