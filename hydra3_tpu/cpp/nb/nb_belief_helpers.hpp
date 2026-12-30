#pragma once

#include "mahcu_tpu_belief_search.hpp"
#include "nb_common.hpp"
#include "nb_parse_state.hpp"
#include "nb_slices_helpers.hpp"
#include "nb_views.hpp"

namespace hydra3::tpu_nb {

static_assert(
    kDefaultPayoffPl120Nb[0] == hydra3::tpu_host::kDefaultPayoffPl120[0] &&
    kDefaultPayoffPl120Nb[1] == hydra3::tpu_host::kDefaultPayoffPl120[1] &&
    kDefaultPayoffPl120Nb[2] == hydra3::tpu_host::kDefaultPayoffPl120[2] &&
    kDefaultPayoffPl120Nb[3] == hydra3::tpu_host::kDefaultPayoffPl120[3]
);

inline nb::dict flat_boot_slices_py(int bsz, int wire_version, bool packed_tok_pub = false) {
    const hydra3::tpu_host::FlatBootLayout L =
        hydra3::tpu_host::compute_flat_boot_layout(bsz, wire_version, packed_tok_pub);
    nb::dict d;
    if (L.packed_tok_pub) {
        d["tok_meta_u16"] = slice_tuple(L.tok_meta_u16);
    } else {
        d["tok_pub_u16"] = slice_tuple(L.tok_pub_u16);
    }
    d["priv_extra_u16"] = slice_tuple(L.priv_extra_u16);
    if (hydra3::tpu_host::wire_has_tok_ext(L.wire_version)) {
        d["tok_ext_u16"] = slice_tuple(L.tok_ext_u16);
    }
    if (L.packed_tok_pub) {
        d["tok_tile_u32"] = slice_tuple(L.tok_tile_u32);
    }
    d["ev_u32"] = slice_tuple(L.ev_u32);
    d["meta_i32"] = slice_tuple(L.meta_i32);
    d["total_words"] = nb::make_tuple(nb::int_(0), nb::int_(L.total_words));
    if (L.packed_tok_pub) {
        d["packed_tok_pub"] = nb::bool_(true);
    }
    return d;
}

inline nb::dict search_slot_views_to_dict(hydra3::tpu_host::SearchSlotBank& bk) {
    const auto bu = static_cast<std::size_t>(bk.capacity);
    const auto pub_bu =
        static_cast<std::size_t>(bk.active_pub_bucket > 0 ? bk.active_pub_bucket : bk.capacity);
    nb::dict d;
    d["flat_pub_u32"] = view_nd(bk.flat_pub.flat_u32, {bk.flat_pub.layout.total_words});
    if (bk.packed_tok_pub) {
        d["tok_tile_u32"] = view_nd(
            bk.tok_tile_u32,
            {pub_bu, static_cast<std::size_t>(hydra3::tpu_host::kTokTileU32Words)}
        );
        d["tok_meta_u16"] = view_nd(
            bk.tok_meta_u16,
            {pub_bu,
             static_cast<std::size_t>(hydra3::tpu_host::kTokMetaRows),
             static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)}
        );
        d["packed_tok_pub"] = nb::bool_(true);
    } else {
        d["tok_pub_u16"] = view_nd(bk.tok_pub_u16, {pub_bu, 39U, 128U});
    }
    d["priv_extra_u16"] = view_nd(bk.priv_extra_u16, {bu, 39U, 16U});
    if (hydra3::tpu_host::wire_has_tok_ext(bk.wire_version)) {
        d["tok_ext_u16"] =
            view_nd(bk.tok_ext_u16, {pub_bu, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)});
    }
    if (hydra3::tpu_host::wire_has_cand_feat(bk.wire_version)) {
        d["cand_feat_u16"] = view_nd(
            bk.cand_feat_u16,
            {pub_bu, 32U, static_cast<std::size_t>(mahcu::kCandFeatColsV73)}
        );
    }
    d["events_u32"] = view_nd(bk.events_u32, {pub_bu, static_cast<std::size_t>(bk.max_events)});
    d["event_lens"] = view_nd(bk.event_lens, {pub_bu});
    d["desc_bk"] = view_nd(bk.desc_bk, {pub_bu, 32U, 16U});
    d["legal_counts"] = view_nd(bk.legal_counts, {pub_bu});
    d["cand_action_id_bk"] = view_nd(bk.cand_action_id_bk, {bu, 32U});
    d["root_seat"] = view_nd(bk.root_seat, {bu});
    d["actor_seat"] = view_nd(bk.actor_seat, {bu});
    d["max_ply"] = view_nd(bk.max_ply, {bu});
    d["ply_done"] = view_nd(bk.ply_done, {bu});
    d["active"] = view_nd(bk.active, {bu});
    d["latched"] = view_nd(bk.latched, {bu});
    d["latched_term"] = view_nd(bk.latched_term, {bu});
    d["leaf_util"] = view_nd(bk.leaf_util, {bu});
    d["leaf_util4"] = view_nd(bk.leaf_util4, {bu, 4U});
    d["leaf_rank4"] = view_nd(bk.leaf_rank4, {bu, 4U});
    d["n_lanes"] = nb::int_(bk.n_lanes);
    d["n_active"] = nb::int_(bk.n_active);
    d["active_pub_bucket"] = nb::int_(bk.active_pub_bucket);
    return d;
}

}  // namespace hydra3::tpu_nb
