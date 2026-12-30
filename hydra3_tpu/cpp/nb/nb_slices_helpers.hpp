#pragma once

#include "nb_common.hpp"

// clang-format off
#include "mahcu/aivat.hpp"
#include "mahcu_tpu_pool/core_seed.hpp"
#include "../tpu_aligned_slab.hpp"
#include "mahcu_tpu_pool/flat_layouts.hpp"
// clang-format on

namespace hydra3::tpu_nb {

inline nb::tuple slice_tuple(hydra3::tpu_host::SliceU32 s) {
    return nb::make_tuple(nb::int_(s.start), nb::int_(s.end));
}

inline nb::dict flat_part_slices_py(
    int b_maj,
    int b_min,
    int wire_version,
    bool packed_tok_pub = false
) {
    const hydra3::tpu_host::FlatPartLayout L =
        hydra3::tpu_host::compute_flat_part_layout(b_maj, b_min, wire_version, packed_tok_pub);
    nb::dict d;
    if (L.packed_tok_pub) {
        d["maj_tok_meta_u16"] = slice_tuple(L.maj_tok_meta_u16);
        d["min_tok_meta_u16"] = slice_tuple(L.min_tok_meta_u16);
    } else {
        d["maj_tok_u16"] = slice_tuple(L.maj_tok_u16);
        d["min_tok_u16"] = slice_tuple(L.min_tok_u16);
    }
    if (hydra3::tpu_host::wire_has_tok_ext(L.wire_version)) {
        d["maj_tok_ext_u16"] = slice_tuple(L.maj_tok_ext_u16);
        d["min_tok_ext_u16"] = slice_tuple(L.min_tok_ext_u16);
    }
    if (hydra3::tpu_host::wire_has_cand_feat(L.wire_version)) {
        d["maj_cand_feat_u16"] = slice_tuple(L.maj_cand_feat_u16);
        d["min_cand_feat_u16"] = slice_tuple(L.min_cand_feat_u16);
    }
    if (L.packed_tok_pub) {
        d["maj_tok_tile_u32"] = slice_tuple(L.maj_tok_tile_u32);
        d["min_tok_tile_u32"] = slice_tuple(L.min_tok_tile_u32);
    }
    d["maj_ev_u32"] = slice_tuple(L.maj_ev_u32);
    d["min_ev_u32"] = slice_tuple(L.min_ev_u32);
    d["maj_desc_bk_i8"] = slice_tuple(L.maj_desc_bk_i8);
    d["min_desc_bk_i8"] = slice_tuple(L.min_desc_bk_i8);
    d["meta_i32"] = slice_tuple(L.meta_i32);
    d["total_words"] = nb::make_tuple(nb::int_(0), nb::int_(L.total_words));
    if (L.packed_tok_pub) {
        d["packed_tok_pub"] = nb::bool_(true);
    }
    return d;
}

inline nb::dict flat_pub_slices_py(int bucket_size, int wire_version, bool packed_tok_pub = false) {
    if (bucket_size <= 0) {
        throw std::invalid_argument("flat_pub_slices: bucket_size must be positive");
    }
    const hydra3::tpu_host::FlatPartLayout L =
        hydra3::tpu_host::compute_flat_part_layout(bucket_size, 0, wire_version, packed_tok_pub);
    const std::size_t bu = static_cast<std::size_t>(bucket_size);
    nb::dict d;
    if (L.packed_tok_pub) {
        d["tok_meta_u16"] = slice_tuple(L.maj_tok_meta_u16);
    } else {
        d["tok_pub"] = slice_tuple(L.maj_tok_u16);
    }
    if (hydra3::tpu_host::wire_has_tok_ext(L.wire_version)) {
        d["tok_ext"] = slice_tuple(L.maj_tok_ext_u16);
        d["tok_ext_u16"] = slice_tuple(L.maj_tok_ext_u16);
    }
    if (hydra3::tpu_host::wire_has_cand_feat(L.wire_version)) {
        d["cand_feat"] = slice_tuple(L.maj_cand_feat_u16);
        d["cand_feat_u16"] = slice_tuple(L.maj_cand_feat_u16);
    }
    if (L.packed_tok_pub) {
        d["tok_tile_u32"] = slice_tuple(L.maj_tok_tile_u32);
    }
    d["events_u32"] = slice_tuple(L.maj_ev_u32);
    d["desc_bk"] = slice_tuple(L.maj_desc_bk_i8);
    d["meta_i32"] = slice_tuple(L.meta_i32);
    d["event_lens"] = nb::make_tuple(nb::int_(L.meta_i32.start), nb::int_(L.meta_i32.start + bu));
    d["legal_counts"] =
        nb::make_tuple(nb::int_(L.meta_i32.start + bu), nb::int_(L.meta_i32.start + 2U * bu));
    d["total_words"] = nb::make_tuple(nb::int_(0), nb::int_(L.total_words));
    d["packed_tok_pub"] = nb::bool_(L.packed_tok_pub);
    return d;
}

inline nb::dict flat_part4_slices_py(
    int b_h,
    int b_o0,
    int b_o1,
    int b_o2,
    int wire_version,
    bool packed_tok_pub = false
) {
    const hydra3::tpu_host::FlatPart4Layout L = hydra3::tpu_host::compute_flat_part4_layout(
        b_h,
        b_o0,
        b_o1,
        b_o2,
        wire_version,
        packed_tok_pub
    );
    nb::dict d;
    if (L.packed_tok_pub) {
        d["h_tok_meta"] = slice_tuple(L.tok_meta_u16[0]);
        d["o0_tok_meta"] = slice_tuple(L.tok_meta_u16[1]);
        d["o1_tok_meta"] = slice_tuple(L.tok_meta_u16[2]);
        d["o2_tok_meta"] = slice_tuple(L.tok_meta_u16[3]);
        d["h_tok_tile"] = slice_tuple(L.tok_tile_u32[0]);
        d["o0_tok_tile"] = slice_tuple(L.tok_tile_u32[1]);
        d["o1_tok_tile"] = slice_tuple(L.tok_tile_u32[2]);
        d["o2_tok_tile"] = slice_tuple(L.tok_tile_u32[3]);
    } else {
        d["h_tok"] = slice_tuple(L.tok_u16[0]);
        d["o0_tok"] = slice_tuple(L.tok_u16[1]);
        d["o1_tok"] = slice_tuple(L.tok_u16[2]);
        d["o2_tok"] = slice_tuple(L.tok_u16[3]);
    }
    d["h_ev"] = slice_tuple(L.ev_u32[0]);
    d["h_desc"] = slice_tuple(L.desc_bk_i8[0]);
    d["o0_ev"] = slice_tuple(L.ev_u32[1]);
    d["o0_desc"] = slice_tuple(L.desc_bk_i8[1]);
    d["o1_ev"] = slice_tuple(L.ev_u32[2]);
    d["o1_desc"] = slice_tuple(L.desc_bk_i8[2]);
    d["o2_ev"] = slice_tuple(L.ev_u32[3]);
    d["o2_desc"] = slice_tuple(L.desc_bk_i8[3]);
    if (hydra3::tpu_host::wire_has_tok_ext(L.wire_version)) {
        d["h_tok_ext"] = slice_tuple(L.tok_ext_u16[0]);
        d["o0_tok_ext"] = slice_tuple(L.tok_ext_u16[1]);
        d["o1_tok_ext"] = slice_tuple(L.tok_ext_u16[2]);
        d["o2_tok_ext"] = slice_tuple(L.tok_ext_u16[3]);
    }
    if (hydra3::tpu_host::wire_has_cand_feat(L.wire_version)) {
        d["h_cand_feat"] = slice_tuple(L.cand_feat_u16[0]);
        d["o0_cand_feat"] = slice_tuple(L.cand_feat_u16[1]);
        d["o1_cand_feat"] = slice_tuple(L.cand_feat_u16[2]);
        d["o2_cand_feat"] = slice_tuple(L.cand_feat_u16[3]);
    }
    d["meta"] = slice_tuple(L.meta_i32);
    d["total_u32"] = nb::int_(L.total_words);
    if (L.packed_tok_pub) {
        d["packed_tok_pub"] = nb::bool_(true);
    }
    return d;
}

inline nb::dict flat_raw_k_slices_py(
    int k_steps,
    int bc,
    int wire_version,
    bool packed_tok_pub = false
) {
    const hydra3::tpu_host::FlatRawKLayout L =
        hydra3::tpu_host::compute_flat_raw_k_layout(k_steps, bc, wire_version, packed_tok_pub);
    nb::dict d;
    if (L.packed_tok_pub) {
        d["tok_meta_u16"] = slice_tuple(L.tok_meta_u16);
    } else {
        d["tok_pub_pad128_u16"] = slice_tuple(L.tok_pub_pad128_u16);
    }
    d["priv_extra_u16"] = slice_tuple(L.priv_extra_u16);
    if (hydra3::tpu_host::wire_has_tok_ext(L.wire_version)) {
        d["tok_ext_u16"] = slice_tuple(L.tok_ext_u16);
    }
    if (hydra3::tpu_host::wire_has_cand_feat(L.wire_version)) {
        d["cand_feat_u16"] = slice_tuple(L.cand_feat_u16);
    }
    if (L.packed_tok_pub) {
        d["tok_tile_u32"] = slice_tuple(L.tok_tile_u32);
    }
    d["events_u32"] = slice_tuple(L.events_u32);
    d["event_lens"] = slice_tuple(L.event_lens);
    d["desc_bk"] = slice_tuple(L.desc_bk);
    d["legal_counts"] = slice_tuple(L.legal_counts);
    d["b1_cd1_u8"] = slice_tuple(L.b1_cd1_u8);
    d["b2_wait_u32"] = slice_tuple(L.b2_wait_u32);
    d["b2_danger_u32"] = slice_tuple(L.b2_danger_u32);
    d["actor_seat"] = slice_tuple(L.actor_seat);
    d["total_words"] = nb::make_tuple(nb::int_(0), nb::int_(L.total_words));
    if (L.packed_tok_pub) {
        d["packed_tok_pub"] = nb::bool_(true);
    }
    return d;
}

}  // namespace hydra3::tpu_nb
