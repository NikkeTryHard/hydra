#pragma once

#include "nb_common.hpp"
#include "nb_views.hpp"
#ifdef HYDRA3_HAS_BC_RUST
#include "mahcu_tpu_bc.hpp"
#endif

namespace hydra3::tpu_nb {

#ifdef HYDRA3_HAS_BC_RUST

inline nb::dict bc_slot_to_dict(const hydra3::tpu_host::BcTpuPrefetcher& pf, int slot_id) {
    const hydra3::tpu_host::BcTpuSlotBuffers& sl = pf.slot_buffers(slot_id);
    const auto B = static_cast<std::size_t>(pf.batch_size());
    const auto E = static_cast<std::size_t>(pf.max_events());
    const auto K = static_cast<std::size_t>(pf.max_cands());
    const bool has_ext = hydra3::tpu_host::wire_has_tok_ext(pf.wire_version());
    const bool has_cf = hydra3::tpu_host::wire_has_cand_feat(pf.wire_version());

    nb::dict d;
    d["slot_id"] = nb::int_(slot_id);
    d["valid_count"] = nb::int_(sl.valid_count);
    d["mismatches"] = nb::int_(sl.mismatches);
    d["dropped_forced"] = nb::int_(sl.dropped_forced);
    d["rust_ms"] = nb::float_(sl.rust_ms);
    d["encode_ms"] = nb::float_(sl.encode_ms);
    d["tok_pub_u16"] = view_nd(sl.tok_pub_u16, {B, 39U, 128U});
    if (sl.priv_extra_u16.ptr != nullptr) {
        d["priv_extra_u16"] = view_nd(sl.priv_extra_u16, {B, 39U, 16U});
    } else {
        d["priv_extra_u16"] = nb::none();
    }
    if (has_ext) {
        d["tok_ext_u16"] =
            view_nd(sl.tok_ext_u16, {B, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)});
    } else {
        d["tok_ext_u16"] = nb::none();
    }
    if (has_cf) {
        d["cand_feat_u16"] =
            view_nd(sl.cand_feat_u16, {B, K, static_cast<std::size_t>(mahcu::kCandFeatColsV73)});
    } else {
        d["cand_feat_u16"] = nb::none();
    }
    d["events_u32"] = view_nd(sl.events_u32, {B, E});
    d["event_lens_i32"] = view_nd(sl.event_lens_i32, {B});
    d["cand_desc_i8"] = view_nd(sl.cand_desc_i8, {B, K, 16U});
    d["cand_mask_u8"] = view_nd(sl.cand_mask_u8, {B, K});
    d["chosen_idx_i32"] = view_nd(sl.chosen_idx_i32, {B});
    d["actor_weight_f32"] = view_nd(sl.actor_weight_f32, {B});
    d["forced_u8"] = view_nd(sl.forced_u8, {B});
    d["final_rank4_u8"] = view_nd(sl.final_rank4_u8, {B, 4U});
    d["kyoku_dpts_f32"] = view_nd(sl.kyoku_dpts_f32, {B});
    d["critic_mask_f32"] = view_nd(sl.critic_mask_f32, {B});
    d["b1_target_u8"] = view_nd(sl.b1_target_u8, {B, 4U, 37U});
    d["b2_wait_u8"] = view_nd(sl.b2_wait_u8, {B, 3U, 34U});
    d["b2_danger_u8"] = view_nd(sl.b2_danger_u8, {B, 3U, 34U});
    return d;
}

inline nb::dict bc_privq_slot_to_dict(const hydra3::tpu_host::BcTpuPrefetcher& pf, int slot_id) {
    const hydra3::tpu_host::BcTpuPrivqSlotBuffers& sl = pf.privq_slot_buffers(slot_id);
    const auto B = static_cast<std::size_t>(pf.privq_batch_size());
    const auto E = static_cast<std::size_t>(pf.max_events());
    const auto K = static_cast<std::size_t>(pf.max_cands());
    const bool has_ext = hydra3::tpu_host::wire_has_tok_ext(pf.wire_version());
    const bool has_cf = hydra3::tpu_host::wire_has_cand_feat(pf.wire_version());

    nb::dict d;
    d["slot_id"] = nb::int_(slot_id);
    d["valid_count"] = nb::int_(sl.valid_count);
    d["mismatches"] = nb::int_(sl.mismatches);
    d["encode_ms"] = nb::float_(sl.encode_ms);
    d["tok_pub_u16"] = view_nd(sl.tok_pub_u16, {B, 39U, 128U});
    d["priv_extra_u16"] = view_nd(sl.priv_extra_u16, {B, 39U, 16U});
    if (has_ext) {
        d["tok_ext_u16"] =
            view_nd(sl.tok_ext_u16, {B, 39U, static_cast<std::size_t>(mahcu::kTokExtColsV73)});
    } else {
        d["tok_ext_u16"] = nb::none();
    }
    if (has_cf) {
        d["cand_feat_u16"] =
            view_nd(sl.cand_feat_u16, {B, K, static_cast<std::size_t>(mahcu::kCandFeatColsV73)});
    } else {
        d["cand_feat_u16"] = nb::none();
    }
    d["events_u32"] = view_nd(sl.events_u32, {B, E});
    d["event_lens_i32"] = view_nd(sl.event_lens_i32, {B});
    d["cand_desc_i8"] = view_nd(sl.cand_desc_i8, {B, K, 16U});
    d["cand_mask_u8"] = view_nd(sl.cand_mask_u8, {B, K});
    d["chosen_idx_i32"] = view_nd(sl.chosen_idx_i32, {B});
    d["final_rank4_u8"] = view_nd(sl.final_rank4_u8, {B, 4U});
    d["kyoku_dpts_f32"] = view_nd(sl.kyoku_dpts_f32, {B});
    d["critic_mask_f32"] = view_nd(sl.critic_mask_f32, {B});
    return d;
}

#endif

}  // namespace hydra3::tpu_nb
