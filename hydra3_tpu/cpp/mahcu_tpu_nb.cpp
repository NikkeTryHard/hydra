// Zero-copy nanobind Python module for Hydra3 v7.2 TPU Host MahCu Pool.
// Releases the GIL during all C++23 simulation/encoding and exposes 4 KiB-aligned
// cohort slabs directly as zero-copy NumPy arrays ready for async jax.device_put.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ext_eval_pool_tpu.hpp"
#include "mahcu_tpu_belief_search.hpp"
#include "mahcu_tpu_pool.hpp"
#include "v8_bernoulli_ep_batch.hpp"
#include "v8_defensive_mis_sampler.hpp"
#include "v8_rank_cube_batch.hpp"
#include "v8_root_gate_batch.hpp"
#include "v8_search_select_batch.hpp"
#include "v8_wf_swap_rejuv.hpp"
#ifdef HYDRA3_HAS_BC_RUST
#include "mahcu_tpu_bc.hpp"
#endif

namespace nb = nanobind;
using hydra3::tpu::RiichiSnapSlot;
using hydra3::tpu_ext::compute_eps_flat_layout;
using hydra3::tpu_ext::Eps2DLayout;
using hydra3::tpu_ext::Eps2DPack;
using hydra3::tpu_ext::EpsFlatLayout;
using hydra3::tpu_ext::EpsFlatPack;
using hydra3::tpu_ext::EpsFlatSlice;
using hydra3::tpu_ext::EpsilonBatchBuffers;
using hydra3::tpu_ext::EpsilonSingleRow;
using hydra3::tpu_ext::ExtCohort;
using hydra3::tpu_ext::ExtCohortTerminalResults;
using hydra3::tpu_ext::ExtEvalPool;
using hydra3::tpu_ext::ExtHarvestResult;
using hydra3::tpu_ext::ExtOppKind;
using hydra3::tpu_ext::ExtParityHelper;
using hydra3::tpu_ext::MixedGameRecord;
using hydra3::tpu_host::BeliefSearchPool;
#ifdef HYDRA3_HAS_BC_RUST
using hydra3::tpu_host::BcTpuManifestSummary;
using hydra3::tpu_host::BcTpuPrefetcher;
using hydra3::tpu_host::BcTpuPrefetcherConfig;
using hydra3::tpu_host::BcTpuPrivqSlotBuffers;
using hydra3::tpu_host::BcTpuSlotBuffers;
#endif
using hydra3::tpu_host::CohortBuffers;
using hydra3::tpu_host::compute_flat_boot_layout;
using hydra3::tpu_host::compute_flat_part4_layout;
using hydra3::tpu_host::compute_flat_part_layout;
using hydra3::tpu_host::compute_flat_raw_k_layout;
using hydra3::tpu_host::compute_true_ron_settlement_batch;
using hydra3::tpu_host::compute_world_physics_batch;
using hydra3::tpu_host::encode_safebayes_riichi_batch;
using hydra3::tpu_host::eval_live_wall_le3_batch;
using hydra3::tpu_host::extract_true_worlds_batch;
using hydra3::tpu_host::ExtractTrueWorldsBatchResult;
using hydra3::tpu_host::FlatBootBuffer;
using hydra3::tpu_host::FlatBootLayout;
using hydra3::tpu_host::FlatPart4Buffer;
using hydra3::tpu_host::FlatPart4Layout;
using hydra3::tpu_host::FlatPart4SplitView;
using hydra3::tpu_host::FlatPartBuffer;
using hydra3::tpu_host::FlatPartLayout;
using hydra3::tpu_host::FlatPartSplitView;
using hydra3::tpu_host::FlatRawKLayout;
using hydra3::tpu_host::FusedStepGroupResult;
using hydra3::tpu_host::GrpEvalResult;
using hydra3::tpu_host::H3Grp2Mlp;
using hydra3::tpu_host::ImagDealBatch;
using hydra3::tpu_host::inject_worlds_priv_extra_and_dealin;
using hydra3::tpu_host::inject_worlds_priv_extra_and_dealin_batch;
using hydra3::tpu_host::InjectWorldsBatchResult;
using hydra3::tpu_host::kDefaultPayoffPl120;
using hydra3::tpu_host::kStepStatsExtCount;
using hydra3::tpu_host::LiveWallLe3BatchResult;
using hydra3::tpu_host::MahCuTpuPool;
using hydra3::tpu_host::RawKFlatBuffer;
using hydra3::tpu_host::RawKStageSpec;
using hydra3::tpu_host::repair_and_validate_riichi_worlds_batch;
using hydra3::tpu_host::RepairValidateRiichiBatchResult;
using hydra3::tpu_host::SafeBayesRiichiBatchResult;
using hydra3::tpu_host::sample_conserved_worlds_b1_b2;
using hydra3::tpu_host::sample_conserved_worlds_b1_b2_batch;
using hydra3::tpu_host::SampledWorldsResult;
using hydra3::tpu_host::SampleWorldsBatchOpts;
using hydra3::tpu_host::SampleWorldsBatchResult;
using hydra3::tpu_host::SearchSlotBank;
using hydra3::tpu_host::SliceU32;
using hydra3::tpu_host::Stage2WaveInput;
using hydra3::tpu_host::Stage2WaveRaggedInput;
using hydra3::tpu_host::StepAndPackResult;
using hydra3::tpu_host::StepEncodeOpts;
using hydra3::tpu_host::StepPack3OppArgs;
using hydra3::tpu_host::StepPackFlat4Result;
using hydra3::tpu_host::StepPackFlat4SplitResult;
using hydra3::tpu_host::StepPackFlatResult;
using hydra3::tpu_host::StepPackFlatSplitResult;
using hydra3::tpu_host::StepStatsOut;
using hydra3::tpu_host::TrueRonSettlementBatchResult;
using hydra3::tpu_host::TvCaptureOutBufs;
using hydra3::tpu_host::TvCaptureParams;
using hydra3::tpu_host::TvDirectCaptureArgs;
using hydra3::tpu_host::TvHostRingBridge;
using hydra3::tpu_host::TvPendingPoolPointers;
using hydra3::tpu_host::TvVerifiedRingPointers;
using hydra3::tpu_host::WorldPhysicsBatchResult;
using hydra3::tpu_host::WorldsPrivAndDealInResult;

namespace {

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_nd(
    const hydra3::tpu_host::AlignedSlab<T>& slab,
    const std::size_t (&shape)[N]
) {
    if (!slab.owner) {
        return nb::ndarray<nb::numpy, T>(slab.ptr, N, shape);
    }
    auto* holder = new std::shared_ptr<void>(slab.owner);
    nb::capsule owner(holder, [](void* p) noexcept {
        delete static_cast<std::shared_ptr<void>*>(p);
    });
    return nb::ndarray<nb::numpy, T>(slab.ptr, N, shape, std::move(owner));
}

#ifdef HYDRA3_HAS_BC_RUST
nb::dict bc_slot_to_dict(const BcTpuPrefetcher& pf, int slot_id) {
    const BcTpuSlotBuffers& sl = pf.slot_buffers(slot_id);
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

nb::dict bc_privq_slot_to_dict(const BcTpuPrefetcher& pf, int slot_id) {
    const BcTpuPrivqSlotBuffers& sl = pf.privq_slot_buffers(slot_id);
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

inline const std::uint8_t* require_u8_mask(
    const nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>& arr,
    int expected_len,
    const char* name
) {
    if (static_cast<int>(arr.shape(0)) != expected_len) {
        throw std::invalid_argument(std::string(name) + " length must equal batch_per_cohort");
    }
    const auto dt = arr.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            std::string(name) + " must be 1-byte contiguous bool/uint8/int8 array"
        );
    }
    return static_cast<const std::uint8_t*>(arr.data());
}

inline int parse_optional_tri_bool(const nb::object& obj, const char* name) {
    if (obj.is_none()) {
        return -1;
    }
    if (nb::isinstance<nb::bool_>(obj)) {
        return nb::cast<bool>(obj) ? 1 : 0;
    }
    throw std::invalid_argument(std::string(name) + " must be bool or None");
}

nb::dict imag_deal_batch_to_dict(const ImagDealBatch& ib) {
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

inline nb::tuple slice_tuple(SliceU32 s) {
    return nb::make_tuple(nb::int_(s.start), nb::int_(s.end));
}

inline nb::tuple eps_slice_tuple(EpsFlatSlice s) {
    return nb::make_tuple(nb::int_(s.start), nb::int_(s.end));
}

nb::dict eps_flat_slices_py(int bsz, int max_ev, int max_tr, int max_act, bool rel_attr_only) {
    const EpsFlatLayout L = compute_eps_flat_layout(bsz, max_ev, max_tr, max_act, rel_attr_only);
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

nb::dict eps_flat_pack_to_dict(const EpsFlatPack& fp) {
    const EpsFlatLayout& L = fp.layout;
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

nb::dict eps_2d_pack_to_dict(const Eps2DPack& p2d) {
    const Eps2DLayout& L = p2d.layout;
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

nb::dict flat_part_slices_py(int b_maj, int b_min, int wire_version, bool packed_tok_pub = false) {
    const FlatPartLayout L = compute_flat_part_layout(b_maj, b_min, wire_version, packed_tok_pub);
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

nb::dict flat_pub_slices_py(int bucket_size, int wire_version, bool packed_tok_pub = false) {
    if (bucket_size <= 0) {
        throw std::invalid_argument("flat_pub_slices: bucket_size must be positive");
    }
    const FlatPartLayout L = compute_flat_part_layout(bucket_size, 0, wire_version, packed_tok_pub);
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

nb::dict flat_part4_slices_py(
    int b_h,
    int b_o0,
    int b_o1,
    int b_o2,
    int wire_version,
    bool packed_tok_pub = false
) {
    const FlatPart4Layout L =
        compute_flat_part4_layout(b_h, b_o0, b_o1, b_o2, wire_version, packed_tok_pub);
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

nb::dict flat_boot_slices_py(int bsz, int wire_version, bool packed_tok_pub = false) {
    const FlatBootLayout L = compute_flat_boot_layout(bsz, wire_version, packed_tok_pub);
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

nb::dict flat_raw_k_slices_py(int k_steps, int bc, int wire_version, bool packed_tok_pub = false) {
    const FlatRawKLayout L = compute_flat_raw_k_layout(k_steps, bc, wire_version, packed_tok_pub);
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

nb::dict get_cohort_views(MahCuTpuPool& pool, int cohort) {
    CohortBuffers& bf = pool.buffers(cohort);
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
    d["step_stats_ext_u32"] = view_nd(bf.step_stats_ext_u32, {kStepStatsExtCount});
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

nb::dict get_partition_views(MahCuTpuPool& pool, int cohort) {
    CohortBuffers& bf = pool.buffers(cohort);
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

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_shared_nd(
    T* ptr,
    const std::shared_ptr<void>& owner_sp,
    const std::size_t (&shape)[N]
) {
    if (!owner_sp) {
        return nb::ndarray<nb::numpy, T>(ptr, N, shape);
    }
    auto* holder = new std::shared_ptr<void>(owner_sp);
    nb::capsule owner(holder, [](void* p) noexcept {
        delete static_cast<std::shared_ptr<void>*>(p);
    });
    return nb::ndarray<nb::numpy, T>(ptr, N, shape, std::move(owner));
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> copy_ptr_nd(
    const T* src,
    std::size_t n_elems,
    const std::size_t (&shape)[N]
) {
    auto* data = new T[std::max<std::size_t>(1U, n_elems)]{};
    if (n_elems > 0U && src != nullptr) {
        std::memcpy(data, src, n_elems * sizeof(T));
    }
    nb::capsule owner(data, [](void* p) noexcept {
        delete[] static_cast<T*>(p);
    });
    return nb::ndarray<nb::numpy, T>(data, N, shape, std::move(owner));
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_shared_nd_or_empty(
    T* ptr,
    const std::shared_ptr<void>& owner_sp,
    const std::size_t (&shape)[N]
) {
    std::size_t total = 1U;
    for (std::size_t i = 0; i < N; ++i) {
        total *= shape[i];
    }
    if (total == 0U || ptr == nullptr || !owner_sp) {
        return copy_ptr_nd<T>(nullptr, 0U, shape);
    }
    return view_shared_nd(ptr, owner_sp, shape);
}

inline std::int32_t* parse_opt_comb_out(
    const nb::object& obj,
    int expected_len,
    nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (static_cast<int>(hold.shape(0)) != expected_len) {
        throw std::invalid_argument("comb_out length must equal batch_per_cohort");
    }
    return hold.data();
}

inline const std::uint8_t* parse_opt_seat_is_minor(
    const nb::object& obj,
    int expected_batch,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold,
    bool& per_seat_mask
) {
    per_seat_mask = false;
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            "seat_is_minor must be 1-byte contiguous bool/uint8/int8 array"
        );
    }
    if (hold.ndim() == 1U && static_cast<int>(hold.shape(0)) == expected_batch) {
        per_seat_mask = false;
        return static_cast<const std::uint8_t*>(hold.data());
    }
    if (hold.ndim() == 2U && static_cast<int>(hold.shape(0)) == expected_batch &&
        hold.shape(1) == 4U) {
        per_seat_mask = true;
        return static_cast<const std::uint8_t*>(hold.data());
    }
    throw std::invalid_argument("seat_is_minor must have shape (B,) or (B, 4)");
}

inline const std::uint8_t* parse_opt_replacement_seat_is_minor(
    const nb::object& obj,
    int expected_batch,
    bool has_base_mask,
    bool per_seat_mask,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    if (!has_base_mask) {
        throw std::invalid_argument("replacement_seat_is_minor requires seat_is_minor");
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            "replacement_seat_is_minor must be 1-byte contiguous bool/uint8/int8 array"
        );
    }
    if (per_seat_mask) {
        if (hold.ndim() == 2U && static_cast<int>(hold.shape(0)) == expected_batch &&
            hold.shape(1) == 4U) {
            return static_cast<const std::uint8_t*>(hold.data());
        }
        throw std::invalid_argument(
            "replacement_seat_is_minor must have shape (B, 4) when seat_is_minor is (B, 4)"
        );
    }
    if (hold.ndim() == 1U && static_cast<int>(hold.shape(0)) == expected_batch) {
        return static_cast<const std::uint8_t*>(hold.data());
    }
    throw std::invalid_argument(
        "replacement_seat_is_minor must have shape (B,) when seat_is_minor is (B,)"
    );
}

inline const std::uint8_t* parse_opt_hero_seat_mask(
    const nb::object& obj,
    int expected_batch,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            "hero_seat_mask must be 1-byte contiguous bool/uint8/int8 array"
        );
    }
    if (hold.ndim() != 2U || static_cast<int>(hold.shape(0)) != expected_batch ||
        hold.shape(1) != 4U) {
        throw std::invalid_argument("hero_seat_mask must have shape (B, 4)");
    }
    return static_cast<const std::uint8_t*>(hold.data());
}

inline std::uint32_t* parse_opt_out_step_stats_u32(
    const nb::object& obj,
    nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (hold.shape(0) < kStepStatsExtCount) {
        throw std::invalid_argument("out_step_stats_u32 length must be >= 26");
    }
    return hold.data();
}

inline void write_opt_ev_trunc_cnt(const nb::object& obj, std::uint32_t ev_trunc) {
    if (obj.is_none()) {
        return;
    }
    auto arr = nb::cast<nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (arr.shape(0) < 1U) {
        throw std::invalid_argument("out_ev_trunc_cnt length must be >= 1");
    }
    const auto dt = arr.dtype();
    if (dt.bits == 32U && dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt)) {
        static_cast<std::uint32_t*>(arr.data())[0] = ev_trunc;
    } else if (
        dt.bits == 32U && dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int)
    ) {
        static_cast<std::int32_t*>(arr.data())[0] = static_cast<std::int32_t>(ev_trunc);
    } else if (
        dt.bits == 64U && dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int)
    ) {
        static_cast<std::int64_t*>(arr.data())[0] = static_cast<std::int64_t>(ev_trunc);
    } else {
        throw std::invalid_argument("out_ev_trunc_cnt must have uint32, int32, or int64 dtype");
    }
}

inline const std::int32_t* parse_opt_seat_opp_slot(
    const nb::object& obj,
    int expected_batch,
    const char* name,
    nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold =
        nb::cast<nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
            obj
        );
    if (static_cast<int>(hold.shape(0)) != expected_batch) {
        throw std::invalid_argument(std::string(name) + " shape must be (batch_per_cohort, 4)");
    }
    return hold.data();
}

inline std::uint8_t* parse_opt_out_u8_1d(
    const nb::object& obj,
    int expected_len,
    const char* name,
    nb::ndarray<std::uint8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<std::uint8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (static_cast<int>(hold.shape(0)) != expected_len) {
        throw std::invalid_argument(std::string(name) + " length must equal batch_per_cohort");
    }
    return hold.data();
}

inline std::int32_t* parse_opt_out_i32_1d(
    const nb::object& obj,
    int expected_len,
    const char* name,
    nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(obj);
    if (static_cast<int>(hold.shape(0)) != expected_len) {
        throw std::invalid_argument(std::string(name) + " length must equal batch_per_cohort");
    }
    return hold.data();
}

inline std::array<std::int32_t, 3> parse_opt_default_palette(const nb::object& obj) {
    if (obj.is_none()) {
        return {0, 0, 0};
    }
    auto seq = nb::cast<nb::sequence>(obj);
    if (nb::len(seq) != 3U) {
        throw std::invalid_argument("default_palette must have length 3");
    }
    return {
        nb::cast<std::int32_t>(seq[0]),
        nb::cast<std::int32_t>(seq[1]),
        nb::cast<std::int32_t>(seq[2])
    };
}

// Python-lifetime-safe wrapper around TvHostRingBridge: keeps nb::object references to all
// currently bound NumPy arrays (zero overhead on capture/commit; updated only on bind/rebind).
// Integrates with CPython cyclic GC via Py_tp_traverse/Py_tp_clear and exposes unbind() so
// owners can release bound array references deterministically on close().
struct PyTvHostRingBridge {
    TvHostRingBridge bridge;
    std::vector<nb::object> pool_refs;
    std::vector<nb::object> ring_refs;

    explicit PyTvHostRingBridge(const nb::object& default_u4_obj) {
        if (!default_u4_obj.is_none()) {
            set_default_u4(default_u4_obj);
        }
    }

    void unbind() {
        bridge.unbind();
        // Move to locals before decref so re-entrant Python destructors/GC never observe
        // partially cleared vectors.
        auto old_pool = std::move(pool_refs);
        auto old_ring = std::move(ring_refs);
        pool_refs.clear();
        ring_refs.clear();
    }

    void set_default_u4(const nb::object& u4_obj) {
        auto arr =
            nb::cast<nb::ndarray<const float, nb::shape<4>, nb::c_contig, nb::device::cpu>>(u4_obj);
        bridge.set_default_u4(arr.data());
    }

    struct ParsedTokStorage {
        std::uint16_t* tok_pub = nullptr;
        std::uint32_t* tok_tile_u32 = nullptr;
        std::uint16_t* tok_meta_u16 = nullptr;
        bool packed_tok_pub = false;
    };

    static ParsedTokStorage parse_tok_storage(
        const char* fn_name,
        const char* tag,
        int cap,
        const nb::object& tok_pub_obj,
        const nb::object& tok_tile_obj,
        const nb::object& tok_meta_obj,
        std::vector<nb::object>& refs
    ) {
        const bool has_pub = !tok_pub_obj.is_none();
        const bool has_tile = !tok_tile_obj.is_none();
        const bool has_meta = !tok_meta_obj.is_none();
        if (has_pub) {
            if (has_tile || has_meta) {
                throw std::invalid_argument(
                    std::string(fn_name) + ": " + tag +
                    " cannot provide both tok_pub and packed tok_tile/tok_meta"
                );
            }
            auto tok_arr = nb::cast<
                nb::ndarray<std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu>>(
                tok_pub_obj
            );
            if (static_cast<int>(tok_arr.shape(0)) != cap) {
                throw std::invalid_argument(
                    std::string(fn_name) + ": " + tag + "_tok_pub capacity mismatch"
                );
            }
            refs.push_back(tok_pub_obj);
            ParsedTokStorage out{};
            out.tok_pub = tok_arr.data();
            out.packed_tok_pub = false;
            return out;
        }
        if (!has_tile || !has_meta) {
            throw std::invalid_argument(
                std::string(fn_name) + ": " + tag +
                " requires either tok_pub or both tok_tile and tok_meta"
            );
        }
        auto tile_arr =
            nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, 384>, nb::c_contig, nb::device::cpu>>(
                tok_tile_obj
            );
        auto meta_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 5, 128>, nb::c_contig, nb::device::cpu>>(
            tok_meta_obj
        );
        if (static_cast<int>(tile_arr.shape(0)) != cap ||
            static_cast<int>(meta_arr.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string(fn_name) + ": " + tag + " packed tok_tile/tok_meta capacity mismatch"
            );
        }
        refs.push_back(tok_tile_obj);
        refs.push_back(tok_meta_obj);
        ParsedTokStorage out{};
        out.tok_tile_u32 = tile_arr.data();
        out.tok_meta_u16 = meta_arr.data();
        out.packed_tok_pub = true;
        return out;
    }

    void bind_pending_pool(
        const nb::object& tok_pub_obj,
        const nb::object& priv_extra_obj,
        const nb::object& events_obj,
        const nb::object& event_lens_obj,
        const nb::object& ch_desc_obj,
        const nb::object& seat_obj,
        const nb::object& weight_obj,
        const nb::object& u4_obj,
        const nb::object& tok_ext_obj,
        const nb::object& ch_cand_feat_obj,
        const nb::object& tok_tile_obj,
        const nb::object& tok_meta_obj
    ) {
        auto priv_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
            priv_extra_obj
        );
        auto ev_arr =
            nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>>(
                events_obj
            );
        auto el_arr =
            nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                event_lens_obj
            );
        auto desc_arr =
            nb::cast<nb::ndarray<std::int8_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                ch_desc_obj
            );
        auto seat_arr =
            nb::cast<nb::ndarray<std::int8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                seat_obj
            );

        const int cap = static_cast<int>(priv_arr.shape(0));
        const int max_ev = static_cast<int>(ev_arr.shape(1));
        if (static_cast<int>(ev_arr.shape(0)) != cap || static_cast<int>(el_arr.shape(0)) != cap ||
            static_cast<int>(desc_arr.shape(0)) != cap ||
            static_cast<int>(seat_arr.shape(0)) != cap) {
            throw std::invalid_argument(
                "bind_pending_pool: all pending pool arrays must share the same leading capacity"
            );
        }

        std::vector<nb::object> new_refs;
        new_refs.reserve(12U);
        const ParsedTokStorage tok = parse_tok_storage(
            "bind_pending_pool",
            "pool",
            cap,
            tok_pub_obj,
            tok_tile_obj,
            tok_meta_obj,
            new_refs
        );

        TvPendingPoolPointers ptrs{};
        ptrs.cap = cap;
        ptrs.max_events = max_ev;
        ptrs.tok_pub = tok.tok_pub;
        ptrs.tok_tile_u32 = tok.tok_tile_u32;
        ptrs.tok_meta_u16 = tok.tok_meta_u16;
        ptrs.packed_tok_pub = tok.packed_tok_pub;
        ptrs.priv_extra = priv_arr.data();
        ptrs.events = ev_arr.data();
        ptrs.event_lens = el_arr.data();
        ptrs.ch_desc = desc_arr.data();
        ptrs.seat = seat_arr.data();

        new_refs.push_back(priv_extra_obj);
        new_refs.push_back(events_obj);
        new_refs.push_back(event_lens_obj);
        new_refs.push_back(ch_desc_obj);
        new_refs.push_back(seat_obj);

        if (!weight_obj.is_none()) {
            auto w_arr = nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                weight_obj
            );
            if (static_cast<int>(w_arr.shape(0)) != cap) {
                throw std::invalid_argument("bind_pending_pool: pool_weight length mismatch");
            }
            ptrs.weight = w_arr.data();
            new_refs.push_back(weight_obj);
        }
        if (!u4_obj.is_none()) {
            auto u4_arr =
                nb::cast<nb::ndarray<float, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
                    u4_obj
                );
            if (static_cast<int>(u4_arr.shape(0)) != cap) {
                throw std::invalid_argument("bind_pending_pool: pool_u4 length mismatch");
            }
            ptrs.u4 = u4_arr.data();
            new_refs.push_back(u4_obj);
        }
        if (!tok_ext_obj.is_none()) {
            auto ext_arr = nb::cast<
                nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
                tok_ext_obj
            );
            if (static_cast<int>(ext_arr.shape(0)) != cap) {
                throw std::invalid_argument("bind_pending_pool: pool_tok_ext length mismatch");
            }
            ptrs.tok_ext = ext_arr.data();
            new_refs.push_back(tok_ext_obj);
        }
        if (!ch_cand_feat_obj.is_none()) {
            auto cf_arr = nb::cast<
                nb::ndarray<std::uint16_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                ch_cand_feat_obj
            );
            if (static_cast<int>(cf_arr.shape(0)) != cap) {
                throw std::invalid_argument("bind_pending_pool: pool_ch_cand_feat length mismatch");
            }
            ptrs.ch_cand_feat = cf_arr.data();
            new_refs.push_back(ch_cand_feat_obj);
        }

        bridge.bind_pending_pool(ptrs);
        pool_refs = std::move(new_refs);
    }

    static TvVerifiedRingPointers parse_verified_ring(
        const char* tag,
        const nb::object& tok_pub_obj,
        const nb::object& priv_extra_obj,
        const nb::object& events_obj,
        const nb::object& event_lens_obj,
        const nb::object& ch_desc_obj,
        const nb::object& ret_obj,
        const nb::object& rk4_obj,
        const nb::object& seat_obj,
        const nb::object& rank4_obj,
        const nb::object& weight_obj,
        const nb::object& u4_obj,
        const nb::object& tok_ext_obj,
        const nb::object& ch_cand_feat_obj,
        const nb::object& tok_tile_obj,
        const nb::object& tok_meta_obj,
        std::vector<nb::object>& refs
    ) {
        auto priv_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
            priv_extra_obj
        );
        auto ev_arr =
            nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>>(
                events_obj
            );
        auto el_arr =
            nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                event_lens_obj
            );
        auto desc_arr =
            nb::cast<nb::ndarray<std::int8_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                ch_desc_obj
            );
        const int cap = static_cast<int>(priv_arr.shape(0));
        const int max_ev = static_cast<int>(ev_arr.shape(1));
        if (static_cast<int>(ev_arr.shape(0)) != cap || static_cast<int>(el_arr.shape(0)) != cap ||
            static_cast<int>(desc_arr.shape(0)) != cap) {
            throw std::invalid_argument(
                std::string("bind_verified_rings: ") + tag + " core ring capacity mismatch"
            );
        }

        const ParsedTokStorage tok = parse_tok_storage(
            "bind_verified_rings",
            tag,
            cap,
            tok_pub_obj,
            tok_tile_obj,
            tok_meta_obj,
            refs
        );

        TvVerifiedRingPointers r{};
        r.cap = cap;
        r.max_events = max_ev;
        r.tok_pub = tok.tok_pub;
        r.tok_tile_u32 = tok.tok_tile_u32;
        r.tok_meta_u16 = tok.tok_meta_u16;
        r.packed_tok_pub = tok.packed_tok_pub;
        r.priv_extra = priv_arr.data();
        r.events = ev_arr.data();
        r.event_lens = el_arr.data();
        r.ch_desc = desc_arr.data();
        refs.push_back(priv_extra_obj);
        refs.push_back(events_obj);
        refs.push_back(event_lens_obj);
        refs.push_back(ch_desc_obj);

        if (!ret_obj.is_none()) {
            auto a =
                nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(ret_obj);
            if (static_cast<int>(a.shape(0)) != cap) {
                throw std::invalid_argument(
                    std::string("bind_verified_rings: ") + tag + "_ret length mismatch"
                );
            }
            r.ret = a.data();
            refs.push_back(ret_obj);
        }
        if (!rk4_obj.is_none()) {
            auto a =
                nb::cast<nb::ndarray<float, nb::shape<-1, 4, 4>, nb::c_contig, nb::device::cpu>>(
                    rk4_obj
                );
            if (static_cast<int>(a.shape(0)) != cap) {
                throw std::invalid_argument(
                    std::string("bind_verified_rings: ") + tag + "_rk4 length mismatch"
                );
            }
            r.rk4 = a.data();
            refs.push_back(rk4_obj);
        }
        if (!seat_obj.is_none()) {
            auto a =
                nb::cast<nb::ndarray<std::int8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                    seat_obj
                );
            if (static_cast<int>(a.shape(0)) != cap) {
                throw std::invalid_argument(
                    std::string("bind_verified_rings: ") + tag + "_seat length mismatch"
                );
            }
            r.seat = a.data();
            refs.push_back(seat_obj);
        }
        if (!rank4_obj.is_none()) {
            auto a =
                nb::cast<nb::ndarray<std::int8_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
                    rank4_obj
                );
            if (static_cast<int>(a.shape(0)) != cap) {
                throw std::invalid_argument(
                    std::string("bind_verified_rings: ") + tag + "_rank4 length mismatch"
                );
            }
            r.rank4 = a.data();
            refs.push_back(rank4_obj);
        }
        if (!weight_obj.is_none()) {
            auto a = nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                weight_obj
            );
            if (static_cast<int>(a.shape(0)) != cap) {
                throw std::invalid_argument(
                    std::string("bind_verified_rings: ") + tag + "_weight length mismatch"
                );
            }
            r.weight = a.data();
            refs.push_back(weight_obj);
        }
        if (!u4_obj.is_none()) {
            auto a = nb::cast<nb::ndarray<float, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
                u4_obj
            );
            if (static_cast<int>(a.shape(0)) != cap) {
                throw std::invalid_argument(
                    std::string("bind_verified_rings: ") + tag + "_u4 length mismatch"
                );
            }
            r.u4 = a.data();
            refs.push_back(u4_obj);
        }
        if (!tok_ext_obj.is_none()) {
            auto a = nb::cast<
                nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
                tok_ext_obj
            );
            if (static_cast<int>(a.shape(0)) != cap) {
                throw std::invalid_argument(
                    std::string("bind_verified_rings: ") + tag + "_tok_ext length mismatch"
                );
            }
            r.tok_ext = a.data();
            refs.push_back(tok_ext_obj);
        }
        if (!ch_cand_feat_obj.is_none()) {
            auto a = nb::cast<
                nb::ndarray<std::uint16_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                ch_cand_feat_obj
            );
            if (static_cast<int>(a.shape(0)) != cap) {
                throw std::invalid_argument(
                    std::string("bind_verified_rings: ") + tag + "_ch_cand_feat length mismatch"
                );
            }
            r.ch_cand_feat = a.data();
            refs.push_back(ch_cand_feat_obj);
        }
        return r;
    }

    void bind_verified_rings(
        const nb::object& v_tok_pub,
        const nb::object& v_priv_extra,
        const nb::object& v_events,
        const nb::object& v_event_lens,
        const nb::object& v_ch_desc,
        const nb::object& u_tok_pub,
        const nb::object& u_priv_extra,
        const nb::object& u_events,
        const nb::object& u_event_lens,
        const nb::object& u_ch_desc,
        const nb::object& v_ret,
        const nb::object& v_rk4,
        const nb::object& v_seat,
        const nb::object& v_rank4,
        const nb::object& v_weight,
        const nb::object& v_u4,
        const nb::object& v_tok_ext,
        const nb::object& v_ch_cand_feat,
        const nb::object& u_ret,
        const nb::object& u_rk4,
        const nb::object& u_seat,
        const nb::object& u_rank4,
        const nb::object& u_weight,
        const nb::object& u_u4,
        const nb::object& u_tok_ext,
        const nb::object& u_ch_cand_feat,
        const nb::object& default_u4_obj,
        const nb::object& v_tok_tile,
        const nb::object& v_tok_meta,
        const nb::object& u_tok_tile,
        const nb::object& u_tok_meta
    ) {
        std::vector<nb::object> new_refs;
        new_refs.reserve(30U);
        const TvVerifiedRingPointers v_ptrs = parse_verified_ring(
            "v",
            v_tok_pub,
            v_priv_extra,
            v_events,
            v_event_lens,
            v_ch_desc,
            v_ret,
            v_rk4,
            v_seat,
            v_rank4,
            v_weight,
            v_u4,
            v_tok_ext,
            v_ch_cand_feat,
            v_tok_tile,
            v_tok_meta,
            new_refs
        );
        const TvVerifiedRingPointers u_ptrs = parse_verified_ring(
            "u",
            u_tok_pub,
            u_priv_extra,
            u_events,
            u_event_lens,
            u_ch_desc,
            u_ret,
            u_rk4,
            u_seat,
            u_rank4,
            u_weight,
            u_u4,
            u_tok_ext,
            u_ch_cand_feat,
            u_tok_tile,
            u_tok_meta,
            new_refs
        );
        const float* u4_ptr = nullptr;
        nb::ndarray<const float, nb::shape<4>, nb::c_contig, nb::device::cpu> u4_hold;
        if (!default_u4_obj.is_none()) {
            u4_hold =
                nb::cast<nb::ndarray<const float, nb::shape<4>, nb::c_contig, nb::device::cpu>>(
                    default_u4_obj
                );
            u4_ptr = u4_hold.data();
        }
        bridge.bind_verified_rings(v_ptrs, u_ptrs, u4_ptr);
        ring_refs = std::move(new_refs);
    }

    int capture_uniform_direct(
        const MahCuTpuPool& pool,
        int cohort,
        float c_tv,
        float p_calib,
        int crn_group,
        int total_lanes,
        std::uint64_t step_seed,
        const nb::object& hero_mask_obj,
        nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> ch_local,
        const nb::object& u4_act_obj,
        nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> free_slots,
        int n_free_avail,
        nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> out_gids,
        nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> out_used_slots,
        bool uniform_train,
        const nb::object& u4_seat_prof_obj,
        const nb::object& mu_u4_table_obj,
        bool pop_from_back
    ) const {
        const int batch = pool.batch_per_cohort();
        if (static_cast<int>(ch_local.shape(0)) != batch) {
            throw std::invalid_argument("capture_uniform_direct: ch_local length != batch");
        }
        const int eff_free =
            (n_free_avail < 0) ? static_cast<int>(free_slots.shape(0)) : n_free_avail;
        if (eff_free > static_cast<int>(free_slots.shape(0))) {
            throw std::invalid_argument(
                "capture_uniform_direct: n_free_avail exceeds len(free_slots)"
            );
        }

        TvDirectCaptureArgs args{};
        args.cohort = cohort;
        args.c_tv = c_tv;
        args.p_calib = p_calib;
        args.crn_group = crn_group;
        args.total_lanes = total_lanes;
        args.step_seed = step_seed;
        args.ch_local = ch_local.data();
        args.free_slots = free_slots.data();
        args.n_free_avail = eff_free;
        args.out_gids = out_gids.data();
        args.out_used_slots = out_used_slots.data();
        args.out_cap = static_cast<int>(std::min(out_gids.shape(0), out_used_slots.shape(0)));
        args.uniform_train = uniform_train;
        args.pop_from_back = pop_from_back;

        nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> hm_hold;
        if (!hero_mask_obj.is_none()) {
            hm_hold =
                nb::cast<nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>>(hero_mask_obj);
            args.hero_mask = require_u8_mask(hm_hold, batch, "hero_mask");
        }
        nb::ndarray<const float, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu> u4_hold;
        if (!u4_act_obj.is_none()) {
            u4_hold =
                nb::cast<nb::ndarray<const float, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
                    u4_act_obj
                );
            if (static_cast<int>(u4_hold.shape(0)) != batch) {
                throw std::invalid_argument(
                    "capture_uniform_direct: u4_act shape must be (batch, 4)"
                );
            }
            args.u4_act = u4_hold.data();
        }
        nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu> prof_hold;
        nb::ndarray<const float, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu> mu_hold;
        if (!u4_seat_prof_obj.is_none() && !mu_u4_table_obj.is_none()) {
            prof_hold = nb::cast<
                nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
                u4_seat_prof_obj
            );
            mu_hold =
                nb::cast<nb::ndarray<const float, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>>(
                    mu_u4_table_obj
                );
            if (static_cast<int>(prof_hold.shape(0)) != batch) {
                throw std::invalid_argument(
                    "capture_uniform_direct: u4_seat_prof shape must be (batch, 4)"
                );
            }
            args.u4_seat_prof = prof_hold.data();
            args.mu_u4_table = mu_hold.data();
            args.mu_k = static_cast<int>(mu_hold.shape(0));
        }

        // Keep the GIL held for small captures (<= 32 rows, ~5-15 us) to avoid GIL-hijack stalls
        // from background H2D threads; release the GIL only for large captures (> 32 rows).
        constexpr int kSmallCaptureGilThreshold = 32;
        return bridge.capture_direct_with_runner(pool, args, [](int n_cap, auto&& do_copy) {
            std::optional<nb::gil_scoped_release> release;
            if (n_cap > kSmallCaptureGilThreshold) {
                release.emplace();
            }
            do_copy();
        });
    }

    int commit_slots_direct(
        nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> src_slots,
        const nb::object& dst_indices_obj,
        int n_rows,
        bool to_calib,
        nb::ndarray<nb::ro, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu> rank4_per_row,
        int dst_start_ptr
    ) const {
        if (n_rows < 0) {
            throw std::invalid_argument("commit_slots_direct: n_rows must be non-negative");
        }
        if (n_rows == 0) {
            return 0;
        }
        if (static_cast<int>(src_slots.shape(0)) < n_rows) {
            throw std::invalid_argument("commit_slots_direct: len(src_slots) < n_rows");
        }
        if (static_cast<int>(rank4_per_row.shape(0)) < n_rows) {
            throw std::invalid_argument("commit_slots_direct: rank4_per_row rows < n_rows");
        }

        const std::int32_t* dst_ptr = nullptr;
        nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> dst_hold;
        if (!dst_indices_obj.is_none()) {
            dst_hold = nb::cast<
                nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                dst_indices_obj
            );
            if (static_cast<int>(dst_hold.shape(0)) < n_rows) {
                throw std::invalid_argument("commit_slots_direct: len(dst_indices) < n_rows");
            }
            dst_ptr = dst_hold.data();
        }

        const std::int8_t* r4_ptr = nullptr;
        std::vector<std::int8_t> r4_tmp;
        const auto dt = rank4_per_row.dtype();
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 8U) {
            r4_ptr = static_cast<const std::int8_t*>(rank4_per_row.data());
        } else if (
            dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U
        ) {
            const auto* src32 = static_cast<const std::int32_t*>(rank4_per_row.data());
            const std::size_t n4 = static_cast<std::size_t>(n_rows) * 4U;
            r4_tmp.resize(n4);
            for (std::size_t i = 0; i < n4; ++i) {
                r4_tmp[i] = static_cast<std::int8_t>(std::clamp<std::int32_t>(src32[i], 0, 3));
            }
            r4_ptr = r4_tmp.data();
        } else {
            throw std::invalid_argument(
                "commit_slots_direct: rank4_per_row must have int8 or int32 dtype"
            );
        }

        const auto* src_ptr = src_slots.data();
        constexpr int kSmallCommitGilThreshold = 32;
        std::optional<nb::gil_scoped_release> release;
        if (n_rows > kSmallCommitGilThreshold) {
            release.emplace();
        }
        return bridge
            .commit_slots_direct(src_ptr, dst_ptr, n_rows, to_calib, r4_ptr, dst_start_ptr);
    }
};

int py_tv_bridge_tp_traverse(PyObject* self, visitproc visit, void* arg) {
    Py_VISIT(Py_TYPE(self));
    if (!nb::inst_ready(self)) {
        return 0;
    }
    auto* obj = nb::inst_ptr<PyTvHostRingBridge>(self);
    if (obj == nullptr) {
        return 0;
    }
    for (const auto& ref : obj->pool_refs) {
        Py_VISIT(ref.ptr());
    }
    for (const auto& ref : obj->ring_refs) {
        Py_VISIT(ref.ptr());
    }
    return 0;
}

int py_tv_bridge_tp_clear(PyObject* self) {
    if (!nb::inst_ready(self)) {
        return 0;
    }
    auto* obj = nb::inst_ptr<PyTvHostRingBridge>(self);
    if (obj != nullptr) {
        obj->unbind();
    }
    return 0;
}

nb::ndarray<nb::numpy, std::int32_t> select_tv_capture_py(
    const MahCuTpuPool& pool,
    int cohort,
    float c_tv,
    float p_calib,
    int crn_group,
    int total_lanes,
    std::uint64_t step_seed,
    const nb::object& hero_mask_obj,
    bool uniform_train
) {
    const std::uint8_t* hm_ptr = nullptr;
    nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> hm_arr;
    if (!hero_mask_obj.is_none()) {
        hm_arr = nb::cast<nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>>(hero_mask_obj);
        hm_ptr = require_u8_mask(hm_arr, pool.batch_per_cohort(), "hero_mask");
    }
    std::vector<std::int32_t> sel;
    {
        nb::gil_scoped_release release;
        sel = pool.select_tv_capture(
            cohort,
            c_tv,
            p_calib,
            crn_group,
            total_lanes,
            step_seed,
            hm_ptr,
            uniform_train
        );
    }
    const std::size_t n = sel.size();
    return copy_ptr_nd(sel.data(), n, {n});
}

int select_tv_capture_into_py(
    const MahCuTpuPool& pool,
    int cohort,
    float c_tv,
    float p_calib,
    int crn_group,
    int total_lanes,
    std::uint64_t step_seed,
    nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> out_game_id,
    const nb::object& hero_mask_obj,
    const nb::object& ch_local_obj,
    const nb::object& out_tok_pub_obj,
    const nb::object& out_priv_extra_obj,
    const nb::object& out_events_obj,
    const nb::object& out_event_lens_obj,
    const nb::object& out_ch_desc_obj,
    const nb::object& out_seat_obj,
    const nb::object& out_weight_obj,
    const nb::object& out_tok_ext_obj,
    const nb::object& out_ch_cand_feat_obj,
    bool uniform_train,
    const nb::object& out_tok_tile_u32_obj = nb::none(),
    const nb::object& out_tok_meta_u16_obj = nb::none()
) {
    const int cap = static_cast<int>(out_game_id.shape(0));
    const int batch = pool.batch_per_cohort();
    const int max_ev = pool.max_events();

    TvCaptureParams params{};
    params.c_tv = c_tv;
    params.p_calib = p_calib;
    params.crn_group = crn_group;
    params.total_lanes = total_lanes;
    params.step_seed = step_seed;
    params.uniform_train = uniform_train;

    TvCaptureOutBufs out{};
    out.capacity = cap;
    out.out_game_id = out_game_id.data();

    nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> hm_arr;
    if (!hero_mask_obj.is_none()) {
        hm_arr = nb::cast<nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>>(hero_mask_obj);
        params.hero_mask = require_u8_mask(hm_arr, batch, "hero_mask");
    }

    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> ch_arr;
    if (!ch_local_obj.is_none()) {
        ch_arr =
            nb::cast<nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                ch_local_obj
            );
        if (static_cast<int>(ch_arr.shape(0)) != batch) {
            throw std::invalid_argument("ch_local length must equal batch_per_cohort");
        }
        out.ch_local = ch_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu> tok_arr;
    if (!out_tok_pub_obj.is_none()) {
        tok_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu>>(
            out_tok_pub_obj
        );
        if (static_cast<int>(tok_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_tok_pub leading dim must be >= len(out_game_id)");
        }
        out.out_tok_pub = tok_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu> priv_arr;
    if (!out_priv_extra_obj.is_none()) {
        priv_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
            out_priv_extra_obj
        );
        if (static_cast<int>(priv_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_priv_extra leading dim must be >= len(out_game_id)");
        }
        out.out_priv_extra = priv_arr.data();
    }

    nb::ndarray<std::uint32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> ev_arr;
    if (!out_events_obj.is_none()) {
        ev_arr =
            nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>>(
                out_events_obj
            );
        if (static_cast<int>(ev_arr.shape(0)) < cap ||
            static_cast<int>(ev_arr.shape(1)) != max_ev) {
            throw std::invalid_argument(
                "out_events shape must be (>= len(out_game_id), max_events)"
            );
        }
        out.out_events = ev_arr.data();
    }

    nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> el_arr;
    if (!out_event_lens_obj.is_none()) {
        el_arr = nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
            out_event_lens_obj
        );
        if (static_cast<int>(el_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_event_lens length must be >= len(out_game_id)");
        }
        out.out_event_lens = el_arr.data();
    }

    nb::ndarray<std::int8_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu> desc_arr;
    if (!out_ch_desc_obj.is_none()) {
        desc_arr =
            nb::cast<nb::ndarray<std::int8_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                out_ch_desc_obj
            );
        if (static_cast<int>(desc_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_ch_desc leading dim must be >= len(out_game_id)");
        }
        out.out_ch_desc = desc_arr.data();
    }

    nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> seat_arr;
    if (!out_seat_obj.is_none()) {
        seat_arr =
            nb::cast<nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>>(out_seat_obj);
        if (static_cast<int>(seat_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_seat length must be >= len(out_game_id)");
        }
        const auto dt = seat_arr.dtype();
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 8U) {
            out.out_seat_i8 = static_cast<std::int8_t*>(seat_arr.data());
        } else if (
            dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U
        ) {
            out.out_seat_i32 = static_cast<std::int32_t*>(seat_arr.data());
        } else {
            throw std::invalid_argument("out_seat must have int8 or int32 dtype");
        }
    }

    nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu> w_arr;
    if (!out_weight_obj.is_none()) {
        w_arr = nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
            out_weight_obj
        );
        if (static_cast<int>(w_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_weight length must be >= len(out_game_id)");
        }
        out.out_weight = w_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu> ext_arr;
    if (!out_tok_ext_obj.is_none()) {
        ext_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
            out_tok_ext_obj
        );
        if (static_cast<int>(ext_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_tok_ext leading dim must be >= len(out_game_id)");
        }
        out.out_tok_ext = ext_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu> cf_arr;
    if (!out_ch_cand_feat_obj.is_none()) {
        cf_arr =
            nb::cast<nb::ndarray<std::uint16_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                out_ch_cand_feat_obj
            );
        if (static_cast<int>(cf_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_ch_cand_feat leading dim must be >= len(out_game_id)");
        }
        out.out_ch_cand_feat = cf_arr.data();
    }

    nb::ndarray<std::uint32_t, nb::shape<-1, 384>, nb::c_contig, nb::device::cpu> tile_arr;
    if (!out_tok_tile_u32_obj.is_none()) {
        tile_arr =
            nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, 384>, nb::c_contig, nb::device::cpu>>(
                out_tok_tile_u32_obj
            );
        if (static_cast<int>(tile_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_tok_tile_u32 leading dim must be >= len(out_game_id)");
        }
        out.out_tok_tile_u32 = tile_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 5, 128>, nb::c_contig, nb::device::cpu> meta_arr;
    if (!out_tok_meta_u16_obj.is_none()) {
        meta_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 5, 128>, nb::c_contig, nb::device::cpu>>(
            out_tok_meta_u16_obj
        );
        if (static_cast<int>(meta_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_tok_meta_u16 leading dim must be >= len(out_game_id)");
        }
        out.out_tok_meta_u16 = meta_arr.data();
    }

    nb::gil_scoped_release release;
    return pool.select_tv_capture_into(cohort, params, out);
}

std::vector<int> parse_bucket_seq(const nb::object& obj, const char* name) {
    if (obj.is_none()) {
        return {};
    }
    std::vector<int> out;
    try {
        for (nb::handle item : obj) {
            if (nb::isinstance<nb::bool_>(item)) {
                throw std::invalid_argument(std::string(name) + " must not contain bool values");
            }
            out.push_back(nb::cast<int>(item));
        }
    } catch (const nb::cast_error&) {
        throw std::invalid_argument(std::string(name) + " must be a sequence of ints");
    }
    return out;
}

std::vector<int> parse_bucket_int_or_seq(const nb::object& obj, const char* name) {
    if (obj.is_none()) {
        return {};
    }
    if (nb::isinstance<nb::int_>(obj) && !nb::isinstance<nb::bool_>(obj)) {
        const int v = nb::cast<int>(obj);
        return (v > 0) ? std::vector<int>{v} : std::vector<int>{};
    }
    return parse_bucket_seq(obj, name);
}

std::array<std::array<std::uint8_t, 4>, 3> parse_mixed_rel_patterns(const nb::object& obj) {
    std::array<std::array<std::uint8_t, 4>, 3> pats{};
    if (nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj)) {
        std::size_t r = 0U;
        for (nb::handle row : obj) {
            if (r >= 3U) {
                throw std::invalid_argument("rel_patterns must have shape (3, 4)");
            }
            std::size_t c = 0U;
            for (nb::handle val : row) {
                if (c >= 4U) {
                    throw std::invalid_argument("rel_patterns must have shape (3, 4)");
                }
                const int iv = nb::cast<int>(val);
                if (iv < 0 || iv > 255) {
                    throw std::invalid_argument("rel_patterns entries must be in [0, 255]");
                }
                pats[r][c] = static_cast<std::uint8_t>(iv);
                ++c;
            }
            if (c != 4U) {
                throw std::invalid_argument("rel_patterns must have shape (3, 4)");
            }
            ++r;
        }
        if (r != 3U) {
            throw std::invalid_argument("rel_patterns must have shape (3, 4)");
        }
        return pats;
    }
    auto arr = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    if (arr.ndim() != 2U || arr.shape(0) != 3U || arr.shape(1) != 4U) {
        throw std::invalid_argument("rel_patterns ndarray must have shape (3, 4)");
    }
    const auto dt = arr.dtype();
    auto read_elem = [&](std::size_t idx) -> int {
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) && dt.bits == 8U) {
            return static_cast<int>(static_cast<const std::uint8_t*>(arr.data())[idx]);
        }
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 8U) {
            return static_cast<int>(static_cast<const std::int8_t*>(arr.data())[idx]);
        }
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U) {
            return static_cast<int>(static_cast<const std::int32_t*>(arr.data())[idx]);
        }
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 64U) {
            return static_cast<int>(static_cast<const std::int64_t*>(arr.data())[idx]);
        }
        throw std::invalid_argument("rel_patterns ndarray must have uint8/int8/int32/int64 dtype");
    };
    for (std::size_t r = 0U; r < 3U; ++r) {
        for (std::size_t c = 0U; c < 4U; ++c) {
            const int iv = read_elem(r * 4U + c);
            if (iv < 0 || iv > 255) {
                throw std::invalid_argument("rel_patterns entries must be in [0, 255]");
            }
            pats[r][c] = static_cast<std::uint8_t>(iv);
        }
    }
    return pats;
}

struct OptionalInt32Arg {
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hold;
    std::vector<std::int32_t> owned;
    const std::int32_t* ptr = nullptr;
    int len = 0;

    void parse(const nb::object& obj, const char* name) {
        if (obj.is_none()) {
            return;
        }
        hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
        if (hold.ndim() != 1U) {
            throw std::invalid_argument(std::string(name) + " must be a 1D contiguous CPU array");
        }
        len = static_cast<int>(hold.shape(0));
        const auto dt = hold.dtype();
        if (dt.lanes != 1U) {
            throw std::invalid_argument(std::string(name) + " must have scalar dtype");
        }
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U) {
            ptr = static_cast<const std::int32_t*>(hold.data());
            return;
        }
        owned.resize(static_cast<std::size_t>(std::max(0, len)));
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 64U) {
            const auto* src = static_cast<const std::int64_t*>(hold.data());
            for (int i = 0; i < len; ++i) {
                owned[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(src[i]);
            }
        } else if (
            dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) && dt.bits == 32U
        ) {
            const auto* src = static_cast<const std::uint32_t*>(hold.data());
            for (int i = 0; i < len; ++i) {
                owned[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(src[i]);
            }
        } else {
            throw std::invalid_argument(std::string(name) + " must have int32/int64/uint32 dtype");
        }
        ptr = owned.data();
    }
};

void parse_int32_1d_or_seq(const nb::object& obj, const char* name, OptionalInt32Arg& out) {
    if (obj.is_none()) {
        return;
    }
    if (nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj)) {
        out.owned.clear();
        try {
            for (nb::handle item : obj) {
                if (PyBool_Check(item.ptr())) {
                    throw std::invalid_argument(
                        std::string(name) + " must not contain bool values"
                    );
                }
                out.owned.push_back(nb::cast<std::int32_t>(item));
            }
        } catch (const nb::cast_error&) {
            throw std::invalid_argument(std::string(name) + " must be a sequence of ints");
        }
        out.len = static_cast<int>(out.owned.size());
        out.ptr = out.owned.empty() ? nullptr : out.owned.data();
        return;
    }
    out.parse(obj, name);
}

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

nb::dict eps_batch_buf_to_dict(const std::shared_ptr<EpsilonBatchBuffers>& eb_ptr, std::size_t bo) {
    const std::shared_ptr<void> owner_sp = std::static_pointer_cast<void>(eb_ptr);
    EpsilonBatchBuffers& eb = *eb_ptr;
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

nb::dict ext_cohort_prep_to_dict(const ExtEvalPool& pool, int cohort_idx) {
    const ExtCohort& coh = pool.cohort(cohort_idx);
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
        const ExtOppKind ok = pool.opp_kind();
        if (ok == ExtOppKind::kMortal) {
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
        } else if (ok == ExtOppKind::kEpsilon) {
            const std::shared_ptr<EpsilonBatchBuffers>& eb_ptr =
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
                const std::shared_ptr<EpsilonBatchBuffers>& eb_s =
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
        } else if (ok == ExtOppKind::kV71) {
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

nb::dict ext_mortal_p2_to_dict(const ExtEvalPool& pool, int cohort_idx) {
    const ExtCohort& coh = pool.cohort(cohort_idx);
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

nb::dict ext_harvest_to_dict(const ExtHarvestResult& h) {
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

nb::dict ext_mixed_records_to_dict(const std::vector<MixedGameRecord>& recs) {
    const std::size_t n = recs.size();
    constexpr std::size_t kC20 = 20U;
    std::vector<std::int32_t> quad(n);
    std::vector<std::uint8_t> seat_o(n);
    std::vector<std::uint8_t> seat_policy(n * 4U);
    std::vector<std::uint8_t> rank4(n * 4U);
    std::vector<std::int32_t> score4(n * 4U);
    std::vector<float> cv_o(n * kC20);
    for (std::size_t i = 0U; i < n; ++i) {
        const MixedGameRecord& r = recs[i];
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

nb::dict ext_cohort_terminal_results_to_dict(const ExtCohortTerminalResults& r) {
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

nb::dict epsilon_single_row_to_dict(const EpsilonSingleRow& r) {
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

nb::dict sampled_batch_to_dict(const ExtParityHelper::SampledBatch& sb, bool include_nchw) {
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

inline mahcu::State state_from_bytes(const nb::bytes& raw, const char* fn) {
    if (raw.size() != sizeof(mahcu::State)) {
        throw std::invalid_argument(
            std::string(fn) + ": state_bytes size mismatch (got " + std::to_string(raw.size()) +
            ", expected " + std::to_string(sizeof(mahcu::State)) + ")"
        );
    }
    mahcu::State st{};
    std::memcpy(&st, raw.c_str(), sizeof(mahcu::State));
    return st;
}

inline std::vector<mahcu::State> parse_state_bytes_list(const nb::object& obj, const char* fn) {
    if (nb::isinstance<nb::bytes>(obj)) {
        throw std::invalid_argument(
            std::string(fn) + ": state_bytes_list must be a sequence of bytes, not bytes"
        );
    }
    std::vector<mahcu::State> roots;
    for (nb::handle item : obj) {
        roots.push_back(state_from_bytes(nb::cast<nb::bytes>(item), fn));
    }
    return roots;
}

inline const std::uint8_t* parse_opt_u8_flat(
    const nb::object& obj,
    std::size_t expected_elems,
    const char* name,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            std::string(name) + " must be contiguous 1-byte bool/uint8/int8 array"
        );
    }
    std::size_t tot = 1U;
    for (std::size_t d = 0U; d < hold.ndim(); ++d) {
        tot *= static_cast<std::size_t>(hold.shape(d));
    }
    if (tot != expected_elems) {
        throw std::invalid_argument(
            std::string(name) + " element count mismatch (got " + std::to_string(tot) +
            ", expected " + std::to_string(expected_elems) + ")"
        );
    }
    return static_cast<const std::uint8_t*>(hold.data());
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_nd_or_empty(
    const hydra3::tpu_host::AlignedSlab<T>& slab,
    const std::size_t (&shape)[N]
) {
    if (slab.count == 0U || !slab.owner) {
        return copy_ptr_nd<T>(nullptr, 0U, shape);
    }
    return view_nd(slab, shape);
}

inline void parse_payoff4(const nb::object& obj, float out[4]) {
    if (obj.is_none()) {
        std::memcpy(out, kDefaultPayoffPl120, 4U * sizeof(float));
        return;
    }
    auto arr = nb::cast<nb::ndarray<const float, nb::shape<4>, nb::c_contig, nb::device::cpu>>(obj);
    std::memcpy(out, arr.data(), 4U * sizeof(float));
}

inline const float* parse_opt_f32_flat(
    const nb::object& obj,
    std::size_t expected_elems,
    const char* name,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) || dt.bits != 32U) {
        throw std::invalid_argument(std::string(name) + " must be contiguous float32");
    }
    std::size_t tot = 1U;
    for (std::size_t d = 0U; d < hold.ndim(); ++d) {
        tot *= static_cast<std::size_t>(hold.shape(d));
    }
    if (tot != expected_elems) {
        throw std::invalid_argument(
            std::string(name) + " element count mismatch (got " + std::to_string(tot) +
            ", expected " + std::to_string(expected_elems) + ")"
        );
    }
    return static_cast<const float*>(hold.data());
}

inline nb::dict grp_eval_to_dict(const GrpEvalResult& r) {
    nb::dict d;
    d["probs"] = copy_ptr_nd(&r.probs[0][0], 16U, {4U, 4U});
    d["util"] = copy_ptr_nd(r.util, 4U, {4U});
    d["ended"] = nb::bool_(r.ended);
    return d;
}

inline nb::dict sampled_worlds_to_dict(const SampledWorldsResult& r) {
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

inline nb::dict priv_and_dealin_to_dict(const WorldsPrivAndDealInResult& r) {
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

inline nb::dict repair_validate_batch_to_dict(const RepairValidateRiichiBatchResult& r) {
    const auto gu = static_cast<std::size_t>(r.G);
    const auto ku = static_cast<std::size_t>(r.K);
    nb::dict d;
    d["worlds_4x37"] = view_nd_or_empty(r.worlds_4x37, {gu, ku, 4U, 37U});
    d["world_valid"] = view_nd_or_empty(r.world_valid, {gu, ku});
    d["raw_riichi_invalid"] = nb::int_(r.raw_riichi_invalid);
    d["furiten_penalty"] = view_nd_or_empty(r.furiten_penalty, {gu, ku});
    return d;
}

inline nb::dict inject_worlds_batch_to_dict(const InjectWorldsBatchResult& r) {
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

inline nb::dict live_wall_le3_batch_to_dict(const LiveWallLe3BatchResult& r) {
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

inline nb::dict sampled_worlds_batch_to_dict(const SampleWorldsBatchResult& r) {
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

inline nb::dict extract_true_worlds_batch_to_dict(const ExtractTrueWorldsBatchResult& r) {
    const auto gu = static_cast<std::size_t>(r.G);
    nb::dict d;
    d["worlds_4x37"] = view_nd_or_empty(r.worlds_4x37, {gu, 1U, 4U, 37U});
    d["world_valid"] = view_nd_or_empty(r.world_valid, {gu, 1U});
    return d;
}

inline nb::dict true_ron_settlement_batch_to_dict(const TrueRonSettlementBatchResult& r) {
    const auto gu = static_cast<std::size_t>(r.G);
    nb::dict d;
    d["ron_tier_u8"] = view_nd_or_empty(r.ron_tier_u8, {gu, 3U, 34U});
    d["ron_pts_f32"] = view_nd_or_empty(r.ron_pts_f32, {gu, 3U, 34U});
    d["opp_is_dealer_u8"] = view_nd_or_empty(r.opp_is_dealer_u8, {gu, 3U});
    d["opp_is_riichi_u8"] = view_nd_or_empty(r.opp_is_riichi_u8, {gu, 3U});
    d["valid_u8"] = view_nd_or_empty(r.valid_u8, {gu});
    return d;
}

inline nb::dict safebayes_riichi_batch_to_dict(const SafeBayesRiichiBatchResult& r) {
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

inline nb::dict search_slot_views_to_dict(SearchSlotBank& bk) {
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

inline constexpr std::uint64_t kJointDfaMask34 = (1ULL << 34U) - 1ULL;
inline constexpr int kJointDfaFaces = hydra3::v8_joint_dfa::kTileFaces;
inline constexpr int kJointDfaOpps = hydra3::v8_joint_dfa::kOpponents;

template <typename T>
void delete_owned_array_capsule(void* p) noexcept {
    delete[] static_cast<T*>(p);
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> wrap_owned_nd(std::unique_ptr<T[]>& buf, const std::size_t (&shape)[N]) {
    T* raw = buf.release();
    nb::capsule owner(raw, &delete_owned_array_capsule<T>);
    return nb::ndarray<nb::numpy, T>(raw, N, shape, std::move(owner));
}

struct ThreadLocalJointDfaState {
    hydra3::v8_joint_dfa::JointDfaWorkspace ws{};
    hydra3::v8_joint_dfa::ScarcityPlan plan{};
};

inline ThreadLocalJointDfaState& get_tls_joint_dfa_state() {
    thread_local std::unique_ptr<ThreadLocalJointDfaState> state;
    if (!state) {
        state = std::make_unique<ThreadLocalJointDfaState>();
    }
    return *state;
}

class JointDfaWorkPoolCache {
public:
    static JointDfaWorkPoolCache& instance() {
        static JointDfaWorkPoolCache cache;
        return cache;
    }

    std::unique_ptr<hydra3::tpu_host::WorkPool> acquire(int n_threads) {
        std::lock_guard<std::mutex> lk(mu_);
        for (std::size_t i = 0U; i < idle_pools_.size(); ++i) {
            if (idle_pools_[i] && idle_pools_[i]->num_threads() == n_threads) {
                auto p = std::move(idle_pools_[i]);
                idle_pools_[i] = std::move(idle_pools_.back());
                idle_pools_.pop_back();
                return p;
            }
        }
        return std::make_unique<hydra3::tpu_host::WorkPool>(n_threads);
    }

    void release(std::unique_ptr<hydra3::tpu_host::WorkPool> pool) noexcept {
        if (!pool) {
            return;
        }
        std::unique_ptr<hydra3::tpu_host::WorkPool> doomed;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (shutdown_ || idle_pools_.size() >= 4U) {
                doomed = std::move(pool);
            } else {
                idle_pools_.push_back(std::move(pool));
            }
        }
    }

    void shutdown() noexcept {
        std::vector<std::unique_ptr<hydra3::tpu_host::WorkPool>> doomed;
        {
            std::lock_guard<std::mutex> lk(mu_);
            shutdown_ = true;
            doomed.swap(idle_pools_);
        }
    }

private:
    std::mutex mu_;
    std::vector<std::unique_ptr<hydra3::tpu_host::WorkPool>> idle_pools_;
    bool shutdown_ = false;
};

struct JointDfaPoolLease {
    std::unique_ptr<hydra3::tpu_host::WorkPool> pool;

    explicit JointDfaPoolLease(int n_threads)
        : pool(JointDfaWorkPoolCache::instance().acquire(n_threads)) {}

    ~JointDfaPoolLease() {
        JointDfaWorkPoolCache::instance().release(std::move(pool));
    }

    JointDfaPoolLease(const JointDfaPoolLease&) = delete;
    JointDfaPoolLease& operator=(const JointDfaPoolLease&) = delete;
};

void shutdown_joint_dfa_work_pools_atexit() {
    JointDfaWorkPoolCache::instance().shutdown();
}

inline int resolve_joint_num_threads(int requested, int work_items, const char* fn_name) {
    if (requested < 0) {
        throw std::invalid_argument(std::string(fn_name) + ": num_threads must be >= 0");
    }
    int n = requested;
    if (n == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        n = (hw > 0U) ? static_cast<int>(hw) : 1;
    }
    if (work_items <= 1) {
        return 1;
    }
    return std::min(n, work_items);
}

inline std::uint64_t derive_joint_root_seed(std::uint64_t base_seed, int root_g) noexcept {
    std::uint64_t s = base_seed ^
        (static_cast<std::uint64_t>(root_g) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    return hydra3::v8_dfa::detail::splitmix64_next(s);
}

inline std::uint64_t derive_joint_chain_seed(std::uint64_t root_seed, int chain_idx) noexcept {
    std::uint64_t s = root_seed ^
        (static_cast<std::uint64_t>(chain_idx) * 0x94D049BB133111EBULL + 0x2545F4914F6CDD1DULL);
    return hydra3::v8_dfa::detail::splitmix64_next(s);
}

inline int joint_seat_complexity_rank(const hydra3::v8_joint_dfa::SeatSpec& s) noexcept {
    if (!s.tenpai_required && !s.use_tenpai_mixture) {
        return 0;
    }
    const bool needs_marked = (s.genbutsu_mask != 0ULL) ||
        (s.rc_o == hydra3::v8_joint_dfa::kMaxConcealed && (!s.allow_chiitoi || !s.allow_kokushi));
    return needs_marked ? 2 : 1;
}

inline std::array<std::uint8_t, kJointDfaOpps> choose_scarcity_seat_order(
    const hydra3::v8_joint_dfa::JointTableSpec& spec
) noexcept {
    std::array<std::uint8_t, kJointDfaOpps> ord = {0U, 1U, 2U};
    for (int i = 0; i < kJointDfaOpps; ++i) {
        for (int j = i + 1; j < kJointDfaOpps; ++j) {
            const auto ui = static_cast<std::size_t>(ord[static_cast<std::size_t>(i)]);
            const auto uj = static_cast<std::size_t>(ord[static_cast<std::size_t>(j)]);
            const int ri = joint_seat_complexity_rank(spec.seats[ui]);
            const int rj = joint_seat_complexity_rank(spec.seats[uj]);
            const bool swap_ij = (rj > ri) ||
                (rj == ri && spec.seats[uj].rc_o > spec.seats[ui].rc_o) ||
                (rj == ri && spec.seats[uj].rc_o == spec.seats[ui].rc_o && uj < ui);
            if (swap_ij) {
                const std::uint8_t tmp = ord[static_cast<std::size_t>(i)];
                ord[static_cast<std::size_t>(i)] = ord[static_cast<std::size_t>(j)];
                ord[static_cast<std::size_t>(j)] = tmp;
            }
        }
    }
    return ord;
}

enum class ScarcitySampleMode {
    kImh,
    kRej,
    kImhGibbs,
    kSeq,
};

inline ScarcitySampleMode parse_scarcity_mode(const std::string& mode) {
    if (mode == "scarcity_imh") {
        return ScarcitySampleMode::kImh;
    }
    if (mode == "scarcity_rej") {
        return ScarcitySampleMode::kRej;
    }
    if (mode == "scarcity_imh_gibbs") {
        return ScarcitySampleMode::kImhGibbs;
    }
    if (mode == "scarcity_seq") {
        return ScarcitySampleMode::kSeq;
    }
    throw std::invalid_argument(
        "scarcity_sample_3seat_batch: unsupported mode '" + mode +
        "' (expected one of: scarcity_imh, scarcity_rej, scarcity_imh_gibbs, scarcity_seq)"
    );
}

inline void warm_scarcity_dfa_globals(
    int g_count,
    const std::int32_t* rc_o_ptr,
    const std::uint8_t* tenpai_ptr,
    const std::uint64_t* genbutsu_ptr,
    bool allow_chiitoi,
    bool allow_kokushi,
    bool need_half_suit
) {
    bool need_base = false;
    bool need_marked = false;
    for (int g = 0; g < g_count; ++g) {
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const std::size_t gs =
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kJointDfaOpps) +
                static_cast<std::size_t>(s);
            if (tenpai_ptr[gs] == 0U) {
                continue;
            }
            const std::uint64_t gm =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gs] & kJointDfaMask34) : 0ULL;
            const bool marked = (gm != 0ULL) ||
                (rc_o_ptr[gs] == hydra3::v8_joint_dfa::kMaxConcealed &&
                 (!allow_chiitoi || !allow_kokushi));
            if (marked) {
                need_marked = true;
            } else {
                need_base = true;
            }
        }
    }
    if (need_base || need_half_suit) {
        (void)hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
    }
    if (need_marked) {
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
    }
    if (need_half_suit) {
        (void)hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness::global();
    }
}

inline void warm_pl_dfa_globals(
    int g_count,
    const std::uint8_t* tenpai_ptr,
    const std::uint64_t* genbutsu_ptr,
    bool allow_chiitoi,
    bool allow_kokushi
) {
    bool need_base = false;
    bool need_marked = false;
    for (int g = 0; g < g_count; ++g) {
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const std::size_t gs =
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kJointDfaOpps) +
                static_cast<std::size_t>(s);
            if (tenpai_ptr[gs] == 0U) {
                continue;
            }
            const std::uint64_t gm =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gs] & kJointDfaMask34) : 0ULL;
            if (gm != 0ULL || !allow_chiitoi || !allow_kokushi) {
                need_marked = true;
            } else {
                need_base = true;
            }
        }
    }
    if (need_base) {
        (void)hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
    }
    if (need_marked) {
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
    }
}

struct ScarcityBatchWorker {
    const std::uint8_t* supply_ptr = nullptr;
    const std::int32_t* rc_o_ptr = nullptr;
    const double* theta_ptr = nullptr;
    const std::uint8_t* tenpai_ptr = nullptr;
    const std::uint64_t* genbutsu_ptr = nullptr;
    std::uint8_t* out_hands = nullptr;
    std::uint8_t* out_wall = nullptr;
    double* out_log_weight = nullptr;
    std::uint8_t* out_valid = nullptr;
    double* out_accept_rate = nullptr;
    int n_worlds = 0;
    std::uint64_t seed = 0ULL;
    ScarcitySampleMode mode = ScarcitySampleMode::kImh;
    int burn_in = 8;
    int n_chains = 16;
    double delta = 0.05;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;

    void write_world(
        int g,
        int k,
        const hydra3::v8_joint_dfa::JointWorldSample& sample,
        double log_w
    ) const noexcept {
        const std::size_t gk = static_cast<std::size_t>(g) * static_cast<std::size_t>(n_worlds) +
            static_cast<std::size_t>(k);
        std::uint8_t* h_dst =
            out_hands + gk * static_cast<std::size_t>(kJointDfaOpps * kJointDfaFaces);
        for (int s = 0; s < kJointDfaOpps; ++s) {
            std::memcpy(
                h_dst + static_cast<std::size_t>(s * kJointDfaFaces),
                sample.hands[static_cast<std::size_t>(s)].data(),
                static_cast<std::size_t>(kJointDfaFaces)
            );
        }
        std::memcpy(
            out_wall + gk * static_cast<std::size_t>(kJointDfaFaces),
            sample.wall.data(),
            static_cast<std::size_t>(kJointDfaFaces)
        );
        out_log_weight[gk] = log_w;
        out_valid[gk] = 1U;
    }

    void run_root(int g, ThreadLocalJointDfaState& tls) const {
        using hydra3::v8_joint_dfa::JointTableSpec;
        using hydra3::v8_joint_dfa::JointWorldSample;
        using hydra3::v8_joint_dfa::RejectionSampleResult;
        const std::size_t gu = static_cast<std::size_t>(g);
        const std::size_t ku = static_cast<std::size_t>(n_worlds);
        const std::size_t gk0 = gu * ku;

        if (mode == ScarcitySampleMode::kSeq) {
            for (int k = 0; k < n_worlds; ++k) {
                out_log_weight[gk0 + static_cast<std::size_t>(k)] =
                    -std::numeric_limits<double>::infinity();
            }
        }

        JointTableSpec spec{};
        std::memcpy(
            spec.supply.data(),
            supply_ptr + gu * static_cast<std::size_t>(kJointDfaFaces),
            static_cast<std::size_t>(kJointDfaFaces)
        );
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const std::size_t gs = gu * static_cast<std::size_t>(kJointDfaOpps) + su;
            spec.seats[su].rc_o = rc_o_ptr[gs];
            std::memcpy(
                spec.seats[su].theta.data(),
                theta_ptr + gs * static_cast<std::size_t>(kJointDfaFaces),
                static_cast<std::size_t>(kJointDfaFaces) * sizeof(double)
            );
            spec.seats[su].tenpai_required = (tenpai_ptr[gs] != 0U);
            spec.seats[su].allow_chiitoi = allow_chiitoi;
            spec.seats[su].allow_kokushi = allow_kokushi;
            spec.seats[su].genbutsu_mask =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gs] & kJointDfaMask34) : 0ULL;
        }

        const std::array<std::uint8_t, kJointDfaOpps> order = choose_scarcity_seat_order(spec);
        const bool need_env = (mode == ScarcitySampleMode::kRej);
        if (!hydra3::v8_joint_dfa::prepare_scarcity_plan(
                spec,
                tls.ws,
                tls.plan,
                order,
                delta,
                need_env
            )) {
            out_accept_rate[gu] = 0.0;
            return;
        }

        const std::uint64_t root_seed = derive_joint_root_seed(seed, g);

        if (mode == ScarcitySampleMode::kSeq) {
            std::uint64_t rng = root_seed;
            int n_ok = 0;
            for (int k = 0; k < n_worlds; ++k) {
                JointWorldSample sample{};
                if (hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(
                        spec,
                        tls.plan,
                        tls.ws,
                        rng,
                        sample
                    ) &&
                    sample.valid) {
                    write_world(g, k, sample, sample.log_weight);
                    ++n_ok;
                }
            }
            out_accept_rate[gu] = static_cast<double>(n_ok) / static_cast<double>(n_worlds);
            return;
        }

        if (mode == ScarcitySampleMode::kRej) {
            std::uint64_t rng = root_seed;
            std::uint64_t tot_att = 0ULL;
            int n_acc = 0;
            constexpr std::uint64_t kMaxRejAttempts = 100000ULL;
            for (int k = 0; k < n_worlds; ++k) {
                RejectionSampleResult rr{};
                const bool ok = hydra3::v8_joint_dfa::sample_3seat_scarcity_exact_rejection(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    rr,
                    kMaxRejAttempts
                );
                tot_att += rr.attempts;
                if (ok && rr.accepted && rr.sample.valid) {
                    write_world(g, k, rr.sample, 0.0);
                    ++n_acc;
                } else if (rr.attempts > 0ULL && rr.dead_ends == rr.attempts) {
                    break;
                }
            }
            out_accept_rate[gu] = (tot_att > 0ULL)
                ? (static_cast<double>(n_acc) / static_cast<double>(tot_att))
                : 0.0;
            return;
        }

        const bool with_gibbs = (mode == ScarcitySampleMode::kImhGibbs);
        const int eff_chains = std::min(n_chains, n_worlds);
        const int base_per_chain = n_worlds / eff_chains;
        const int extra = n_worlds % eff_chains;
        constexpr int kMaxInitAttempts = 256;

        std::uint64_t mh_steps = 0ULL;
        std::uint64_t mh_accepted = 0ULL;
        int slot_base = 0;
        for (int c = 0; c < eff_chains; ++c) {
            const int count_c = base_per_chain + ((c < extra) ? 1 : 0);
            std::uint64_t rng = derive_joint_chain_seed(root_seed, c);

            JointWorldSample cur{};
            for (int att = 0; att < kMaxInitAttempts && !cur.valid; ++att) {
                hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    cur
                );
            }
            if (!cur.valid) {
                slot_base += count_c;
                continue;
            }

            for (int b = 0; b < burn_in; ++b) {
                hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    cur
                );
                if (with_gibbs) {
                    hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                        spec,
                        b % kJointDfaOpps,
                        tls.ws,
                        rng,
                        cur,
                        nullptr
                    );
                }
            }

            for (int j = 0; j < count_c; ++j) {
                const bool acc = hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    cur
                );
                ++mh_steps;
                if (acc) {
                    ++mh_accepted;
                }
                if (with_gibbs) {
                    hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                        spec,
                        (burn_in + j) % kJointDfaOpps,
                        tls.ws,
                        rng,
                        cur,
                        nullptr
                    );
                }
                write_world(g, slot_base + j, cur, 0.0);
            }
            slot_base += count_c;
        }
        out_accept_rate[gu] = (mh_steps > 0ULL)
            ? (static_cast<double>(mh_accepted) / static_cast<double>(mh_steps))
            : 0.0;
    }

    void operator()(int lo, int hi) const {
        ThreadLocalJointDfaState& tls = get_tls_joint_dfa_state();
        for (int g = lo; g < hi; ++g) {
            run_root(g, tls);
        }
    }
};

struct PseudolikelihoodBatchWorker {
    const std::uint8_t* hands_ptr = nullptr;
    const std::uint8_t* wall_ptr = nullptr;
    const double* theta_ptr = nullptr;
    const std::uint8_t* tenpai_ptr = nullptr;
    const std::uint64_t* genbutsu_ptr = nullptr;
    double* out_nll_pl = nullptr;
    double* out_seat_nll = nullptr;
    double* out_grad_theta = nullptr;
    std::uint8_t* out_valid = nullptr;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;

    void run_table(int g, hydra3::v8_joint_dfa::JointDfaWorkspace& ws) const {
        using hydra3::v8_joint_dfa::JointTableSpec;
        using hydra3::v8_joint_dfa::PseudolikelihoodResult;
        const std::size_t gu = static_cast<std::size_t>(g);
        const double kInf = std::numeric_limits<double>::infinity();

        out_nll_pl[gu] = kInf;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const std::size_t idx =
                gu * static_cast<std::size_t>(kJointDfaOpps) + static_cast<std::size_t>(s);
            out_seat_nll[idx] = kInf;
        }
        out_valid[gu] = 0U;

        std::array<std::array<std::uint8_t, kJointDfaFaces>, kJointDfaOpps> hands{};
        JointTableSpec spec{};

        const std::uint8_t* h_base =
            hands_ptr + gu * static_cast<std::size_t>(kJointDfaOpps * kJointDfaFaces);
        const std::uint8_t* w_base = wall_ptr + gu * static_cast<std::size_t>(kJointDfaFaces);

        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const std::size_t gs = gu * static_cast<std::size_t>(kJointDfaOpps) + su;
            int rc_sum = 0;
            for (int f = 0; f < kJointDfaFaces; ++f) {
                const auto fu = static_cast<std::size_t>(f);
                const std::uint8_t c = h_base[static_cast<std::size_t>(s * kJointDfaFaces + f)];
                if (c > 4U) {
                    return;
                }
                hands[su][fu] = c;
                rc_sum += static_cast<int>(c);
            }
            spec.seats[su].rc_o = rc_sum;
            std::memcpy(
                spec.seats[su].theta.data(),
                theta_ptr + gs * static_cast<std::size_t>(kJointDfaFaces),
                static_cast<std::size_t>(kJointDfaFaces) * sizeof(double)
            );
            spec.seats[su].tenpai_required = (tenpai_ptr[gs] != 0U);
            spec.seats[su].allow_chiitoi = allow_chiitoi;
            spec.seats[su].allow_kokushi = allow_kokushi;
            spec.seats[su].genbutsu_mask =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gs] & kJointDfaMask34) : 0ULL;
        }

        for (int f = 0; f < kJointDfaFaces; ++f) {
            const auto fu = static_cast<std::size_t>(f);
            const int tot = static_cast<int>(hands[0][fu]) + static_cast<int>(hands[1][fu]) +
                static_cast<int>(hands[2][fu]) + static_cast<int>(w_base[f]);
            if (tot > 4) {
                return;
            }
            spec.supply[fu] = static_cast<std::uint8_t>(tot);
        }

        PseudolikelihoodResult pl{};
        if (!hydra3::v8_joint_dfa::eval_3seat_pseudolikelihood_grad(spec, hands, ws, pl) ||
            !pl.valid) {
            return;
        }

        out_nll_pl[gu] = pl.nll_pl;
        double* grad_base =
            out_grad_theta + gu * static_cast<std::size_t>(kJointDfaOpps * kJointDfaFaces);
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            out_seat_nll[gu * static_cast<std::size_t>(kJointDfaOpps) + su] = pl.seat_nll[su];
            std::memcpy(
                grad_base + static_cast<std::size_t>(s * kJointDfaFaces),
                pl.grad_theta[su].data(),
                static_cast<std::size_t>(kJointDfaFaces) * sizeof(double)
            );
        }
        out_valid[gu] = 1U;
    }

    void operator()(int lo, int hi) const {
        ThreadLocalJointDfaState& tls = get_tls_joint_dfa_state();
        for (int g = lo; g < hi; ++g) {
            run_table(g, tls.ws);
        }
    }
};

nb::dict scarcity_sample_3seat_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> supply_u8,
    nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> rc_o_i32,
    nb::ndarray<const double, nb::shape<-1, 3, 34>, nb::c_contig, nb::device::cpu> theta_f64,
    nb::ndarray<const std::uint8_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> tenpai_req_u8,
    const nb::object& genbutsu_u64,
    int n_worlds,
    std::uint64_t seed,
    const std::string& mode,
    int burn_in,
    int n_chains,
    int num_threads,
    double delta,
    bool allow_chiitoi,
    bool allow_kokushi
) {
    const int G = static_cast<int>(supply_u8.shape(0));
    if (static_cast<int>(rc_o_i32.shape(0)) != G) {
        throw std::invalid_argument(
            "scarcity_sample_3seat_batch: rc_o_i32 first dimension must equal G"
        );
    }
    if (static_cast<int>(theta_f64.shape(0)) != G) {
        throw std::invalid_argument(
            "scarcity_sample_3seat_batch: theta_f64 first dimension must equal G"
        );
    }
    if (static_cast<int>(tenpai_req_u8.shape(0)) != G) {
        throw std::invalid_argument(
            "scarcity_sample_3seat_batch: tenpai_req_u8 first dimension must equal G"
        );
    }

    nb::ndarray<const std::uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> gb_arr;
    const std::uint64_t* gb_ptr = nullptr;
    if (!genbutsu_u64.is_none()) {
        gb_arr = nb::cast<
            nb::ndarray<const std::uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>>(
            genbutsu_u64
        );
        if (static_cast<int>(gb_arr.shape(0)) != G) {
            throw std::invalid_argument(
                "scarcity_sample_3seat_batch: genbutsu_u64 first dimension must equal G"
            );
        }
        gb_ptr = gb_arr.data();
    }

    if (n_worlds < 0) {
        throw std::invalid_argument("scarcity_sample_3seat_batch: n_worlds must be >= 0");
    }
    if (burn_in < 0) {
        throw std::invalid_argument("scarcity_sample_3seat_batch: burn_in must be >= 0");
    }
    if (n_chains <= 0) {
        throw std::invalid_argument("scarcity_sample_3seat_batch: n_chains must be > 0");
    }
    if (!std::isfinite(delta) || delta <= 0.0 || delta > 1.0) {
        throw std::invalid_argument("scarcity_sample_3seat_batch: delta must be in (0, 1]");
    }

    const ScarcitySampleMode sample_mode = parse_scarcity_mode(mode);
    const int eff_threads =
        resolve_joint_num_threads(num_threads, G, "scarcity_sample_3seat_batch");

    const auto gu = static_cast<std::size_t>(G);
    const auto ku = static_cast<std::size_t>(n_worlds);
    const std::size_t gk = gu * ku;

    auto hands_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk * 3U * 34U));
    auto wall_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk * 34U));
    auto log_w_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gk));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto acc_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));

    ScarcityBatchWorker worker{};
    worker.supply_ptr = supply_u8.data();
    worker.rc_o_ptr = rc_o_i32.data();
    worker.theta_ptr = theta_f64.data();
    worker.tenpai_ptr = tenpai_req_u8.data();
    worker.genbutsu_ptr = gb_ptr;
    worker.out_hands = hands_buf.get();
    worker.out_wall = wall_buf.get();
    worker.out_log_weight = log_w_buf.get();
    worker.out_valid = valid_buf.get();
    worker.out_accept_rate = acc_buf.get();
    worker.n_worlds = n_worlds;
    worker.seed = seed;
    worker.mode = sample_mode;
    worker.burn_in = burn_in;
    worker.n_chains = n_chains;
    worker.delta = delta;
    worker.allow_chiitoi = allow_chiitoi;
    worker.allow_kokushi = allow_kokushi;

    double elapsed_ms = 0.0;
    if (G > 0 && n_worlds > 0) {
        nb::gil_scoped_release release;
        warm_scarcity_dfa_globals(
            G,
            worker.rc_o_ptr,
            worker.tenpai_ptr,
            worker.genbutsu_ptr,
            allow_chiitoi,
            allow_kokushi,
            sample_mode == ScarcitySampleMode::kImhGibbs
        );
        if (eff_threads <= 1) {
            const auto t0 = std::chrono::steady_clock::now();
            worker(0, G);
            const auto t1 = std::chrono::steady_clock::now();
            elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        } else {
            JointDfaPoolLease lease(eff_threads);
            const auto t0 = std::chrono::steady_clock::now();
            lease.pool->parallel_for_dynamic(G, 1, worker);
            const auto t1 = std::chrono::steady_clock::now();
            elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
    }

    nb::dict out;
    out["hands_u8"] = wrap_owned_nd(hands_buf, {gu, ku, 3U, 34U});
    out["wall_u8"] = wrap_owned_nd(wall_buf, {gu, ku, 34U});
    out["log_weight_f64"] = wrap_owned_nd(log_w_buf, {gu, ku});
    out["valid_u8"] = wrap_owned_nd(valid_buf, {gu, ku});
    out["accept_rate_f64"] = wrap_owned_nd(acc_buf, {gu});
    out["elapsed_ms"] = nb::float_(elapsed_ms);
    return out;
}

nb::dict eval_3seat_pseudolikelihood_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, 3, 34>, nb::c_contig, nb::device::cpu> hands_u8,
    nb::ndarray<const std::uint8_t, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> wall_u8,
    nb::ndarray<const double, nb::shape<-1, 3, 34>, nb::c_contig, nb::device::cpu> theta_f64,
    nb::ndarray<const std::uint8_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> tenpai_req_u8,
    const nb::object& genbutsu_u64,
    int num_threads,
    bool allow_chiitoi,
    bool allow_kokushi
) {
    const int G = static_cast<int>(hands_u8.shape(0));
    if (static_cast<int>(wall_u8.shape(0)) != G) {
        throw std::invalid_argument(
            "eval_3seat_pseudolikelihood_batch: wall_u8 first dimension must equal G"
        );
    }
    if (static_cast<int>(theta_f64.shape(0)) != G) {
        throw std::invalid_argument(
            "eval_3seat_pseudolikelihood_batch: theta_f64 first dimension must equal G"
        );
    }
    if (static_cast<int>(tenpai_req_u8.shape(0)) != G) {
        throw std::invalid_argument(
            "eval_3seat_pseudolikelihood_batch: tenpai_req_u8 first dimension must equal G"
        );
    }

    nb::ndarray<const std::uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> gb_arr;
    const std::uint64_t* gb_ptr = nullptr;
    if (!genbutsu_u64.is_none()) {
        gb_arr = nb::cast<
            nb::ndarray<const std::uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>>(
            genbutsu_u64
        );
        if (static_cast<int>(gb_arr.shape(0)) != G) {
            throw std::invalid_argument(
                "eval_3seat_pseudolikelihood_batch: genbutsu_u64 first dimension must equal G"
            );
        }
        gb_ptr = gb_arr.data();
    }

    const int eff_threads =
        resolve_joint_num_threads(num_threads, G, "eval_3seat_pseudolikelihood_batch");

    const auto gu = static_cast<std::size_t>(G);
    auto nll_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto seat_nll_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * 3U));
    auto grad_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * 3U * 34U));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));

    PseudolikelihoodBatchWorker worker{};
    worker.hands_ptr = hands_u8.data();
    worker.wall_ptr = wall_u8.data();
    worker.theta_ptr = theta_f64.data();
    worker.tenpai_ptr = tenpai_req_u8.data();
    worker.genbutsu_ptr = gb_ptr;
    worker.out_nll_pl = nll_buf.get();
    worker.out_seat_nll = seat_nll_buf.get();
    worker.out_grad_theta = grad_buf.get();
    worker.out_valid = valid_buf.get();
    worker.allow_chiitoi = allow_chiitoi;
    worker.allow_kokushi = allow_kokushi;

    if (G > 0) {
        nb::gil_scoped_release release;
        warm_pl_dfa_globals(
            G,
            worker.tenpai_ptr,
            worker.genbutsu_ptr,
            allow_chiitoi,
            allow_kokushi
        );
        if (eff_threads <= 1) {
            worker(0, G);
        } else {
            JointDfaPoolLease lease(eff_threads);
            const int chunk = std::max(1, std::min(16, G / (eff_threads * 4)));
            lease.pool->parallel_for_dynamic(G, chunk, worker);
        }
    }

    nb::dict out;
    out["nll_pl_f64"] = wrap_owned_nd(nll_buf, {gu});
    out["seat_nll_f64"] = wrap_owned_nd(seat_nll_buf, {gu, 3U});
    out["grad_theta_f64"] = wrap_owned_nd(grad_buf, {gu, 3U, 34U});
    out["valid_u8"] = wrap_owned_nd(valid_buf, {gu});
    return out;
}

nb::ndarray<nb::numpy, std::uint8_t> fast_exact_non_furiten_tenpai_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> hands_u8,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> rc_o_i32,
    const nb::object& genbutsu_u64,
    bool allow_chiitoi,
    bool allow_kokushi
) {
    const int N = static_cast<int>(hands_u8.shape(0));
    if (static_cast<int>(rc_o_i32.shape(0)) != N) {
        throw std::invalid_argument(
            "fast_exact_non_furiten_tenpai_batch: rc_o_i32 length must equal N"
        );
    }

    nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> gb_arr;
    const std::uint64_t* gb_ptr = nullptr;
    if (!genbutsu_u64.is_none()) {
        gb_arr = nb::cast<
            nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
            genbutsu_u64
        );
        if (static_cast<int>(gb_arr.shape(0)) != N) {
            throw std::invalid_argument(
                "fast_exact_non_furiten_tenpai_batch: genbutsu_u64 length must equal N"
            );
        }
        gb_ptr = gb_arr.data();
    }

    const auto nu = static_cast<std::size_t>(N);
    auto accept_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, nu));

    const std::uint8_t* h_ptr = hands_u8.data();
    const std::int32_t* r_ptr = rc_o_i32.data();
    std::uint8_t* a_ptr = accept_buf.get();

    if (N > 0) {
        nb::gil_scoped_release release;
        const auto& witness = hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness::global();
        for (int i = 0; i < N; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const std::uint64_t gm = (gb_ptr != nullptr) ? (gb_ptr[iu] & kJointDfaMask34) : 0ULL;
            const bool ok = witness.accepts(
                h_ptr + iu * static_cast<std::size_t>(kJointDfaFaces),
                r_ptr[iu],
                gm,
                allow_chiitoi,
                allow_kokushi
            );
            a_ptr[iu] = ok ? 1U : 0U;
        }
    }

    return wrap_owned_nd(accept_buf, {nu});
}

inline void parse_opt_f64_34(
    const nb::object& obj,
    const char* name,
    std::array<double, kJointDfaFaces>& out
) {
    out.fill(0.0);
    if (obj.is_none()) {
        return;
    }
    auto arr = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    std::size_t tot = 1U;
    for (std::size_t d = 0U; d < arr.ndim(); ++d) {
        tot *= static_cast<std::size_t>(arr.shape(d));
    }
    if (tot != static_cast<std::size_t>(kJointDfaFaces)) {
        throw std::invalid_argument(
            std::string(name) + " must have 34 elements (got " + std::to_string(tot) + ")"
        );
    }
    const auto dt = arr.dtype();
    if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) && dt.bits == 64U) {
        const auto* p = static_cast<const double*>(arr.data());
        for (int f = 0; f < kJointDfaFaces; ++f) {
            if (!std::isfinite(p[f])) {
                throw std::invalid_argument(std::string(name) + " contains non-finite value");
            }
            out[static_cast<std::size_t>(f)] = p[f];
        }
        return;
    }
    if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) && dt.bits == 32U) {
        const auto* p = static_cast<const float*>(arr.data());
        for (int f = 0; f < kJointDfaFaces; ++f) {
            if (!std::isfinite(p[f])) {
                throw std::invalid_argument(std::string(name) + " contains non-finite value");
            }
            out[static_cast<std::size_t>(f)] = static_cast<double>(p[f]);
        }
        return;
    }
    throw std::invalid_argument(
        std::string(name) + " must be contiguous float64[34] or float32[34]"
    );
}

inline std::uint64_t derive_joint_mode_seed(
    std::uint64_t base_seed,
    int root_g,
    int mode_idx
) noexcept {
    std::uint64_t s = derive_joint_root_seed(base_seed, root_g) ^
        (static_cast<std::uint64_t>(mode_idx) * 0xD6E8FEB86659FD93ULL + 0xA0761D6478BD642FULL);
    return hydra3::v8_dfa::detail::splitmix64_next(s);
}

inline std::uint64_t derive_joint_lift_seed(std::uint64_t mode_seed, int local_k) noexcept {
    std::uint64_t s = mode_seed ^
        (static_cast<std::uint64_t>(local_k) * 0xE7037ED1A0B428DBULL + 0x517CC1B727220A95ULL);
    return hydra3::v8_dfa::detail::splitmix64_next(s);
}

inline void allocate_mode_counts(
    const double (&p_ten)[kJointDfaOpps],
    int riichi_mask,
    int K,
    int (&k_mode)[8]
) noexcept {
    double pm[8] = {};
    double pm_sum = 0.0;
    for (int m = 0; m < 8; ++m) {
        double w = 1.0;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            w *= (((m >> s) & 1) != 0) ? p_ten[s] : (1.0 - p_ten[s]);
        }
        pm[m] = w;
        pm_sum += w;
    }
    if (pm_sum > 0.0) {
        for (int m = 0; m < 8; ++m) {
            pm[m] /= pm_sum;
        }
    } else {
        pm[riichi_mask & 7] = 1.0;
    }

    double rem[8] = {};
    int assigned = 0;
    for (int m = 0; m < 8; ++m) {
        const double exact = pm[m] * static_cast<double>(K);
        const int fl = std::min(static_cast<int>(std::floor(exact)), K - assigned);
        k_mode[m] = fl;
        rem[m] = exact - static_cast<double>(fl);
        assigned += fl;
    }
    const int left = K - assigned;
    if (left <= 0) {
        return;
    }
    std::array<int, 8> order = {0, 1, 2, 3, 4, 5, 6, 7};
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const bool pos_a = (pm[a] > 0.0);
        const bool pos_b = (pm[b] > 0.0);
        if (pos_a != pos_b) {
            return pos_a;
        }
        if (rem[a] != rem[b]) {
            return rem[a] > rem[b];
        }
        if (pm[a] != pm[b]) {
            return pm[a] > pm[b];
        }
        return a < b;
    });
    for (int i = 0; i < left; ++i) {
        ++k_mode[order[static_cast<std::size_t>(i % 8)]];
    }
}

struct ParsedWTrueU8 {
    bool present = false;
    const std::uint8_t* ptr = nullptr;
    std::size_t zones = 0U;
    std::size_t width = 0U;
    std::size_t stride = 0U;
};

inline ParsedWTrueU8 parse_opt_w_true_u8(
    const nb::object& obj,
    int G,
    const char* fn_name,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    ParsedWTrueU8 res{};
    if (obj.is_none()) {
        return res;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            std::string(fn_name) + ": w_true_u8 must be a contiguous uint8 array"
        );
    }
    std::size_t zones = 0U;
    std::size_t width = 0U;
    if (hold.ndim() == 3U) {
        if (static_cast<int>(hold.shape(0)) != G) {
            throw std::invalid_argument(std::string(fn_name) + ": w_true_u8 shape(0) must equal G");
        }
        zones = static_cast<std::size_t>(hold.shape(1));
        width = static_cast<std::size_t>(hold.shape(2));
    } else if (hold.ndim() == 4U) {
        if (static_cast<int>(hold.shape(0)) != G || hold.shape(1) != 1U) {
            throw std::invalid_argument(
                std::string(fn_name) + ": 4D w_true_u8 must have shape (G, 1, 3|4, 34|37)"
            );
        }
        zones = static_cast<std::size_t>(hold.shape(2));
        width = static_cast<std::size_t>(hold.shape(3));
    } else {
        throw std::invalid_argument(
            std::string(fn_name) +
            ": w_true_u8 must have shape (G, 4, 37), (G, 3, 37), (G, 4, 34), or (G, 1, 4, 37)"
        );
    }
    if ((zones != 3U && zones != 4U) || (width != 34U && width != 37U)) {
        throw std::invalid_argument(
            std::string(fn_name) + ": w_true_u8 trailing dimensions must be (3|4, 34|37)"
        );
    }
    res.present = true;
    res.ptr = static_cast<const std::uint8_t*>(hold.data());
    res.zones = zones;
    res.width = width;
    res.stride = zones * width;
    return res;
}

inline bool extract_w_true_34_and_red(
    const std::uint8_t* w_g,
    std::size_t width,
    const int (&unseen_37)[37],
    std::array<std::array<std::uint8_t, kJointDfaFaces>, kJointDfaOpps>& out_h34,
    std::uint8_t (*out_red3)[3]
) noexcept {
    if (w_g == nullptr || (width != 34U && width != 37U)) {
        return false;
    }
    for (int s = 0; s < kJointDfaOpps; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const std::uint8_t* row = w_g + su * width;
        for (int f = 0; f < kJointDfaFaces; ++f) {
            if (row[f] > 4U) {
                return false;
            }
            out_h34[su][static_cast<std::size_t>(f)] = row[f];
        }
        if (out_red3 != nullptr) {
            out_red3[s][0] = 0U;
            out_red3[s][1] = 0U;
            out_red3[s][2] = 0U;
        }
    }
    if (width == 37U) {
        static constexpr int kRed5Faces[3] = {4, 13, 22};
        for (int m = 0; m < 3; ++m) {
            const int f = kRed5Faces[m];
            int sum_plain = 0;
            int sum_red = 0;
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                const std::uint8_t plain_c = out_h34[su][static_cast<std::size_t>(f)];
                const std::uint8_t rc = w_g[su * width + static_cast<std::size_t>(34 + m)];
                const int tot_f = static_cast<int>(plain_c) + static_cast<int>(rc);
                if (tot_f > 4) {
                    return false;
                }
                out_h34[su][static_cast<std::size_t>(f)] = static_cast<std::uint8_t>(tot_f);
                sum_plain += static_cast<int>(plain_c);
                sum_red += static_cast<int>(rc);
                if (out_red3 != nullptr) {
                    out_red3[s][m] = rc;
                }
            }
            if (sum_plain > unseen_37[f] || sum_red > unseen_37[34 + m]) {
                return false;
            }
        }
    }
    return true;
}

enum class JointDfaBatchMode : std::uint8_t {
    kImh,
    kSeq,
    kBesagCliffordImh,
};

struct JointDfaWorldsBatchWorker {
    const mahcu::State* roots = nullptr;
    const mahcu::RuleConfig* rules = nullptr;
    const float* b1_ptr = nullptr;
    const float* b2_ptr = nullptr;
    const std::uint8_t* gb_ptr = nullptr;
    const std::uint8_t* w_true_ptr = nullptr;
    std::size_t w_true_width = 0U;
    std::size_t w_true_stride = 0U;
    std::uint8_t* out_worlds = nullptr;
    std::uint8_t* out_valid = nullptr;
    double* out_log_weight = nullptr;
    double* out_accept_rate = nullptr;
    double* out_w_true_log_w_base = nullptr;
    std::uint8_t* out_w_true_valid = nullptr;
    std::atomic<std::int64_t>* fallback_total = nullptr;
    std::atomic<std::int64_t>* active_modes_total = nullptr;
    std::atomic<std::int64_t>* raw_riichi_invalid_total = nullptr;
    int K = 0;
    std::uint64_t seed = 0ULL;
    float b2_logit_bias = 0.0F;
    bool b2_is_nwm = false;
    double alpha_bag = 0.9785;
    double alpha_tenpai = 0.4271;
    std::array<double, kJointDfaFaces> beta_bag{};
    std::array<double, kJointDfaFaces> beta_tenpai{};
    JointDfaBatchMode batch_mode = JointDfaBatchMode::kImh;
    int burn_in = 8;
    int n_chains = 16;
    double delta = 0.25;
    bool non_riichi_genbutsu = true;

    void set_seat_theta(
        hydra3::v8_joint_dfa::SeatSpec& seat,
        const double (&base_theta_s)[kJointDfaFaces]
    ) const noexcept {
        const double alpha = seat.tenpai_required ? alpha_tenpai : alpha_bag;
        const auto& beta = seat.tenpai_required ? beta_tenpai : beta_bag;
        for (int f = 0; f < kJointDfaFaces; ++f) {
            const auto fu = static_cast<std::size_t>(f);
            seat.theta[fu] = alpha * base_theta_s[f] + beta[fu];
        }
    }

    hydra3::v8_joint_dfa::JointTableSpec build_unified_a2_spec(
        const std::array<std::uint8_t, kJointDfaFaces>& supply34,
        const int (&rc_o)[kJointDfaOpps],
        const bool (&is_rii)[kJointDfaOpps],
        const double (&p_ten)[kJointDfaOpps],
        const double (&base_theta)[kJointDfaOpps][kJointDfaFaces],
        const hydra3::tpu_host::belief_detail::BeliefGameMeta& meta,
        ThreadLocalJointDfaState& tls,
        std::int64_t& loc_fallback
    ) const {
        hydra3::v8_joint_dfa::JointTableSpec spec{};
        spec.supply = supply34;

        std::array<double, kJointDfaFaces> theta_bag[kJointDfaOpps]{};
        std::array<double, kJointDfaFaces> theta_ten[kJointDfaOpps]{};
        for (int s = 0; s < kJointDfaOpps; ++s) {
            for (int f = 0; f < kJointDfaFaces; ++f) {
                const auto fu = static_cast<std::size_t>(f);
                theta_bag[s][fu] = alpha_bag * base_theta[s][f] + beta_bag[fu];
                theta_ten[s][fu] = alpha_tenpai * base_theta[s][f] + beta_tenpai[fu];
            }
        }

        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            auto& seat = spec.seats[su];
            seat.rc_o = rc_o[s];
            seat.allow_chiitoi = (rc_o[s] == hydra3::v8_joint_dfa::kMaxConcealed);
            seat.allow_kokushi = (rc_o[s] == hydra3::v8_joint_dfa::kMaxConcealed);
            seat.mix_shared_theta = false;
            seat.mix_b0 = 0.0;
            seat.mix_b1 = 0.0;

            if (is_rii[s]) {
                seat.tenpai_required = true;
                seat.use_tenpai_mixture = false;
                seat.theta = theta_ten[s];
                seat.genbutsu_mask = meta.genb[s] & kJointDfaMask34;
            } else if (!(p_ten[s] > 1.0e-4)) {
                seat.tenpai_required = false;
                seat.use_tenpai_mixture = false;
                seat.theta = theta_bag[s];
                seat.genbutsu_mask = 0ULL;
            } else {
                // Clamp non-Riichi p_ten strictly below 1 so the A2 bag+tenpai mixture keeps full
                // support over both bag and tenpai hands under one unified partition function.
                const double p_eff = std::min(p_ten[s], 1.0 - 1.0e-4);
                const std::uint64_t nr_gb =
                    non_riichi_genbutsu ? (meta.genb[s] & kJointDfaMask34) : 0ULL;
                seat.tenpai_required = false;
                seat.use_tenpai_mixture = true;
                seat.mix_shared_theta = false;
                seat.theta = theta_bag[s];
                seat.theta_tenpai = theta_ten[s];
                seat.genbutsu_mask = nr_gb;

                auto& calib_ws = tls.ws.seat(0);
                bool calib_ok = calib_ws.prepare(seat, supply34.data(), true);
                if ((!calib_ok || !calib_ws.mix_tenpai_valid()) && seat.genbutsu_mask != 0ULL) {
                    seat.genbutsu_mask = 0ULL;
                    ++loc_fallback;
                    calib_ok = calib_ws.prepare(seat, supply34.data(), true);
                }
                if (calib_ok && calib_ws.mix_bag_valid() && calib_ws.mix_tenpai_valid()) {
                    const double log_z_bag = calib_ws.mix_log_z_bag();
                    const double log_z_ten = calib_ws.mix_log_z_tenpai();
                    if (std::isfinite(log_z_bag) && std::isfinite(log_z_ten)) {
                        seat.mix_b0 = 0.0;
                        seat.mix_b1 = std::clamp(
                            std::log(p_eff / (1.0 - p_eff)) + (log_z_bag - log_z_ten),
                            -40.0,
                            40.0
                        );
                    } else {
                        seat.use_tenpai_mixture = false;
                        seat.tenpai_required = false;
                        seat.genbutsu_mask = 0ULL;
                        ++loc_fallback;
                    }
                } else {
                    seat.use_tenpai_mixture = false;
                    seat.tenpai_required = false;
                    seat.genbutsu_mask = 0ULL;
                    ++loc_fallback;
                }
            }
        }
        return spec;
    }

    bool prepare_plan(
        const hydra3::v8_joint_dfa::JointTableSpec& spec,
        ThreadLocalJointDfaState& tls
    ) const {
        const auto order = choose_scarcity_seat_order(spec);
        return hydra3::v8_joint_dfa::prepare_scarcity_plan(
            spec,
            tls.ws,
            tls.plan,
            order,
            delta,
            false
        );
    }

    bool relax_one_step_joint(
        hydra3::v8_joint_dfa::JointTableSpec& spec,
        const bool (&is_rii)[kJointDfaOpps],
        const double (&base_theta)[kJointDfaOpps][kJointDfaFaces],
        std::int64_t& loc_fallback,
        bool& riichi_dropped
    ) const noexcept {
        for (int pass = 0; pass < 2; ++pass) {
            const bool target_rii = (pass == 1);
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (spec.seats[su].tenpai_required && is_rii[s] == target_rii &&
                    spec.seats[su].genbutsu_mask != 0ULL) {
                    spec.seats[su].genbutsu_mask = 0ULL;
                    ++loc_fallback;
                    return true;
                }
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            const bool target_rii = (pass == 1);
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (spec.seats[su].tenpai_required && is_rii[s] == target_rii) {
                    spec.seats[su].tenpai_required = false;
                    spec.seats[su].use_tenpai_mixture = false;
                    spec.seats[su].genbutsu_mask = 0ULL;
                    set_seat_theta(spec.seats[su], base_theta[s]);
                    ++loc_fallback;
                    if (target_rii) {
                        riichi_dropped = true;
                    }
                    return true;
                }
            }
        }
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (spec.seats[su].use_tenpai_mixture) {
                spec.seats[su].use_tenpai_mixture = false;
                spec.seats[su].tenpai_required = false;
                spec.seats[su].genbutsu_mask = 0ULL;
                set_seat_theta(spec.seats[su], base_theta[s]);
                ++loc_fallback;
                return true;
            }
        }
        return false;
    }

    bool prepare_with_relaxation(
        hydra3::v8_joint_dfa::JointTableSpec& spec,
        const bool (&is_rii)[kJointDfaOpps],
        const double (&base_theta)[kJointDfaOpps][kJointDfaFaces],
        ThreadLocalJointDfaState& tls,
        std::int64_t& loc_fallback,
        bool& riichi_dropped
    ) const {
        if (prepare_plan(spec, tls)) {
            return true;
        }
        bool relaxed_any = false;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (!spec.seats[su].tenpai_required || spec.seats[su].genbutsu_mask == 0ULL) {
                continue;
            }
            if (!tls.ws.seat(0).prepare(spec.seats[su], spec.supply.data(), true)) {
                spec.seats[su].genbutsu_mask = 0ULL;
                ++loc_fallback;
                relaxed_any = true;
            }
        }
        if (relaxed_any && prepare_plan(spec, tls)) {
            return true;
        }
        for (int pass = 0; pass < 2; ++pass) {
            const bool target_rii = (pass == 1);
            relaxed_any = false;
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (!spec.seats[su].tenpai_required || is_rii[s] != target_rii) {
                    continue;
                }
                if (!tls.ws.seat(0).prepare(spec.seats[su], spec.supply.data(), true)) {
                    spec.seats[su].tenpai_required = false;
                    spec.seats[su].use_tenpai_mixture = false;
                    spec.seats[su].genbutsu_mask = 0ULL;
                    set_seat_theta(spec.seats[su], base_theta[s]);
                    ++loc_fallback;
                    if (target_rii) {
                        riichi_dropped = true;
                    }
                    relaxed_any = true;
                }
            }
            if (relaxed_any && prepare_plan(spec, tls)) {
                return true;
            }
        }
        while (relax_one_step_joint(spec, is_rii, base_theta, loc_fallback, riichi_dropped)) {
            if (prepare_plan(spec, tls)) {
                return true;
            }
        }
        return false;
    }

    void write_lifted_world(
        int g,
        int world_k,
        const hydra3::v8_joint_dfa::JointWorldSample& sample,
        double log_w,
        const hydra3::tpu_host::belief_detail::BeliefGameMeta& meta,
        const double (&red5_mult)[3][4],
        std::uint64_t lift_rng
    ) const noexcept {
        static constexpr int kRed5Faces[3] = {4, 13, 22};
        const std::size_t gk = static_cast<std::size_t>(g) * static_cast<std::size_t>(K) +
            static_cast<std::size_t>(world_k);
        std::uint8_t* dst = out_worlds + gk * 148U;

        for (int s = 0; s < kJointDfaOpps; ++s) {
            std::uint8_t* row = dst + static_cast<std::size_t>(s) * 37U;
            std::memcpy(
                row,
                sample.hands[static_cast<std::size_t>(s)].data(),
                static_cast<std::size_t>(kJointDfaFaces)
            );
            row[34] = 0U;
            row[35] = 0U;
            row[36] = 0U;
        }
        std::uint8_t* wall_row = dst + 3U * 37U;
        std::memcpy(wall_row, sample.wall.data(), static_cast<std::size_t>(kJointDfaFaces));
        wall_row[34] = 0U;
        wall_row[35] = 0U;
        wall_row[36] = 0U;

        for (int r = 0; r < 3; ++r) {
            const int f = kRed5Faces[r];
            const int red_idx = 34 + r;
            const int n_red = meta.unseen_37[red_idx];
            for (int copy = 0; copy < n_red; ++copy) {
                double w[4] = {};
                double w_sum = 0.0;
                int fallback_z = -1;
                for (int z = 0; z < 4; ++z) {
                    const std::uint8_t nz = dst[static_cast<std::size_t>(z * 37 + f)];
                    if (nz > 0U) {
                        if (fallback_z < 0) {
                            fallback_z = z;
                        }
                        w[z] = static_cast<double>(nz) * red5_mult[r][z];
                        w_sum += w[z];
                    }
                }
                if (fallback_z < 0) {
                    break;
                }
                int chosen_z = fallback_z;
                if (w_sum > 0.0) {
                    const double u = hydra3::v8_dfa::detail::uniform_unit(lift_rng) * w_sum;
                    double acc = 0.0;
                    for (int z = 0; z < 4; ++z) {
                        if (w[z] <= 0.0) {
                            continue;
                        }
                        acc += w[z];
                        chosen_z = z;
                        if (u < acc) {
                            break;
                        }
                    }
                }
                --dst[static_cast<std::size_t>(chosen_z * 37 + f)];
                ++dst[static_cast<std::size_t>(chosen_z * 37 + red_idx)];
            }
        }
        out_log_weight[gk] = log_w;
        out_valid[gk] = 1U;
    }

    int sample_mode_worlds(
        int g,
        int slot_base,
        int k_m,
        std::uint64_t mode_seed,
        const hydra3::v8_joint_dfa::JointTableSpec& spec,
        const hydra3::tpu_host::belief_detail::BeliefGameMeta& meta,
        const double (&red5_mult)[3][4],
        ThreadLocalJointDfaState& tls,
        double& out_mode_acc
    ) const {
        using hydra3::v8_joint_dfa::JointWorldSample;
        const bool is_seq = (batch_mode == JointDfaBatchMode::kSeq);
        const std::size_t gk0 = static_cast<std::size_t>(g) * static_cast<std::size_t>(K);
        const double init_lw = is_seq ? -std::numeric_limits<double>::infinity() : 0.0;
        for (int j = 0; j < k_m; ++j) {
            const std::size_t gk = gk0 + static_cast<std::size_t>(slot_base + j);
            out_valid[gk] = 0U;
            out_log_weight[gk] = init_lw;
        }
        out_mode_acc = 0.0;

        if (is_seq) {
            std::uint64_t rng = mode_seed;
            int n_ok = 0;
            for (int j = 0; j < k_m; ++j) {
                JointWorldSample sample{};
                if (hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(
                        spec,
                        tls.plan,
                        tls.ws,
                        rng,
                        sample
                    ) &&
                    sample.valid) {
                    write_lifted_world(
                        g,
                        slot_base + j,
                        sample,
                        sample.log_weight,
                        meta,
                        red5_mult,
                        derive_joint_lift_seed(mode_seed, j)
                    );
                    ++n_ok;
                }
            }
            out_mode_acc = static_cast<double>(n_ok) / static_cast<double>(k_m);
            return n_ok;
        }

        const int eff_chains = std::min(n_chains, k_m);
        const int base_per_chain = k_m / eff_chains;
        const int extra = k_m % eff_chains;
        constexpr int kMaxInitAttempts = 256;

        std::uint64_t mh_steps = 0ULL;
        std::uint64_t mh_accepted = 0ULL;
        int n_valid = 0;
        int local_slot = 0;
        for (int c = 0; c < eff_chains; ++c) {
            const int count_c = base_per_chain + ((c < extra) ? 1 : 0);
            std::uint64_t rng = derive_joint_chain_seed(mode_seed, c);

            JointWorldSample cur{};
            for (int att = 0; att < kMaxInitAttempts && !cur.valid; ++att) {
                hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    cur
                );
            }
            if (!cur.valid) {
                if (c == 0) {
                    return 0;
                }
                local_slot += count_c;
                continue;
            }

            for (int b = 0; b < burn_in; ++b) {
                hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    cur
                );
            }

            for (int j = 0; j < count_c; ++j) {
                const bool acc = hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    cur
                );
                ++mh_steps;
                if (acc) {
                    ++mh_accepted;
                }
                write_lifted_world(
                    g,
                    slot_base + local_slot + j,
                    cur,
                    0.0,
                    meta,
                    red5_mult,
                    derive_joint_lift_seed(mode_seed, local_slot + j)
                );
                ++n_valid;
            }
            local_slot += count_c;
        }
        out_mode_acc = (mh_steps > 0ULL)
            ? (static_cast<double>(mh_accepted) / static_cast<double>(mh_steps))
            : 0.0;
        return n_valid;
    }

    // Report #6 section 9.3 / Lean Theorems #107/#108: zero-burn-in Besag-Clifford reversible-path
    // IMH anchored at the true unobserved world H*. Draws J uniformly in {0..K} via rejection,
    // runs J reversible IMH steps backward and K-J steps forward from anchor with independent RNG
    // streams, yielding exact conditional uniformity with zero burn-in and log_weight = 0.0.
    void sample_besag_clifford_worlds(
        int g,
        std::uint64_t root_seed,
        const hydra3::v8_joint_dfa::JointTableSpec& spec,
        const hydra3::v8_joint_dfa::JointWorldSample& anchor,
        const hydra3::tpu_host::belief_detail::BeliefGameMeta& meta,
        const double (&red5_mult)[3][4],
        ThreadLocalJointDfaState& tls,
        double& out_acc_rate
    ) const {
        using hydra3::v8_joint_dfa::JointWorldSample;
        const std::uint64_t bound = static_cast<std::uint64_t>(K) + 1ULL;
        const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() -
            (std::numeric_limits<std::uint64_t>::max() % bound);
        std::uint64_t j_rng = derive_joint_chain_seed(root_seed, 2);
        std::uint64_t r = hydra3::v8_dfa::detail::splitmix64_next(j_rng);
        while (r >= limit) {
            r = hydra3::v8_dfa::detail::splitmix64_next(j_rng);
        }
        const int j_split = static_cast<int>(r % bound);

        std::uint64_t mh_accepted = 0ULL;

        std::uint64_t rng_bwd = derive_joint_chain_seed(root_seed, 0);
        JointWorldSample cur_bwd = anchor;
        for (int s = 0; s < j_split; ++s) {
            if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng_bwd,
                    cur_bwd
                )) {
                ++mh_accepted;
            }
            write_lifted_world(
                g,
                s,
                cur_bwd,
                0.0,
                meta,
                red5_mult,
                derive_joint_lift_seed(root_seed, s)
            );
        }

        std::uint64_t rng_fwd = derive_joint_chain_seed(root_seed, 1);
        JointWorldSample cur_fwd = anchor;
        for (int s = j_split; s < K; ++s) {
            if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng_fwd,
                    cur_fwd
                )) {
                ++mh_accepted;
            }
            write_lifted_world(
                g,
                s,
                cur_fwd,
                0.0,
                meta,
                red5_mult,
                derive_joint_lift_seed(root_seed, s)
            );
        }

        out_acc_rate = (K > 0) ? (static_cast<double>(mh_accepted) / static_cast<double>(K)) : 0.0;
    }

    void run_root(
        int g,
        ThreadLocalJointDfaState& tls,
        std::int64_t& loc_fallback,
        std::int64_t& loc_active_modes,
        std::int64_t& loc_raw_riichi_invalid
    ) const {
        using hydra3::tpu_host::belief_detail::BeliefGameMeta;
        using hydra3::tpu_host::belief_detail::build_belief_game_meta;
        using hydra3::tpu_host::belief_detail::compute_non_riichi_tenpai_prob;
        using hydra3::tpu_host::belief_detail::hoist_belief_game_meta_caches;
        using hydra3::tpu_host::belief_detail::red_slot;
        using hydra3::v8_joint_dfa::JointTableSpec;

        const auto gu = static_cast<std::size_t>(g);
        const float* b1_g = (b1_ptr != nullptr) ? (b1_ptr + gu * 148U) : nullptr;
        const float* b2_g = (b2_ptr != nullptr) ? (b2_ptr + gu * 102U) : nullptr;
        const std::uint8_t* gb_g = (gb_ptr != nullptr) ? (gb_ptr + gu * 102U) : nullptr;

        BeliefGameMeta meta{};
        build_belief_game_meta(roots[gu], *rules, gb_g, nullptr, meta);
        hoist_belief_game_meta_caches(meta, b1_g, b2_g, b2_logit_bias, b2_is_nwm);

        std::array<std::uint8_t, kJointDfaFaces> supply34{};
        for (int f = 0; f < kJointDfaFaces; ++f) {
            const int rf = red_slot(f);
            const int cnt = meta.unseen_37[f] + ((rf >= 0) ? meta.unseen_37[rf] : 0);
            supply34[static_cast<std::size_t>(f)] =
                static_cast<std::uint8_t>(std::clamp(cnt, 0, 4));
        }

        int rc_o[kJointDfaOpps] = {};
        bool is_rii[kJointDfaOpps] = {};
        double p_ten[kJointDfaOpps] = {};
        for (int s = 0; s < kJointDfaOpps; ++s) {
            int rc = meta.zone_sz[s];
            if (!hydra3::v8_dfa::detail::is_valid_rc_o(rc)) {
                rc = 13 - 3 * std::clamp(meta.opp_melds[s], 0, 4);
            }
            rc_o[s] = rc;
            is_rii[s] = (((meta.riichi_mask >> s) & 1) != 0);
            if (is_rii[s]) {
                p_ten[s] = 1.0;
            } else if (b2_is_nwm) {
                p_ten[s] = std::clamp(static_cast<double>(meta.p_b2_tenpai[s]), 0.0, 1.0);
            } else {
                const float pt = compute_non_riichi_tenpai_prob(
                    meta.opp_melds[s],
                    meta.opp_disc_cnt[s],
                    meta.p_b2_tenpai[s],
                    false
                );
                p_ten[s] = std::clamp(static_cast<double>(pt), 0.0, 1.0);
            }
        }

        double base_theta[kJointDfaOpps][kJointDfaFaces] = {};
        double red5_mult[3][4] = {{1.0, 1.0, 1.0, 1.0}, {1.0, 1.0, 1.0, 1.0}, {1.0, 1.0, 1.0, 1.0}};
        if (b1_g != nullptr) {
            auto safe_b1 = [](float v) noexcept -> double {
                return std::isfinite(v) ? static_cast<double>(v) : 0.0;
            };
            for (int f = 0; f < kJointDfaFaces; ++f) {
                if (supply34[static_cast<std::size_t>(f)] == 0U) {
                    continue;
                }
                const int rf = red_slot(f);
                const double cb = static_cast<double>(meta.unseen_37[f]);
                const double cr = (rf >= 0) ? static_cast<double>(meta.unseen_37[rf]) : 0.0;
                const double tot = cb + cr;
                double p34[4] = {};
                for (int z = 0; z < 4; ++z) {
                    const float* b1_z = b1_g + static_cast<std::size_t>(z) * 37U;
                    double pf = safe_b1(b1_z[f]);
                    if (rf >= 0) {
                        pf = (tot > 0.0) ? ((cb * safe_b1(b1_z[f]) + cr * safe_b1(b1_z[rf])) / tot)
                                         : 0.25;
                    }
                    p34[z] = std::clamp(pf, 1.0e-6, 1.0);
                }
                for (int s = 0; s < kJointDfaOpps; ++s) {
                    base_theta[s][f] = std::clamp(std::log(p34[s] / p34[3]), -12.0, 12.0);
                }
            }
            static constexpr int kRed5Faces[3] = {4, 13, 22};
            for (int r = 0; r < 3; ++r) {
                const int f = kRed5Faces[r];
                for (int z = 0; z < 4; ++z) {
                    const float* b1_z = b1_g + static_cast<std::size_t>(z) * 37U;
                    const double p_red = std::max(safe_b1(b1_z[34 + r]), 0.0);
                    const double p_blk = std::max(safe_b1(b1_z[f]), 1.0e-6);
                    red5_mult[r][z] = std::clamp(p_red / p_blk, 0.05, 20.0);
                }
            }
        }

        bool w_true_parse_ok = false;
        std::array<std::array<std::uint8_t, kJointDfaFaces>, kJointDfaOpps> h_true_hands{};
        if (w_true_ptr != nullptr) {
            out_w_true_log_w_base[gu] = 0.0;
            out_w_true_valid[gu] = 0U;
            w_true_parse_ok = extract_w_true_34_and_red(
                w_true_ptr + gu * w_true_stride,
                w_true_width,
                meta.unseen_37,
                h_true_hands,
                nullptr
            );
        }

        if (batch_mode == JointDfaBatchMode::kBesagCliffordImh) {
            ++loc_active_modes;
            JointTableSpec spec = build_unified_a2_spec(
                supply34,
                rc_o,
                is_rii,
                p_ten,
                base_theta,
                meta,
                tls,
                loc_fallback
            );
            const std::uint64_t root_seed = derive_joint_root_seed(seed, g);
            bool riichi_dropped = false;
            const bool ok = prepare_with_relaxation(
                spec,
                is_rii,
                base_theta,
                tls,
                loc_fallback,
                riichi_dropped
            );
            if (riichi_dropped) {
                loc_raw_riichi_invalid += static_cast<std::int64_t>(K);
            }
            if (!ok) {
                const std::size_t gk0 = gu * static_cast<std::size_t>(K);
                for (int k = 0; k < K; ++k) {
                    const std::size_t gk = gk0 + static_cast<std::size_t>(k);
                    out_valid[gk] = 0U;
                    out_log_weight[gk] = 0.0;
                }
                if (out_w_true_valid != nullptr && out_w_true_log_w_base != nullptr) {
                    out_w_true_valid[gu] = 0U;
                    out_w_true_log_w_base[gu] = 0.0;
                }
                out_accept_rate[gu] = 0.0;
                ++loc_fallback;
                return;
            }

            // Evaluate H* on the strictly public spec & plan; NEVER relax spec conditionally on H*.
            hydra3::v8_joint_dfa::JointWorldSample anchor{};
            bool eval_ok = false;
            if (w_true_parse_ok) {
                eval_ok = hydra3::v8_joint_dfa::eval_3seat_scarcity_stats(
                    spec,
                    tls.plan,
                    h_true_hands,
                    tls.ws,
                    anchor
                );
            }
            if (eval_ok && anchor.valid && std::isfinite(anchor.log_R) &&
                std::isfinite(anchor.log_weight)) {
                if (out_w_true_valid != nullptr && out_w_true_log_w_base != nullptr) {
                    out_w_true_valid[gu] = 1U;
                    out_w_true_log_w_base[gu] = anchor.log_weight;
                }
                double bc_acc = 0.0;
                sample_besag_clifford_worlds(
                    g,
                    root_seed,
                    spec,
                    anchor,
                    meta,
                    red5_mult,
                    tls,
                    bc_acc
                );
                out_accept_rate[gu] = bc_acc;
            } else {
                if (out_w_true_valid != nullptr && out_w_true_log_w_base != nullptr) {
                    out_w_true_valid[gu] = 0U;
                    out_w_true_log_w_base[gu] = 0.0;
                }
                ++loc_fallback;
                double fb_acc = 0.0;
                (void)sample_mode_worlds(g, 0, K, root_seed, spec, meta, red5_mult, tls, fb_acc);
                out_accept_rate[gu] = fb_acc;
            }
            return;
        }

        if (batch_mode == JointDfaBatchMode::kSeq) {
            ++loc_active_modes;
            JointTableSpec spec = build_unified_a2_spec(
                supply34,
                rc_o,
                is_rii,
                p_ten,
                base_theta,
                meta,
                tls,
                loc_fallback
            );
            const std::uint64_t mode_seed = derive_joint_mode_seed(seed, g, 0);
            bool riichi_dropped = false;
            bool ok = prepare_with_relaxation(
                spec,
                is_rii,
                base_theta,
                tls,
                loc_fallback,
                riichi_dropped
            );
            if (!ok) {
                const std::size_t gk0 = gu * static_cast<std::size_t>(K);
                const double kNegInf = -std::numeric_limits<double>::infinity();
                for (int k = 0; k < K; ++k) {
                    const std::size_t gk = gk0 + static_cast<std::size_t>(k);
                    out_valid[gk] = 0U;
                    out_log_weight[gk] = kNegInf;
                }
            }
            double mode_acc = 0.0;
            int n_valid_mode = 0;
            while (ok) {
                n_valid_mode =
                    sample_mode_worlds(g, 0, K, mode_seed, spec, meta, red5_mult, tls, mode_acc);
                if (n_valid_mode > 0) {
                    break;
                }
                if (!relax_one_step_joint(spec, is_rii, base_theta, loc_fallback, riichi_dropped)) {
                    break;
                }
                ok = prepare_with_relaxation(
                    spec,
                    is_rii,
                    base_theta,
                    tls,
                    loc_fallback,
                    riichi_dropped
                );
            }
            if (w_true_ptr != nullptr && w_true_parse_ok && ok && n_valid_mode > 0) {
                hydra3::v8_joint_dfa::JointWorldSample w_true_st{};
                if (hydra3::v8_joint_dfa::eval_3seat_scarcity_stats(
                        spec,
                        tls.plan,
                        h_true_hands,
                        tls.ws,
                        w_true_st
                    ) &&
                    w_true_st.valid && std::isfinite(w_true_st.log_weight)) {
                    out_w_true_log_w_base[gu] = w_true_st.log_weight;
                    out_w_true_valid[gu] = 1U;
                }
            }
            if (riichi_dropped) {
                loc_raw_riichi_invalid += static_cast<std::int64_t>(K);
            }
            out_accept_rate[gu] = mode_acc;
            return;
        }

        int k_mode[8] = {};
        allocate_mode_counts(p_ten, meta.riichi_mask, K, k_mode);

        bool best_w_true_valid = false;
        int best_w_true_tenpai_pop = -1;
        int best_w_true_k_m = -1;
        int best_w_true_gb_pop = -1;
        double best_w_true_log_w_base = 0.0;

        double acc_weighted_sum = 0.0;
        int acc_weight_total = 0;
        int slot_base = 0;
        for (int m = 0; m < 8; ++m) {
            const int k_m = k_mode[m];
            if (k_m <= 0) {
                continue;
            }
            ++loc_active_modes;

            JointTableSpec spec{};
            spec.supply = supply34;
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                const bool tenpai = (((m >> s) & 1) != 0);
                spec.seats[su].rc_o = rc_o[s];
                spec.seats[su].tenpai_required = tenpai;
                spec.seats[su].allow_chiitoi = true;
                spec.seats[su].allow_kokushi = true;
                spec.seats[su].genbutsu_mask = (tenpai && (is_rii[s] || non_riichi_genbutsu))
                    ? (meta.genb[s] & kJointDfaMask34)
                    : 0ULL;
                set_seat_theta(spec.seats[su], base_theta[s]);
            }

            const std::uint64_t mode_seed = derive_joint_mode_seed(seed, g, m);
            bool riichi_dropped = false;
            bool ok = prepare_with_relaxation(
                spec,
                is_rii,
                base_theta,
                tls,
                loc_fallback,
                riichi_dropped
            );
            double mode_acc = 0.0;
            int n_valid_mode = 0;
            while (ok) {
                n_valid_mode = sample_mode_worlds(
                    g,
                    slot_base,
                    k_m,
                    mode_seed,
                    spec,
                    meta,
                    red5_mult,
                    tls,
                    mode_acc
                );
                if (n_valid_mode > 0) {
                    break;
                }
                if (!relax_one_step_joint(spec, is_rii, base_theta, loc_fallback, riichi_dropped)) {
                    break;
                }
                ok = prepare_with_relaxation(
                    spec,
                    is_rii,
                    base_theta,
                    tls,
                    loc_fallback,
                    riichi_dropped
                );
            }
            if (w_true_parse_ok && ok && n_valid_mode > 0) {
                hydra3::v8_joint_dfa::JointWorldSample w_true_st{};
                if (hydra3::v8_joint_dfa::eval_3seat_scarcity_stats(
                        spec,
                        tls.plan,
                        h_true_hands,
                        tls.ws,
                        w_true_st
                    ) &&
                    w_true_st.valid && std::isfinite(w_true_st.log_weight)) {
                    int ten_pop = 0;
                    int gb_pop = 0;
                    for (int s = 0; s < kJointDfaOpps; ++s) {
                        const auto su = static_cast<std::size_t>(s);
                        if (spec.seats[su].tenpai_required) {
                            ++ten_pop;
                        }
                        gb_pop += std::popcount(spec.seats[su].genbutsu_mask & kJointDfaMask34);
                    }
                    const bool better = !best_w_true_valid || (ten_pop > best_w_true_tenpai_pop) ||
                        (ten_pop == best_w_true_tenpai_pop &&
                         (k_m > best_w_true_k_m ||
                          (k_m == best_w_true_k_m && gb_pop > best_w_true_gb_pop)));
                    if (better) {
                        best_w_true_valid = true;
                        best_w_true_tenpai_pop = ten_pop;
                        best_w_true_k_m = k_m;
                        best_w_true_gb_pop = gb_pop;
                        best_w_true_log_w_base = w_true_st.log_weight;
                    }
                }
            }
            if (riichi_dropped) {
                loc_raw_riichi_invalid += static_cast<std::int64_t>(k_m);
            }
            acc_weighted_sum += static_cast<double>(k_m) * mode_acc;
            acc_weight_total += k_m;
            slot_base += k_m;
        }
        if (w_true_ptr != nullptr && best_w_true_valid) {
            out_w_true_log_w_base[gu] = best_w_true_log_w_base;
            out_w_true_valid[gu] = 1U;
        }
        out_accept_rate[gu] = (acc_weight_total > 0)
            ? (acc_weighted_sum / static_cast<double>(acc_weight_total))
            : 0.0;
    }

    void operator()(int lo, int hi) const {
        ThreadLocalJointDfaState& tls = get_tls_joint_dfa_state();
        std::int64_t loc_fallback = 0;
        std::int64_t loc_active_modes = 0;
        std::int64_t loc_raw_riichi_invalid = 0;
        for (int g = lo; g < hi; ++g) {
            run_root(g, tls, loc_fallback, loc_active_modes, loc_raw_riichi_invalid);
        }
        fallback_total->fetch_add(loc_fallback, std::memory_order_relaxed);
        active_modes_total->fetch_add(loc_active_modes, std::memory_order_relaxed);
        raw_riichi_invalid_total->fetch_add(loc_raw_riichi_invalid, std::memory_order_relaxed);
    }
};

nb::dict sample_joint_dfa_worlds_batch_py(
    BeliefSearchPool& sp,
    const nb::object& state_bytes_list,
    const nb::object& b1_probs,
    const nb::object& b2_probs,
    int K,
    std::uint64_t seed,
    const nb::object& genbutsu_3x34,
    float b2_logit_bias,
    bool b2_is_nwm,
    double alpha_bag,
    double alpha_tenpai,
    const nb::object& beta_bag_34,
    const nb::object& beta_tenpai_34,
    const std::string& mode,
    int burn_in,
    int n_chains,
    double delta,
    bool non_riichi_genbutsu,
    const nb::object& w_true_u8
) {
    const std::vector<mahcu::State> roots =
        parse_state_bytes_list(state_bytes_list, "sample_joint_dfa_worlds_batch");
    const int G = static_cast<int>(roots.size());
    const auto gu = static_cast<std::size_t>(G);

    if (K < 0) {
        throw std::invalid_argument("sample_joint_dfa_worlds_batch: K must be >= 0");
    }
    if (burn_in < 0) {
        throw std::invalid_argument("sample_joint_dfa_worlds_batch: burn_in must be >= 0");
    }
    if (n_chains <= 0) {
        throw std::invalid_argument("sample_joint_dfa_worlds_batch: n_chains must be > 0");
    }
    if (!std::isfinite(delta) || delta <= 0.0 || delta > 1.0) {
        throw std::invalid_argument("sample_joint_dfa_worlds_batch: delta must be in (0, 1]");
    }
    if (!std::isfinite(b2_logit_bias) || !std::isfinite(alpha_bag) ||
        !std::isfinite(alpha_tenpai)) {
        throw std::invalid_argument(
            "sample_joint_dfa_worlds_batch: b2_logit_bias, alpha_bag, and alpha_tenpai must be "
            "finite"
        );
    }
    JointDfaBatchMode batch_mode = JointDfaBatchMode::kImh;
    if (mode == "scarcity_imh") {
        batch_mode = JointDfaBatchMode::kImh;
    } else if (mode == "scarcity_seq") {
        batch_mode = JointDfaBatchMode::kSeq;
    } else if (mode == "besag_clifford_imh") {
        batch_mode = JointDfaBatchMode::kBesagCliffordImh;
    } else {
        throw std::invalid_argument(
            "sample_joint_dfa_worlds_batch: unsupported mode '" + mode +
            "' (expected 'scarcity_imh', 'scarcity_seq', or 'besag_clifford_imh')"
        );
    }

    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2, h_gb, h_w_true;
    const float* p_b1 = parse_opt_f32_flat(b1_probs, gu * 148U, "b1_probs", h_b1);
    const float* p_b2 = parse_opt_f32_flat(b2_probs, gu * 102U, "b2_probs", h_b2);
    const std::uint8_t* p_gb = parse_opt_u8_flat(genbutsu_3x34, gu * 102U, "genbutsu_3x34", h_gb);
    const ParsedWTrueU8 parsed_w_true =
        parse_opt_w_true_u8(w_true_u8, G, "sample_joint_dfa_worlds_batch", h_w_true);
    if (batch_mode == JointDfaBatchMode::kBesagCliffordImh && !parsed_w_true.present) {
        throw std::invalid_argument("mode='besag_clifford_imh' requires w_true_u8.");
    }

    std::array<double, kJointDfaFaces> beta_bag{};
    std::array<double, kJointDfaFaces> beta_tenpai{};
    parse_opt_f64_34(beta_bag_34, "beta_bag_34", beta_bag);
    parse_opt_f64_34(beta_tenpai_34, "beta_tenpai_34", beta_tenpai);

    const auto ku = static_cast<std::size_t>(K);
    const std::size_t gk = gu * ku;
    auto worlds_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk * 148U));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto log_w_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gk));
    auto acc_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    std::unique_ptr<double[]> w_true_log_w_base_buf;
    std::unique_ptr<std::uint8_t[]> w_true_valid_buf;
    if (parsed_w_true.present) {
        w_true_log_w_base_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
        w_true_valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
    }

    std::atomic<std::int64_t> fallback_total{0};
    std::atomic<std::int64_t> active_modes_total{0};
    std::atomic<std::int64_t> raw_riichi_invalid_total{0};

    if (G > 0 && K > 0) {
        JointDfaWorldsBatchWorker worker{};
        worker.roots = roots.data();
        worker.rules = &sp.rules();
        worker.b1_ptr = p_b1;
        worker.b2_ptr = p_b2;
        worker.gb_ptr = p_gb;
        if (parsed_w_true.present) {
            worker.w_true_ptr = parsed_w_true.ptr;
            worker.w_true_width = parsed_w_true.width;
            worker.w_true_stride = parsed_w_true.stride;
            worker.out_w_true_log_w_base = w_true_log_w_base_buf.get();
            worker.out_w_true_valid = w_true_valid_buf.get();
        }
        worker.out_worlds = worlds_buf.get();
        worker.out_valid = valid_buf.get();
        worker.out_log_weight = log_w_buf.get();
        worker.out_accept_rate = acc_buf.get();
        worker.fallback_total = &fallback_total;
        worker.active_modes_total = &active_modes_total;
        worker.raw_riichi_invalid_total = &raw_riichi_invalid_total;
        worker.K = K;
        worker.seed = seed;
        worker.b2_logit_bias = b2_logit_bias;
        worker.b2_is_nwm = b2_is_nwm;
        worker.alpha_bag = alpha_bag;
        worker.alpha_tenpai = alpha_tenpai;
        worker.beta_bag = beta_bag;
        worker.beta_tenpai = beta_tenpai;
        worker.batch_mode = batch_mode;
        worker.burn_in = burn_in;
        worker.n_chains = n_chains;
        worker.delta = delta;
        worker.non_riichi_genbutsu = non_riichi_genbutsu;

        nb::gil_scoped_release release;
        (void)hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        (void)hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness::global();
        if (sp.num_threads() <= 1 || G <= 1) {
            worker(0, G);
        } else {
            sp.pool().parallel_for_dynamic(G, 1, worker);
        }
    }

    nb::dict out;
    out["worlds_4x37"] = wrap_owned_nd(worlds_buf, {gu, ku, 4U, 37U});
    out["world_valid"] = wrap_owned_nd(valid_buf, {gu, ku});
    out["log_weight_f64"] = wrap_owned_nd(log_w_buf, {gu, ku});
    out["accept_rate_f64"] = wrap_owned_nd(acc_buf, {gu});
    if (parsed_w_true.present) {
        out["w_true_log_w_base_f64"] = wrap_owned_nd(w_true_log_w_base_buf, {gu});
        out["w_true_valid_u8"] = wrap_owned_nd(w_true_valid_buf, {gu});
    }
    out["fallback_count"] = nb::int_(fallback_total.load(std::memory_order_relaxed));
    out["active_modes_total"] = nb::int_(active_modes_total.load(std::memory_order_relaxed));
    out["raw_riichi_invalid"] = nb::int_(raw_riichi_invalid_total.load(std::memory_order_relaxed));
    return out;
}

struct ThreadLocalDefensiveMisState {
    hydra3::v8_joint_dfa::DefensiveMisWorkspace mis_ws{};
    std::vector<hydra3::v8_joint_dfa::DefensiveMisSample> samples{};
};

inline ThreadLocalDefensiveMisState& get_tls_defensive_mis_state() {
    thread_local std::unique_ptr<ThreadLocalDefensiveMisState> state;
    if (!state) {
        state = std::make_unique<ThreadLocalDefensiveMisState>();
    }
    return *state;
}

inline hydra3::v8_joint_dfa::MarkedWaitPartitionWorkspace& get_tls_marked_wait_ws() {
    thread_local std::unique_ptr<hydra3::v8_joint_dfa::MarkedWaitPartitionWorkspace> ws;
    if (!ws) {
        ws = std::make_unique<hydra3::v8_joint_dfa::MarkedWaitPartitionWorkspace>();
    }
    return *ws;
}

inline void parse_opt_shortlist_masks(
    const nb::object& shortlist_tile_faces,
    int G,
    std::vector<std::uint64_t>& out_masks
) {
    out_masks.assign(static_cast<std::size_t>(G), 0ULL);
    if (shortlist_tile_faces.is_none()) {
        return;
    }
    auto arr = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(shortlist_tile_faces);
    if (arr.ndim() != 2U || static_cast<int>(arr.shape(0)) != G) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: shortlist_tile_faces must have shape (G, M)"
        );
    }
    const auto dt = arr.dtype();
    const bool is_i32 =
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U);
    const bool is_i64 =
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 64U);
    if (!is_i32 && !is_i64) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: shortlist_tile_faces must be contiguous int32[G, M]"
        );
    }
    const std::size_t M = arr.shape(1);
    if (M == 0U || G == 0) {
        return;
    }
    if (is_i32) {
        const auto* ptr = static_cast<const std::int32_t*>(arr.data());
        for (int g = 0; g < G; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            std::uint64_t mask = 0ULL;
            for (std::size_t m = 0U; m < M; ++m) {
                const std::int32_t f = ptr[gu * M + m];
                if (f >= kJointDfaFaces) {
                    throw std::invalid_argument(
                        "sample_defensive_mis_worlds_batch: shortlist_tile_faces values must be < "
                        "34"
                    );
                }
                if (f >= 0) {
                    mask |= (1ULL << static_cast<unsigned>(f));
                }
            }
            out_masks[gu] = mask;
        }
    } else {
        const auto* ptr = static_cast<const std::int64_t*>(arr.data());
        for (int g = 0; g < G; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            std::uint64_t mask = 0ULL;
            for (std::size_t m = 0U; m < M; ++m) {
                const std::int64_t f = ptr[gu * M + m];
                if (f >= static_cast<std::int64_t>(kJointDfaFaces)) {
                    throw std::invalid_argument(
                        "sample_defensive_mis_worlds_batch: shortlist_tile_faces values must be < "
                        "34"
                    );
                }
                if (f >= 0) {
                    mask |= (1ULL << static_cast<unsigned>(f));
                }
            }
            out_masks[gu] = mask;
        }
    }
}

struct DefensiveMisWorldsBatchWorker {
    const mahcu::State* roots = nullptr;
    const mahcu::RuleConfig* rules = nullptr;
    const float* b1_ptr = nullptr;
    const float* b2_ptr = nullptr;
    const std::uint8_t* gb_ptr = nullptr;
    const std::uint64_t* req_masks_ptr = nullptr;
    const std::uint64_t* root_seeds_ptr = nullptr;
    const int* root_order_ptr = nullptr;
    const std::uint8_t* w_true_ptr = nullptr;
    std::size_t w_true_width = 0U;
    std::size_t w_true_stride = 0U;
    std::uint8_t* out_worlds = nullptr;
    std::uint8_t* out_valid = nullptr;
    double* out_log_w_mis = nullptr;
    double* out_log_w_base = nullptr;
    std::uint8_t* out_branch_id = nullptr;
    std::uint8_t* out_in_e = nullptr;
    std::uint8_t* out_in_v = nullptr;
    double* out_p_e = nullptr;
    double* out_p_v = nullptr;
    std::int32_t* out_target_seat = nullptr;
    std::uint64_t* out_eff_g_mask = nullptr;
    double* out_lam = nullptr;
    double* out_w_true_log_w_base = nullptr;
    double* out_w_true_log_w_mis = nullptr;
    std::uint8_t* out_w_true_valid = nullptr;
    std::uint8_t* out_w_true_in_e = nullptr;
    std::uint8_t* out_w_true_in_v = nullptr;
    std::atomic<std::int64_t>* dead_end_total = nullptr;
    std::atomic<std::int64_t>* fallback_total = nullptr;
    std::atomic<std::int64_t>* raw_riichi_invalid_total = nullptr;
    int k_ordinary = 128;
    int k_marked_ron = 32;
    int k_marked_hv = 32;
    int K = 192;
    std::uint64_t seed = 0ULL;
    float b2_logit_bias = 0.0F;
    bool b2_is_nwm = false;
    double alpha_bag = 0.9785;
    double alpha_tenpai = 0.4271;
    std::array<double, kJointDfaFaces> beta_bag{};
    std::array<double, kJointDfaFaces> beta_tenpai{};
    bool use_a2_mixture = true;
    double scarcity_delta = 0.25;
    bool non_riichi_genbutsu = true;

    static bool relax_one_step_mis(
        hydra3::v8_joint_dfa::Joint3SeatSpec& spec,
        const bool (&is_rii)[kJointDfaOpps],
        const std::array<double, kJointDfaFaces> (&theta_bag)[kJointDfaOpps],
        std::int64_t& loc_fallback,
        bool& riichi_dropped
    ) noexcept {
        for (int pass = 0; pass < 2; ++pass) {
            const bool target_rii = (pass == 1);
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (spec.seats[su].tenpai_required && is_rii[s] == target_rii &&
                    spec.seats[su].genbutsu_mask != 0ULL) {
                    spec.seats[su].genbutsu_mask = 0ULL;
                    ++loc_fallback;
                    return true;
                }
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            const bool target_rii = (pass == 1);
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (spec.seats[su].tenpai_required && is_rii[s] == target_rii) {
                    spec.seats[su].tenpai_required = false;
                    spec.seats[su].use_tenpai_mixture = false;
                    spec.seats[su].genbutsu_mask = 0ULL;
                    spec.seats[su].theta = theta_bag[s];
                    ++loc_fallback;
                    if (target_rii) {
                        riichi_dropped = true;
                    }
                    return true;
                }
            }
        }
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (spec.seats[su].use_tenpai_mixture) {
                spec.seats[su].use_tenpai_mixture = false;
                spec.seats[su].tenpai_required = false;
                spec.seats[su].genbutsu_mask = 0ULL;
                spec.seats[su].theta = theta_bag[s];
                ++loc_fallback;
                return true;
            }
        }
        return false;
    }

    void run_root(
        int g,
        ThreadLocalDefensiveMisState& tls,
        const hydra3::v8_dfa::UnifiedTenpaiAutomaton& fast_dfa,
        const hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton& marked_aut,
        std::int64_t& loc_dead_ends,
        std::int64_t& loc_fallback,
        std::int64_t& loc_raw_riichi_invalid
    ) const {
        using hydra3::tpu_host::belief_detail::BeliefGameMeta;
        using hydra3::tpu_host::belief_detail::build_belief_game_meta;
        using hydra3::tpu_host::belief_detail::compute_non_riichi_tenpai_prob;
        using hydra3::tpu_host::belief_detail::hoist_belief_game_meta_caches;
        using hydra3::tpu_host::belief_detail::red_slot;
        using hydra3::v8_joint_dfa::DefensiveMisBatchSummary;
        using hydra3::v8_joint_dfa::DefensiveMisConfig;
        using hydra3::v8_joint_dfa::DefensiveMisSample;
        using hydra3::v8_joint_dfa::Joint3SeatSpec;

        const auto gu = static_cast<std::size_t>(g);
        const auto ku = static_cast<std::size_t>(K);
        const std::size_t gk0 = gu * ku;
        const double kNegInf = -std::numeric_limits<double>::infinity();

        out_p_e[gu] = 0.0;
        out_p_v[gu] = 0.0;
        out_eff_g_mask[gu] = 0ULL;
        out_lam[gu * 3U + 0U] = 0.0;
        out_lam[gu * 3U + 1U] = 0.0;
        out_lam[gu * 3U + 2U] = 0.0;
        if (w_true_ptr != nullptr) {
            out_w_true_log_w_base[gu] = 0.0;
            out_w_true_log_w_mis[gu] = 0.0;
            out_w_true_valid[gu] = 0U;
            out_w_true_in_e[gu] = 0U;
            out_w_true_in_v[gu] = 0U;
        }
        for (int k = 0; k < K; ++k) {
            const std::size_t gk = gk0 + static_cast<std::size_t>(k);
            out_valid[gk] = 0U;
            out_log_w_mis[gk] = kNegInf;
            out_log_w_base[gk] = kNegInf;
            out_branch_id[gk] = 0U;
            out_in_e[gk] = 0U;
            out_in_v[gk] = 0U;
        }

        const mahcu::State& root = roots[gu];
        const float* b1_g = (b1_ptr != nullptr) ? (b1_ptr + gu * 148U) : nullptr;
        const float* b2_g = (b2_ptr != nullptr) ? (b2_ptr + gu * 102U) : nullptr;
        const std::uint8_t* gb_g = (gb_ptr != nullptr) ? (gb_ptr + gu * 102U) : nullptr;

        BeliefGameMeta meta{};
        build_belief_game_meta(root, *rules, gb_g, nullptr, meta);
        hoist_belief_game_meta_caches(meta, b1_g, b2_g, b2_logit_bias, b2_is_nwm);

        std::array<std::uint8_t, kJointDfaFaces> supply34{};
        for (int f = 0; f < kJointDfaFaces; ++f) {
            const int rf = red_slot(f);
            const int cnt = meta.unseen_37[f] + ((rf >= 0) ? meta.unseen_37[rf] : 0);
            supply34[static_cast<std::size_t>(f)] =
                static_cast<std::uint8_t>(std::clamp(cnt, 0, 4));
        }

        // Public omote dora multipliers, exposed meld dora per opponent, and unseen red-5 mask.
        const int n_dora = mahcu::revealed_omote_dora_count(
            static_cast<int>(root.round.n_kan_doras),
            rules->enable_kan_dora
        );
        std::array<std::uint8_t, kJointDfaFaces> dora_mult34{};
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(root.round.dora_indicators[d]);
            if (di >= 0 && di < mahcu::kTileTypesWithRed) {
                const int df = mahcu::dora_of_indicator(mahcu::to_tile_type(di));
                ++dora_mult34[static_cast<std::size_t>(df)];
            }
        }
        const int hero = static_cast<int>(root.current_player) & 3;
        const bool use_red = rules->use_red_fives;
        std::uint8_t opp_d_meld[kJointDfaOpps] = {};
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const int op = (hero + 1 + s) & 3;
            const int op_mc =
                std::min<int>(static_cast<int>(root.players.meld_counts[op]), mahcu::kMaxMelds);
            int meld_dora = 0;
            for (int m = 0; m < op_mc; ++m) {
                const mahcu::u16 mw = root.players.melds[op][m];
                if (mahcu::meld_is_empty(mw)) {
                    continue;
                }
                const int tf = mahcu::meld_target_type(mw);
                if (mahcu::meld_is_chi(mw)) {
                    const int lo =
                        mahcu::clamp_int(tf - mahcu::chi_index(mahcu::meld_action(mw)), 0, 31);
                    meld_dora += static_cast<int>(dora_mult34[static_cast<std::size_t>(lo)]) +
                        static_cast<int>(dora_mult34[static_cast<std::size_t>(lo + 1)]) +
                        static_cast<int>(dora_mult34[static_cast<std::size_t>(lo + 2)]);
                } else if (tf >= 0 && tf < mahcu::kTileTypes) {
                    const int mult = mahcu::meld_is_kan(mw) ? 4 : 3;
                    meld_dora += mult * static_cast<int>(dora_mult34[static_cast<std::size_t>(tf)]);
                }
                if (use_red && mahcu::meld_contains_red(mw)) {
                    ++meld_dora;
                }
            }
            opp_d_meld[s] = static_cast<std::uint8_t>(std::clamp(meld_dora, 0, 255));
        }

        std::uint8_t red_unseen_mask3 = 0U;
        if (use_red) {
            for (int m = 0; m < 3; ++m) {
                if (meta.unseen_37[34 + m] > 0) {
                    red_unseen_mask3 = static_cast<std::uint8_t>(
                        red_unseen_mask3 | (1U << static_cast<unsigned>(m))
                    );
                }
            }
        }

        const std::uint64_t req_wait_mask =
            (req_masks_ptr != nullptr) ? (req_masks_ptr[gu] & kJointDfaMask34) : 0ULL;

        int rc_o[kJointDfaOpps] = {};
        bool is_rii[kJointDfaOpps] = {};
        double p_ten[kJointDfaOpps] = {};
        for (int s = 0; s < kJointDfaOpps; ++s) {
            int rc = meta.zone_sz[s];
            if (!hydra3::v8_dfa::detail::is_valid_rc_o(rc)) {
                rc = 13 - 3 * std::clamp(meta.opp_melds[s], 0, 4);
            }
            rc_o[s] = rc;
            is_rii[s] = (((meta.riichi_mask >> s) & 1) != 0);
            if (is_rii[s]) {
                p_ten[s] = 1.0;
            } else if (b2_is_nwm) {
                p_ten[s] = std::clamp(static_cast<double>(meta.p_b2_tenpai[s]), 0.0, 1.0);
            } else {
                const float pt = compute_non_riichi_tenpai_prob(
                    meta.opp_melds[s],
                    meta.opp_disc_cnt[s],
                    meta.p_b2_tenpai[s],
                    false
                );
                p_ten[s] = std::clamp(static_cast<double>(pt), 0.0, 1.0);
            }
        }

        // Public-only target_seat selection (tie-break lowest seat index).
        int target_seat = 0;
        double best_score = kNegInf;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            double score_s = p_ten[s];
            if (is_rii[s]) {
                score_s += 0.5;
            }
            if (b2_g != nullptr && req_wait_mask != 0ULL) {
                const float* b2_row = b2_g + static_cast<std::size_t>(s) * 34U;
                double sum_a = 0.0;
                std::uint64_t bits = req_wait_mask;
                while (bits != 0ULL) {
                    const int f = std::countr_zero(bits);
                    bits &= bits - 1ULL;
                    const float v = b2_row[f];
                    if (std::isfinite(v) && v > 0.0F) {
                        sum_a += static_cast<double>(v);
                    }
                }
                score_s += 0.25 * sum_a;
            }
            if (score_s > best_score) {
                best_score = score_s;
                target_seat = s;
            }
        }
        out_target_seat[gu] = static_cast<std::int32_t>(target_seat);

        // Gauge-invariant 34-face B1 log-odds matching sample_joint_dfa_worlds_batch.
        double base_theta[kJointDfaOpps][kJointDfaFaces] = {};
        if (b1_g != nullptr) {
            auto safe_b1 = [](float v) noexcept -> double {
                return std::isfinite(v) ? static_cast<double>(v) : 0.0;
            };
            for (int f = 0; f < kJointDfaFaces; ++f) {
                if (supply34[static_cast<std::size_t>(f)] == 0U) {
                    continue;
                }
                const int rf = red_slot(f);
                const double cb = static_cast<double>(meta.unseen_37[f]);
                const double cr = (rf >= 0) ? static_cast<double>(meta.unseen_37[rf]) : 0.0;
                const double tot = cb + cr;
                double p34[4] = {};
                for (int z = 0; z < 4; ++z) {
                    const float* b1_z = b1_g + static_cast<std::size_t>(z) * 37U;
                    double pf = safe_b1(b1_z[f]);
                    if (rf >= 0) {
                        pf = (tot > 0.0) ? ((cb * safe_b1(b1_z[f]) + cr * safe_b1(b1_z[rf])) / tot)
                                         : 0.25;
                    }
                    p34[z] = std::clamp(pf, 1.0e-6, 1.0);
                }
                for (int s = 0; s < kJointDfaOpps; ++s) {
                    base_theta[s][f] = std::clamp(std::log(p34[s] / p34[3]), -12.0, 12.0);
                }
            }
        }

        std::array<double, kJointDfaFaces> theta_bag[kJointDfaOpps]{};
        std::array<double, kJointDfaFaces> theta_ten[kJointDfaOpps]{};
        for (int s = 0; s < kJointDfaOpps; ++s) {
            for (int f = 0; f < kJointDfaFaces; ++f) {
                const auto fu = static_cast<std::size_t>(f);
                theta_bag[s][fu] = alpha_bag * base_theta[s][f] + beta_bag[fu];
                theta_ten[s][fu] = alpha_tenpai * base_theta[s][f] + beta_tenpai[fu];
            }
        }

        Joint3SeatSpec spec{};
        spec.supply = supply34;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            auto& seat = spec.seats[su];
            seat.rc_o = rc_o[s];
            seat.allow_chiitoi = (rc_o[s] == hydra3::v8_joint_dfa::kMaxConcealed);
            seat.allow_kokushi = (rc_o[s] == hydra3::v8_joint_dfa::kMaxConcealed);
            seat.mix_shared_theta = false;
            seat.mix_b0 = 0.0;
            seat.mix_b1 = 0.0;

            const std::uint64_t nr_gb =
                non_riichi_genbutsu ? (meta.genb[s] & kJointDfaMask34) : 0ULL;
            if (is_rii[s]) {
                seat.tenpai_required = true;
                seat.use_tenpai_mixture = false;
                seat.theta = theta_ten[s];
                seat.genbutsu_mask = meta.genb[s] & kJointDfaMask34;
            } else if (use_a2_mixture && p_ten[s] > 1.0e-4) {
                // Clamp non-Riichi p_ten strictly below 1 so the A2 bag+tenpai mixture keeps full
                // support over both bag and tenpai hands under one unified partition function.
                const double p_eff = std::min(p_ten[s], 1.0 - 1.0e-4);
                seat.tenpai_required = false;
                seat.use_tenpai_mixture = true;
                seat.mix_shared_theta = false;
                seat.theta = theta_bag[s];
                seat.theta_tenpai = theta_ten[s];
                seat.genbutsu_mask = nr_gb;

                // Calibrate (mix_b0, mix_b1) so conditional tenpai branch mass matches p_eff.
                auto& calib_ws = tls.mis_ws.joint_ws.seat(0);
                bool prep_ok =
                    calib_ws
                        .prepare_with_automata(fast_dfa, marked_aut, seat, supply34.data(), true);
                if ((!prep_ok || !calib_ws.mix_tenpai_valid()) && seat.genbutsu_mask != 0ULL) {
                    seat.genbutsu_mask = 0ULL;
                    ++loc_fallback;
                    prep_ok = calib_ws.prepare_with_automata(
                        fast_dfa,
                        marked_aut,
                        seat,
                        supply34.data(),
                        true
                    );
                }
                if (prep_ok && calib_ws.mix_bag_valid() && calib_ws.mix_tenpai_valid()) {
                    const double log_z_bag = calib_ws.mix_log_z_bag();
                    const double log_z_ten = calib_ws.mix_log_z_tenpai();
                    if (std::isfinite(log_z_bag) && std::isfinite(log_z_ten)) {
                        seat.mix_b0 = 0.0;
                        seat.mix_b1 = std::clamp(
                            std::log(p_eff / (1.0 - p_eff)) + (log_z_bag - log_z_ten),
                            -40.0,
                            40.0
                        );
                    } else {
                        seat.use_tenpai_mixture = false;
                        seat.tenpai_required = false;
                        seat.genbutsu_mask = 0ULL;
                        ++loc_fallback;
                    }
                } else {
                    seat.use_tenpai_mixture = false;
                    seat.tenpai_required = false;
                    seat.genbutsu_mask = 0ULL;
                    ++loc_fallback;
                }
            } else if (!use_a2_mixture && p_ten[s] >= 1.0 - 1.0e-4) {
                seat.tenpai_required = true;
                seat.use_tenpai_mixture = false;
                seat.theta = theta_ten[s];
                seat.genbutsu_mask = nr_gb;
            } else {
                seat.tenpai_required = false;
                seat.use_tenpai_mixture = false;
                seat.theta = theta_bag[s];
                seat.genbutsu_mask = 0ULL;
            }
        }

        DefensiveMisConfig cfg{};
        cfg.target_seat = target_seat;
        cfg.req_wait_mask = req_wait_mask;
        cfg.dora_mult34 = dora_mult34;
        cfg.d_meld = opp_d_meld[target_seat];
        cfg.red_unseen_mask3 = red_unseen_mask3;
        cfg.k_ordinary = k_ordinary;
        cfg.k_marked_ron = k_marked_ron;
        cfg.k_marked_hv = k_marked_hv;
        cfg.scarcity_delta = scarcity_delta;

        DefensiveMisBatchSummary summary{};
        auto try_sample = [&]() -> bool {
            std::uint64_t rng =
                (root_seeds_ptr != nullptr) ? root_seeds_ptr[gu] : derive_joint_root_seed(seed, g);
            return hydra3::v8_joint_dfa::sample_3seat_defensive_mis_batch(
                       fast_dfa,
                       marked_aut,
                       spec,
                       cfg,
                       tls.mis_ws,
                       rng,
                       tls.samples,
                       summary
                   ) &&
                summary.ok;
        };

        bool riichi_dropped = false;
        bool ok = try_sample();
        if (!ok) {
            bool relaxed_any = false;
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (!spec.seats[su].tenpai_required || spec.seats[su].genbutsu_mask == 0ULL) {
                    continue;
                }
                if (!tls.mis_ws.joint_ws.seat(0).prepare_with_automata(
                        fast_dfa,
                        marked_aut,
                        spec.seats[su],
                        spec.supply.data(),
                        true
                    )) {
                    spec.seats[su].genbutsu_mask = 0ULL;
                    ++loc_fallback;
                    relaxed_any = true;
                }
            }
            if (relaxed_any) {
                ok = try_sample();
            }
            for (int pass = 0; !ok && pass < 2; ++pass) {
                const bool target_rii = (pass == 1);
                relaxed_any = false;
                for (int s = 0; s < kJointDfaOpps; ++s) {
                    const auto su = static_cast<std::size_t>(s);
                    if (!spec.seats[su].tenpai_required || is_rii[s] != target_rii) {
                        continue;
                    }
                    if (!tls.mis_ws.joint_ws.seat(0).prepare_with_automata(
                            fast_dfa,
                            marked_aut,
                            spec.seats[su],
                            spec.supply.data(),
                            true
                        )) {
                        spec.seats[su].tenpai_required = false;
                        spec.seats[su].use_tenpai_mixture = false;
                        spec.seats[su].genbutsu_mask = 0ULL;
                        spec.seats[su].theta = theta_bag[s];
                        ++loc_fallback;
                        if (target_rii) {
                            riichi_dropped = true;
                        }
                        relaxed_any = true;
                    }
                }
                if (relaxed_any) {
                    ok = try_sample();
                }
            }
            while (!ok &&
                   relax_one_step_mis(spec, is_rii, theta_bag, loc_fallback, riichi_dropped)) {
                ok = try_sample();
            }
        }
        if (riichi_dropped) {
            ++loc_raw_riichi_invalid;
        }
        if (!ok) {
            loc_dead_ends += static_cast<std::int64_t>(K);
            return;
        }

        out_p_e[gu] = summary.p_e;
        out_p_v[gu] = summary.p_v;
        out_eff_g_mask[gu] = summary.eff_g_mask;
        out_lam[gu * 3U + 0U] = summary.lam[0];
        out_lam[gu * 3U + 1U] = summary.lam[1];
        out_lam[gu * 3U + 2U] = summary.lam[2];
        loc_dead_ends += static_cast<std::int64_t>(summary.dead_end_count);

        const int n_out = std::min(K, static_cast<int>(tls.samples.size()));
        for (int k = 0; k < n_out; ++k) {
            const DefensiveMisSample& samp = tls.samples[static_cast<std::size_t>(k)];
            const std::size_t gk = gk0 + static_cast<std::size_t>(k);
            out_branch_id[gk] = samp.branch_id;
            if (!samp.valid) {
                continue;
            }
            std::uint8_t* dst = out_worlds + gk * 148U;
            for (int s = 0; s < kJointDfaOpps; ++s) {
                std::memcpy(dst + static_cast<std::size_t>(s) * 37U, samp.hands37[s], 37U);
            }
            std::memcpy(dst + 3U * 37U, samp.wall37, 37U);
            out_valid[gk] = 1U;
            out_log_w_mis[gk] = samp.log_w_mis;
            out_log_w_base[gk] = samp.log_w_base;
            out_in_e[gk] = samp.in_e ? 1U : 0U;
            out_in_v[gk] = samp.in_v ? 1U : 0U;
        }

        if (w_true_ptr != nullptr) {
            std::array<std::array<std::uint8_t, kJointDfaFaces>, kJointDfaOpps> h_true_hands{};
            std::uint8_t red_cnt[kJointDfaOpps][3] = {};
            const bool has_red = (w_true_width == 37U);
            if (extract_w_true_34_and_red(
                    w_true_ptr + gu * w_true_stride,
                    w_true_width,
                    meta.unseen_37,
                    h_true_hands,
                    has_red ? red_cnt : nullptr
                )) {
                std::uint8_t h_opp34[kJointDfaOpps][kJointDfaFaces] = {};
                for (int s = 0; s < kJointDfaOpps; ++s) {
                    std::memcpy(
                        h_opp34[s],
                        h_true_hands[static_cast<std::size_t>(s)].data(),
                        static_cast<std::size_t>(kJointDfaFaces)
                    );
                }
                hydra3::v8_joint_dfa::DefensiveMisWorldEval eval_res{};
                if (hydra3::v8_joint_dfa::eval_3seat_defensive_mis_world(
                        fast_dfa,
                        marked_aut,
                        spec,
                        cfg,
                        summary,
                        h_opp34,
                        has_red ? red_cnt : nullptr,
                        tls.mis_ws,
                        eval_res
                    ) &&
                    eval_res.valid) {
                    out_w_true_log_w_base[gu] = eval_res.log_w_base;
                    out_w_true_log_w_mis[gu] = eval_res.log_w_mis;
                    out_w_true_valid[gu] = 1U;
                    out_w_true_in_e[gu] = eval_res.in_e ? 1U : 0U;
                    out_w_true_in_v[gu] = eval_res.in_v ? 1U : 0U;
                }
            }
        }
    }

    void operator()(int lo, int hi) const {
        ThreadLocalDefensiveMisState& tls = get_tls_defensive_mis_state();
        const auto& fast_dfa = hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
        const auto& marked_aut = hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        std::int64_t loc_dead_ends = 0;
        std::int64_t loc_fallback = 0;
        std::int64_t loc_raw_riichi_invalid = 0;
        for (int wi = lo; wi < hi; ++wi) {
            const int g = (root_order_ptr != nullptr) ? root_order_ptr[wi] : wi;
            run_root(
                g,
                tls,
                fast_dfa,
                marked_aut,
                loc_dead_ends,
                loc_fallback,
                loc_raw_riichi_invalid
            );
        }
        dead_end_total->fetch_add(loc_dead_ends, std::memory_order_relaxed);
        fallback_total->fetch_add(loc_fallback, std::memory_order_relaxed);
        raw_riichi_invalid_total->fetch_add(loc_raw_riichi_invalid, std::memory_order_relaxed);
    }
};

inline const std::uint64_t* parse_opt_root_seeds_u64(
    const nb::object& obj,
    std::size_t gu,
    const char* fn_name,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    if (hold.ndim() != 1U || hold.shape(0) != gu) {
        throw std::invalid_argument(std::string(fn_name) + ": root_seeds_u64 must have shape (G,)");
    }
    const auto dt = hold.dtype();
    const bool ok_u64 = (dt.lanes == 1U) && (dt.bits == 64U) &&
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt));
    if (!ok_u64) {
        throw std::invalid_argument(
            std::string(fn_name) + ": root_seeds_u64 must have scalar uint64 dtype"
        );
    }
    return (gu > 0U) ? static_cast<const std::uint64_t*>(hold.data()) : nullptr;
}

nb::dict sample_defensive_mis_worlds_batch_py(
    BeliefSearchPool& sp,
    const nb::object& state_bytes_list,
    const nb::object& b1_probs,
    const nb::object& b2_probs,
    const nb::object& shortlist_tile_faces,
    int k_ordinary,
    int k_marked_ron,
    int k_marked_hv,
    std::uint64_t seed,
    const nb::object& genbutsu_3x34,
    float b2_logit_bias,
    bool b2_is_nwm,
    double alpha_bag,
    double alpha_tenpai,
    const nb::object& beta_bag_34,
    const nb::object& beta_tenpai_34,
    bool use_a2_mixture,
    double scarcity_delta,
    bool non_riichi_genbutsu,
    const nb::object& w_true_u8,
    const nb::object& root_seeds_u64
) {
    const std::vector<mahcu::State> roots =
        parse_state_bytes_list(state_bytes_list, "sample_defensive_mis_worlds_batch");
    const int G = static_cast<int>(roots.size());
    const auto gu = static_cast<std::size_t>(G);

    if (k_ordinary < 1) {
        throw std::invalid_argument("sample_defensive_mis_worlds_batch: k_ordinary must be >= 1");
    }
    if (k_marked_ron < 0) {
        throw std::invalid_argument("sample_defensive_mis_worlds_batch: k_marked_ron must be >= 0");
    }
    if (k_marked_hv < 0) {
        throw std::invalid_argument("sample_defensive_mis_worlds_batch: k_marked_hv must be >= 0");
    }
    const std::int64_t k_tot64 = static_cast<std::int64_t>(k_ordinary) +
        static_cast<std::int64_t>(k_marked_ron) + static_cast<std::int64_t>(k_marked_hv);
    if (k_tot64 <= 0 || k_tot64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: total K out of valid range"
        );
    }
    const int K = static_cast<int>(k_tot64);
    if (!std::isfinite(scarcity_delta) || scarcity_delta <= 0.0 || scarcity_delta > 1.0) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: scarcity_delta must be in (0, 1]"
        );
    }
    if (!std::isfinite(b2_logit_bias) || !std::isfinite(alpha_bag) ||
        !std::isfinite(alpha_tenpai)) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: b2_logit_bias, alpha_bag, and alpha_tenpai must "
            "be finite"
        );
    }

    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2, h_gb, h_w_true, h_rseeds;
    const float* p_b1 = parse_opt_f32_flat(b1_probs, gu * 148U, "b1_probs", h_b1);
    const float* p_b2 = parse_opt_f32_flat(b2_probs, gu * 102U, "b2_probs", h_b2);
    const std::uint8_t* p_gb = parse_opt_u8_flat(genbutsu_3x34, gu * 102U, "genbutsu_3x34", h_gb);
    const std::uint64_t* p_root_seeds =
        parse_opt_root_seeds_u64(root_seeds_u64, gu, "sample_defensive_mis_worlds_batch", h_rseeds);
    const ParsedWTrueU8 parsed_w_true =
        parse_opt_w_true_u8(w_true_u8, G, "sample_defensive_mis_worlds_batch", h_w_true);
    if (parsed_w_true.present && parsed_w_true.width == 34U && k_marked_hv > 0) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: w_true_u8 must be 37-wide when k_marked_hv > 0"
        );
    }

    std::vector<std::uint64_t> req_masks;
    parse_opt_shortlist_masks(shortlist_tile_faces, G, req_masks);

    std::array<double, kJointDfaFaces> beta_bag{};
    std::array<double, kJointDfaFaces> beta_tenpai{};
    parse_opt_f64_34(beta_bag_34, "beta_bag_34", beta_bag);
    parse_opt_f64_34(beta_tenpai_34, "beta_tenpai_34", beta_tenpai);

    const auto ku = static_cast<std::size_t>(K);
    const std::size_t gk = gu * ku;
    auto worlds_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk * 148U));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto log_w_mis_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gk));
    auto log_w_base_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gk));
    auto branch_id_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto in_e_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto in_v_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto p_e_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto p_v_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto target_seat_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu));
    auto eff_g_mask_buf = std::make_unique<std::uint64_t[]>(std::max<std::size_t>(1U, gu));
    auto lam_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * 3U));
    std::unique_ptr<double[]> w_true_log_w_base_buf;
    std::unique_ptr<double[]> w_true_log_w_mis_buf;
    std::unique_ptr<std::uint8_t[]> w_true_valid_buf;
    std::unique_ptr<std::uint8_t[]> w_true_in_e_buf;
    std::unique_ptr<std::uint8_t[]> w_true_in_v_buf;
    if (parsed_w_true.present) {
        w_true_log_w_base_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
        w_true_log_w_mis_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
        w_true_valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
        w_true_in_e_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
        w_true_in_v_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
    }

    std::atomic<std::int64_t> dead_end_total{0};
    std::atomic<std::int64_t> fallback_total{0};
    std::atomic<std::int64_t> raw_riichi_invalid_total{0};

    if (G > 0) {
        std::vector<int> lpt_order;
        std::vector<std::uint8_t> lpt_key;
        if (G > 1 && sp.num_threads() > 1) {
            lpt_order.resize(gu);
            lpt_key.resize(gu);
            for (int g = 0; g < G; ++g) {
                const auto g_idx = static_cast<std::size_t>(g);
                lpt_order[g_idx] = g;
                const mahcu::State& st = roots[g_idx];
                const int hero = static_cast<int>(st.current_player) & 3;
                int n_rii = 0;
                for (int s = 0; s < kJointDfaOpps; ++s) {
                    const int op = (hero + 1 + s) & 3;
                    if (st.players.riichi[op] || st.players.riichi_declared[op]) {
                        ++n_rii;
                    }
                }
                const int has_req = ((req_masks[g_idx] & kJointDfaMask34) != 0ULL) ? 1 : 0;
                lpt_key[g_idx] = static_cast<std::uint8_t>((n_rii << 1) | has_req);
            }
            std::sort(lpt_order.begin(), lpt_order.end(), [&](int a, int b) noexcept {
                const std::uint8_t ka = lpt_key[static_cast<std::size_t>(a)];
                const std::uint8_t kb = lpt_key[static_cast<std::size_t>(b)];
                return (ka != kb) ? (ka > kb) : (a < b);
            });
        }

        DefensiveMisWorldsBatchWorker worker{};
        worker.roots = roots.data();
        worker.rules = &sp.rules();
        worker.b1_ptr = p_b1;
        worker.b2_ptr = p_b2;
        worker.gb_ptr = p_gb;
        worker.req_masks_ptr = req_masks.data();
        worker.root_seeds_ptr = p_root_seeds;
        worker.root_order_ptr = lpt_order.empty() ? nullptr : lpt_order.data();
        if (parsed_w_true.present) {
            worker.w_true_ptr = parsed_w_true.ptr;
            worker.w_true_width = parsed_w_true.width;
            worker.w_true_stride = parsed_w_true.stride;
            worker.out_w_true_log_w_base = w_true_log_w_base_buf.get();
            worker.out_w_true_log_w_mis = w_true_log_w_mis_buf.get();
            worker.out_w_true_valid = w_true_valid_buf.get();
            worker.out_w_true_in_e = w_true_in_e_buf.get();
            worker.out_w_true_in_v = w_true_in_v_buf.get();
        }
        worker.out_worlds = worlds_buf.get();
        worker.out_valid = valid_buf.get();
        worker.out_log_w_mis = log_w_mis_buf.get();
        worker.out_log_w_base = log_w_base_buf.get();
        worker.out_branch_id = branch_id_buf.get();
        worker.out_in_e = in_e_buf.get();
        worker.out_in_v = in_v_buf.get();
        worker.out_p_e = p_e_buf.get();
        worker.out_p_v = p_v_buf.get();
        worker.out_target_seat = target_seat_buf.get();
        worker.out_eff_g_mask = eff_g_mask_buf.get();
        worker.out_lam = lam_buf.get();
        worker.dead_end_total = &dead_end_total;
        worker.fallback_total = &fallback_total;
        worker.raw_riichi_invalid_total = &raw_riichi_invalid_total;
        worker.k_ordinary = k_ordinary;
        worker.k_marked_ron = k_marked_ron;
        worker.k_marked_hv = k_marked_hv;
        worker.K = K;
        worker.seed = seed;
        worker.b2_logit_bias = b2_logit_bias;
        worker.b2_is_nwm = b2_is_nwm;
        worker.alpha_bag = alpha_bag;
        worker.alpha_tenpai = alpha_tenpai;
        worker.beta_bag = beta_bag;
        worker.beta_tenpai = beta_tenpai;
        worker.use_a2_mixture = use_a2_mixture;
        worker.scarcity_delta = scarcity_delta;
        worker.non_riichi_genbutsu = non_riichi_genbutsu;

        nb::gil_scoped_release release;
        (void)hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        (void)hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness::global();
        if (sp.num_threads() <= 1 || G <= 1) {
            worker(0, G);
        } else {
            sp.pool().parallel_for_dynamic(G, 1, worker);
        }
    }

    nb::dict out;
    out["worlds_4x37"] = wrap_owned_nd(worlds_buf, {gu, ku, 4U, 37U});
    out["world_valid"] = wrap_owned_nd(valid_buf, {gu, ku});
    out["log_w_mis_f64"] = wrap_owned_nd(log_w_mis_buf, {gu, ku});
    out["log_w_base_f64"] = wrap_owned_nd(log_w_base_buf, {gu, ku});
    out["branch_id_u8"] = wrap_owned_nd(branch_id_buf, {gu, ku});
    out["in_e_u8"] = wrap_owned_nd(in_e_buf, {gu, ku});
    out["in_v_u8"] = wrap_owned_nd(in_v_buf, {gu, ku});
    out["p_e_f64"] = wrap_owned_nd(p_e_buf, {gu});
    out["p_v_f64"] = wrap_owned_nd(p_v_buf, {gu});
    out["target_seat_i32"] = wrap_owned_nd(target_seat_buf, {gu});
    out["eff_g_mask_u64"] = wrap_owned_nd(eff_g_mask_buf, {gu});
    out["lam_f64"] = wrap_owned_nd(lam_buf, {gu, 3U});
    if (parsed_w_true.present) {
        out["w_true_log_w_base_f64"] = wrap_owned_nd(w_true_log_w_base_buf, {gu});
        out["w_true_log_w_mis_f64"] = wrap_owned_nd(w_true_log_w_mis_buf, {gu});
        out["w_true_valid_u8"] = wrap_owned_nd(w_true_valid_buf, {gu});
        out["w_true_in_e_u8"] = wrap_owned_nd(w_true_in_e_buf, {gu});
        out["w_true_in_v_u8"] = wrap_owned_nd(w_true_in_v_buf, {gu});
    }
    out["dead_end_count"] = nb::int_(dead_end_total.load(std::memory_order_relaxed));
    out["fallback_count"] = nb::int_(fallback_total.load(std::memory_order_relaxed));
    out["raw_riichi_invalid"] = nb::int_(raw_riichi_invalid_total.load(std::memory_order_relaxed));
    return out;
}

struct MarkedWait4CellBatchWorker {
    const std::uint8_t* supply_ptr = nullptr;
    const std::int32_t* rc_o_ptr = nullptr;
    const double* theta_ptr = nullptr;
    const std::uint64_t* genbutsu_ptr = nullptr;
    const std::int32_t* face_f_ptr = nullptr;
    const std::int32_t* face_g_ptr = nullptr;
    double* out_probs_4 = nullptr;
    std::uint8_t* out_valid = nullptr;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;
    bool include_copy_mult = true;

    void operator()(int lo, int hi) const {
        auto& ws = get_tls_marked_wait_ws();
        const auto& aut = hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        std::array<double, kJointDfaFaces> theta{};
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            double* p4 = out_probs_4 + gu * 4U;
            p4[0] = 0.0;
            p4[1] = 0.0;
            p4[2] = 0.0;
            p4[3] = 0.0;
            out_valid[gu] = 0U;

            std::memcpy(
                theta.data(),
                theta_ptr + gu * static_cast<std::size_t>(kJointDfaFaces),
                static_cast<std::size_t>(kJointDfaFaces) * sizeof(double)
            );
            const std::uint64_t gm =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gu] & kJointDfaMask34) : 0ULL;

            hydra3::v8_joint_dfa::TwoActionFourCellResult res{};
            if (!ws.compute_two_action_4cell(
                    aut,
                    rc_o_ptr[gu],
                    supply_ptr + gu * static_cast<std::size_t>(kJointDfaFaces),
                    theta,
                    gm,
                    face_f_ptr[gu],
                    face_g_ptr[gu],
                    res,
                    allow_chiitoi,
                    allow_kokushi,
                    include_copy_mult
                ) ||
                !res.valid) {
                continue;
            }
            p4[0] = res.p_fn_gn;
            p4[1] = res.p_fp_gn;
            p4[2] = res.p_fn_gp;
            p4[3] = res.p_fp_gp;
            out_valid[gu] = 1U;
        }
    }
};

nb::dict marked_wait_4cell_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> supply_u8,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> rc_o_i32,
    nb::ndarray<const double, nb::shape<-1, 34>, nb::c_contig, nb::device::cpu> theta_f64,
    const nb::object& genbutsu_u64,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> face_f_i32,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> face_g_i32,
    bool allow_chiitoi,
    bool allow_kokushi,
    bool include_copy_mult,
    int num_threads
) {
    const int G = static_cast<int>(supply_u8.shape(0));
    if (static_cast<int>(rc_o_i32.shape(0)) != G) {
        throw std::invalid_argument("marked_wait_4cell_batch: rc_o_i32 length must equal G");
    }
    if (static_cast<int>(theta_f64.shape(0)) != G) {
        throw std::invalid_argument(
            "marked_wait_4cell_batch: theta_f64 first dimension must equal G"
        );
    }
    if (static_cast<int>(face_f_i32.shape(0)) != G) {
        throw std::invalid_argument("marked_wait_4cell_batch: face_f_i32 length must equal G");
    }
    if (static_cast<int>(face_g_i32.shape(0)) != G) {
        throw std::invalid_argument("marked_wait_4cell_batch: face_g_i32 length must equal G");
    }

    nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> gb_arr;
    const std::uint64_t* gb_ptr = nullptr;
    if (!genbutsu_u64.is_none()) {
        gb_arr = nb::cast<
            nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
            genbutsu_u64
        );
        if (static_cast<int>(gb_arr.shape(0)) != G) {
            throw std::invalid_argument(
                "marked_wait_4cell_batch: genbutsu_u64 length must equal G"
            );
        }
        gb_ptr = gb_arr.data();
    }

    const int eff_threads = resolve_joint_num_threads(num_threads, G, "marked_wait_4cell_batch");

    const auto gu = static_cast<std::size_t>(G);
    auto probs_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * 4U));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));

    if (G > 0) {
        MarkedWait4CellBatchWorker worker{};
        worker.supply_ptr = supply_u8.data();
        worker.rc_o_ptr = rc_o_i32.data();
        worker.theta_ptr = theta_f64.data();
        worker.genbutsu_ptr = gb_ptr;
        worker.face_f_ptr = face_f_i32.data();
        worker.face_g_ptr = face_g_i32.data();
        worker.out_probs_4 = probs_buf.get();
        worker.out_valid = valid_buf.get();
        worker.allow_chiitoi = allow_chiitoi;
        worker.allow_kokushi = allow_kokushi;
        worker.include_copy_mult = include_copy_mult;

        nb::gil_scoped_release release;
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        if (eff_threads <= 1) {
            worker(0, G);
        } else {
            JointDfaPoolLease lease(eff_threads);
            const int chunk = std::max(1, std::min(16, G / (eff_threads * 4)));
            lease.pool->parallel_for_dynamic(G, chunk, worker);
        }
    }

    nb::dict out;
    out["probs_4"] = wrap_owned_nd(probs_buf, {gu, 4U});
    out["valid_u8"] = wrap_owned_nd(valid_buf, {gu});
    return out;
}

struct BernoulliEpBatchOutputs {
    double* delta_lw = nullptr;
    double* lam_eff = nullptr;
    double* kl_div = nullptr;
    double* ess_ratio = nullptr;
    std::uint8_t* tr_active = nullptr;
    std::uint8_t* converged = nullptr;
};

template <typename PhiT>
void run_bernoulli_ep_batch_typed(
    const hydra3::v8_bep::BernoulliEpBatchView<PhiT>& base_view,
    const hydra3::v8_bep::BernoulliEpConfig& cfg,
    int pool_threads,
    const BernoulliEpBatchOutputs& out_ptrs
) {
    const int G = base_view.n_roots;
    const int K = base_view.k_worlds;
    if (G <= 0 || K <= 0) {
        return;
    }
    const auto gu = static_cast<std::size_t>(G);
    const auto mu = static_cast<std::size_t>(base_view.m_stride);
    std::vector<hydra3::v8_bep::BernoulliEpOneResult> results(gu);

    hydra3::v8_bep::BernoulliEpBatchView<PhiT> view = base_view;
    view.delta_lw = out_ptrs.delta_lw;
    view.p_tilde = nullptr;
    view.results = results.data();

    auto worker = [&](int lo, int hi) noexcept {
        (void)hydra3::v8_bep::solve_bernoulli_ep_batch(view, cfg, lo, hi);
        for (int g = lo; g < hi; ++g) {
            const auto g_idx = static_cast<std::size_t>(g);
            const auto& r = results[g_idx];
            if (mu > 0U) {
                double* lam_dst = out_ptrs.lam_eff + g_idx * mu;
                for (std::size_t d = 0U; d < mu; ++d) {
                    lam_dst[d] = r.lam_eff[d];
                }
            }
            out_ptrs.kl_div[g_idx] = r.kl_div;
            out_ptrs.ess_ratio[g_idx] = r.ess_ratio;
            out_ptrs.tr_active[g_idx] = r.trust_region_active ? 1U : 0U;
            out_ptrs.converged[g_idx] = r.converged ? 1U : 0U;
        }
    };

    nb::gil_scoped_release release;
    if (G >= 16 && pool_threads > 1) {
        JointDfaPoolLease lease(pool_threads);
        const int eff_threads = std::min(pool_threads, G);
        const std::size_t raw_chunk = gu / (static_cast<std::size_t>(eff_threads) * 4U);
        const int chunk = static_cast<int>(std::clamp<std::size_t>(raw_chunk, 1U, 4U));
        lease.pool->parallel_for_dynamic(G, chunk, worker);
    } else {
        worker(0, G);
    }
}

nb::dict bernoulli_ep_batch_py(
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> p_prior_f64,
    nb::ndarray<nb::ro, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> phi_u8_or_f64,
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> q_target_f64,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> m_per_root_i32,
    double tau_scalar,
    double eta_ess,
    int max_iter,
    double tol,
    int num_threads
) {
    static_assert(std::same_as<int, std::int32_t>, "int must match int32_t");
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t gu = p_prior_f64.shape(0);
    const std::size_t ku = p_prior_f64.shape(1);
    const std::size_t mu = phi_u8_or_f64.shape(1);
    if (gu > kMaxInt || ku > kMaxInt || mu > kMaxInt) {
        throw std::invalid_argument("bernoulli_ep_batch: tensor dimension exceeds int range");
    }
    if (phi_u8_or_f64.shape(0) != gu || phi_u8_or_f64.shape(2) != ku) {
        throw std::invalid_argument(
            "bernoulli_ep_batch: phi_u8_or_f64 must have shape (G, M_stride, K)"
        );
    }
    if (mu > static_cast<std::size_t>(hydra3::v8_bep::kMaxConstraints)) {
        throw std::invalid_argument("bernoulli_ep_batch: M_stride must satisfy 0 <= M_stride <= 8");
    }
    const int G = static_cast<int>(gu);
    const int K = static_cast<int>(ku);
    const int M_stride = static_cast<int>(mu);
    if (q_target_f64.shape(0) != gu || q_target_f64.shape(1) != mu) {
        throw std::invalid_argument(
            "bernoulli_ep_batch: q_target_f64 must have shape (G, M_stride)"
        );
    }
    if (m_per_root_i32.shape(0) != gu) {
        throw std::invalid_argument("bernoulli_ep_batch: m_per_root_i32 length must equal G");
    }
    if (!std::isfinite(tau_scalar) || tau_scalar <= 0.0) {
        throw std::invalid_argument("bernoulli_ep_batch: tau_scalar must be finite and > 0");
    }
    if (std::isnan(eta_ess) || eta_ess < 0.0) {
        throw std::invalid_argument("bernoulli_ep_batch: eta_ess must be >= 0 or +inf");
    }
    if (max_iter < 1) {
        throw std::invalid_argument("bernoulli_ep_batch: max_iter must be >= 1");
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument("bernoulli_ep_batch: tol must be finite and > 0");
    }
    if (num_threads < 0) {
        throw std::invalid_argument("bernoulli_ep_batch: num_threads must be >= 0");
    }

    static_assert(sizeof(bool) == 1U, "bool must be 1 byte");
    const auto phi_dt = phi_u8_or_f64.dtype();
    const bool phi_scalar_lane = (phi_dt.lanes == 1U);
    const bool phi_is_u8 = phi_scalar_lane && (phi_dt.bits == 8U) &&
        (phi_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         phi_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    const bool phi_is_f64 = phi_scalar_lane && (phi_dt.bits == 64U) &&
        (phi_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float));
    if (!phi_is_u8 && !phi_is_f64) {
        throw std::invalid_argument(
            "bernoulli_ep_batch: phi_u8_or_f64 must have scalar uint8, bool, or float64 dtype"
        );
    }

    const int* m_ptr = m_per_root_i32.data();
    for (int g = 0; g < G; ++g) {
        if (m_ptr[g] < 0 || m_ptr[g] > M_stride) {
            throw std::invalid_argument(
                "bernoulli_ep_batch: m_per_root_i32 entries must satisfy 0 <= m <= M_stride"
            );
        }
    }

    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = (hw_raw > 0U)
        ? static_cast<int>(
              std::min<unsigned>(hw_raw, static_cast<unsigned>(std::numeric_limits<int>::max()))
          )
        : 1;
    const int pool_threads =
        (num_threads == 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);

    auto delta_lw_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * ku));
    auto lam_eff_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * mu));
    auto kl_div_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto ess_ratio_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto tr_active_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
    auto converged_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));

    const BernoulliEpBatchOutputs out_ptrs{
        delta_lw_buf.get(),
        lam_eff_buf.get(),
        kl_div_buf.get(),
        ess_ratio_buf.get(),
        tr_active_buf.get(),
        converged_buf.get(),
    };
    const hydra3::v8_bep::BernoulliEpConfig cfg{eta_ess, max_iter, tol};

    if (phi_is_u8) {
        hydra3::v8_bep::BernoulliEpBatchView<std::uint8_t> view{};
        view.p_prior = p_prior_f64.data();
        view.phi =
            (M_stride > 0) ? static_cast<const std::uint8_t*>(phi_u8_or_f64.data()) : nullptr;
        view.q_target = (M_stride > 0) ? q_target_f64.data() : nullptr;
        view.tau = nullptr;
        view.m_per_root = m_ptr;
        view.n_roots = G;
        view.k_worlds = K;
        view.m_stride = M_stride;
        view.tau_scalar = tau_scalar;
        view.tau_per_root = false;
        run_bernoulli_ep_batch_typed(view, cfg, pool_threads, out_ptrs);
    } else {
        hydra3::v8_bep::BernoulliEpBatchView<double> view{};
        view.p_prior = p_prior_f64.data();
        view.phi = (M_stride > 0) ? static_cast<const double*>(phi_u8_or_f64.data()) : nullptr;
        view.q_target = (M_stride > 0) ? q_target_f64.data() : nullptr;
        view.tau = nullptr;
        view.m_per_root = m_ptr;
        view.n_roots = G;
        view.k_worlds = K;
        view.m_stride = M_stride;
        view.tau_scalar = tau_scalar;
        view.tau_per_root = false;
        run_bernoulli_ep_batch_typed(view, cfg, pool_threads, out_ptrs);
    }

    nb::dict out;
    out["delta_lw_f64"] = wrap_owned_nd(delta_lw_buf, {gu, ku});
    out["lam_eff_f64"] = wrap_owned_nd(lam_eff_buf, {gu, mu});
    out["kl_div_f64"] = wrap_owned_nd(kl_div_buf, {gu});
    out["ess_ratio_f64"] = wrap_owned_nd(ess_ratio_buf, {gu});
    out["tr_active_u8"] = wrap_owned_nd(tr_active_buf, {gu});
    out["converged_u8"] = wrap_owned_nd(converged_buf, {gu});
    return out;
}

using RankCubeMaskNd = nb::ndarray<nb::ro, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;

inline const std::uint8_t* parse_rank_cube_mask(
    const std::optional<RankCubeMaskNd>& mask_opt,
    std::size_t gu,
    std::size_t ku,
    const char* arg_name
) {
    if (!mask_opt.has_value()) {
        return nullptr;
    }
    const RankCubeMaskNd& arr = *mask_opt;
    if (arr.shape(0) != gu || arr.shape(1) != ku) {
        throw std::invalid_argument(
            std::string("rank_cube_compress_batch: ") + arg_name + " must have shape (G, K)"
        );
    }
    static_assert(sizeof(bool) == 1U, "bool must be 1 byte");
    const auto dt = arr.dtype();
    const bool ok_u8_or_bool = (dt.lanes == 1U) && (dt.bits == 8U) &&
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    if (!ok_u8_or_bool) {
        throw std::invalid_argument(
            std::string("rank_cube_compress_batch: ") + arg_name +
            " must have scalar uint8 or bool dtype"
        );
    }
    return (gu > 0U && ku > 0U) ? static_cast<const std::uint8_t*>(arr.data()) : nullptr;
}

nb::dict rank_cube_compress_batch_py(
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> p_in_f64,
    nb::ndarray<const double, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> phi_in_f64,
    const std::optional<RankCubeMaskNd>& valid_mask_opt,
    const std::optional<RankCubeMaskNd>& rare_mask_opt,
    std::int32_t k_target,
    bool rank_cap_mode,
    std::int32_t prefix_k,
    double tol,
    std::uint64_t seed,
    std::int32_t num_threads,
    const nb::object& root_seeds_u64
) {
    static_assert(std::same_as<int, std::int32_t>, "int must match int32_t");
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t gu = p_in_f64.shape(0);
    const std::size_t ku = p_in_f64.shape(1);
    const std::size_t du = phi_in_f64.shape(2);
    if (gu > kMaxInt) {
        throw std::invalid_argument("rank_cube_compress_batch: G exceeds int32 range");
    }
    if (phi_in_f64.shape(0) != gu || phi_in_f64.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_compress_batch: phi_in_f64 must have shape (G, K, D)"
        );
    }
    if (ku > static_cast<std::size_t>(hydra3::tpu::v8::kMaxRankCubeWorlds)) {
        throw std::invalid_argument("rank_cube_compress_batch: K must satisfy 0 <= K <= 256");
    }
    if (du > static_cast<std::size_t>(hydra3::tpu::v8::kMaxRankCubeFeatures)) {
        throw std::invalid_argument("rank_cube_compress_batch: D must satisfy 0 <= D <= 31");
    }
    if (k_target < 1 || k_target > hydra3::tpu::v8::kMaxRankCubeTarget) {
        throw std::invalid_argument(
            "rank_cube_compress_batch: k_target must satisfy 1 <= k_target <= 128"
        );
    }
    if (prefix_k < 1) {
        throw std::invalid_argument("rank_cube_compress_batch: prefix_k must be >= 1");
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument("rank_cube_compress_batch: tol must be finite and > 0");
    }
    if (num_threads < 0) {
        throw std::invalid_argument("rank_cube_compress_batch: num_threads must be >= 0");
    }

    const std::uint8_t* valid_ptr = parse_rank_cube_mask(valid_mask_opt, gu, ku, "valid_mask");
    const std::uint8_t* rare_ptr = parse_rank_cube_mask(rare_mask_opt, gu, ku, "rare_mask");
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_rseeds;
    const std::uint64_t* root_seeds_ptr =
        parse_opt_root_seeds_u64(root_seeds_u64, gu, "rank_cube_compress_batch", h_rseeds);

    const std::int32_t G = static_cast<std::int32_t>(gu);
    const std::int32_t K = static_cast<std::int32_t>(ku);
    const std::int32_t D = static_cast<std::int32_t>(du);
    const auto ktu = static_cast<std::size_t>(k_target);

    auto out_idx_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu * ktu));
    auto out_w_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * ktu));
    auto out_err_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto out_rank_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu));

    if (G > 0 && K > 0) {
        hydra3::tpu::v8::RankCubeBatchView view{};
        view.p_in = p_in_f64.data();
        view.phi_in = (D > 0) ? phi_in_f64.data() : nullptr;
        view.valid_mask = valid_ptr;
        view.rare_mask = rare_ptr;
        view.G = G;
        view.K = K;
        view.D = D;
        view.k_target = k_target;
        view.prefix_k = prefix_k;
        view.rank_cap_mode = rank_cap_mode;
        view.tol = tol;
        view.seed = seed;
        view.out_idx = out_idx_buf.get();
        view.out_effective_rank = out_rank_buf.get();
        view.out_w = out_w_buf.get();
        view.out_max_moment_err = out_err_buf.get();
        view.root_seeds = root_seeds_ptr;

        const unsigned hw_raw = std::thread::hardware_concurrency();
        const int hw_cap = (hw_raw > 0U)
            ? static_cast<int>(
                  std::min<unsigned>(hw_raw, static_cast<unsigned>(std::numeric_limits<int>::max()))
              )
            : 1;
        const int pool_threads =
            (num_threads == 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);
        const int eff_threads = std::min(pool_threads, static_cast<int>(G));

        nb::gil_scoped_release release;
        if (eff_threads <= 1 || G < 8) {
            hydra3::tpu::v8::compress_rank_cube_slice(view, 0, G);
        } else {
            JointDfaPoolLease lease(pool_threads);
            const std::size_t raw_chunk = gu / (static_cast<std::size_t>(eff_threads) * 4U);
            const int chunk = static_cast<int>(std::clamp<std::size_t>(raw_chunk, 1U, 4U));
            lease.pool->parallel_for_dynamic(G, chunk, [&view](int lo, int hi) noexcept {
                hydra3::tpu::v8::compress_rank_cube_slice(view, lo, hi);
            });
        }
    }

    nb::dict out;
    out["indices"] = wrap_owned_nd(out_idx_buf, {gu, ktu});
    out["weights"] = wrap_owned_nd(out_w_buf, {gu, ktu});
    out["max_moment_err"] = wrap_owned_nd(out_err_buf, {gu});
    out["effective_rank"] = wrap_owned_nd(out_rank_buf, {gu});
    return out;
}

inline const std::uint8_t* parse_rank_cube_u8_or_bool_1d_opt(
    const nb::object& obj,
    std::size_t expected_len,
    const char* fn_name,
    const char* arg_name,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    if (hold.ndim() != 1U || hold.shape(0) != expected_len) {
        throw std::invalid_argument(
            std::string(fn_name) + ": " + arg_name + " must have 1D shape matching batch length"
        );
    }
    const auto dt = hold.dtype();
    const bool ok_u8_or_bool = (dt.lanes == 1U) && (dt.bits == 8U) &&
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    if (!ok_u8_or_bool) {
        throw std::invalid_argument(
            std::string(fn_name) + ": " + arg_name + " must have scalar uint8 or bool dtype"
        );
    }
    return (expected_len > 0U) ? static_cast<const std::uint8_t*>(hold.data()) : nullptr;
}

inline const std::uint8_t* require_rank_cube_u8_or_bool_2d(
    const RankCubeMaskNd& arr,
    std::size_t d0,
    std::size_t d1,
    const char* fn_name,
    const char* arg_name
) {
    if (arr.shape(0) != d0 || arr.shape(1) != d1) {
        throw std::invalid_argument(std::string(fn_name) + ": " + arg_name + " shape mismatch");
    }
    const auto dt = arr.dtype();
    const bool ok_u8_or_bool = (dt.lanes == 1U) && (dt.bits == 8U) &&
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    if (!ok_u8_or_bool) {
        throw std::invalid_argument(
            std::string(fn_name) + ": " + arg_name + " must have scalar uint8 or bool dtype"
        );
    }
    return (d0 > 0U && d1 > 0U) ? static_cast<const std::uint8_t*>(arr.data()) : nullptr;
}

nb::dict rank_cube_action_diff_stage0_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu> w_raw,
    RankCubeMaskNd wv_raw,
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> lw_final,
    nb::ndarray<const std::uint32_t, nb::shape<-1, -1, 3, 4>, nb::c_contig, nb::device::cpu>
        phys_u32,
    nb::ndarray<const std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu> tok_h,
    nb::ndarray<const std::int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> sl_faces,
    nb::ndarray<nb::ro, nb::shape<4>, nb::c_contig, nb::device::cpu> payoff,
    std::int32_t k0,
    std::int32_t k1,
    std::uint64_t seed,
    const nb::object& has_non_discard,
    const nb::object& root_uids,
    double temp,
    double tol,
    std::int32_t prefix_k,
    bool rank_cap_mode,
    bool stage0_only,
    bool return_idx,
    std::int32_t num_threads
) {
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t gu = w_raw.shape(0);
    const std::size_t ku = w_raw.shape(1);
    const std::size_t mu = sl_faces.shape(1);
    if (gu > kMaxInt || mu > kMaxInt) {
        throw std::invalid_argument("rank_cube_action_diff_stage0_batch: G or M_sl exceeds int32");
    }
    if (ku > static_cast<std::size_t>(hydra3::tpu::v8::kMaxRankCubeWorlds)) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: K_prop must satisfy 0 <= K_prop <= 256"
        );
    }
    if (lw_final.shape(0) != gu || lw_final.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: lw_final must have shape (G, K_prop)"
        );
    }
    if (phys_u32.shape(0) != gu || phys_u32.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: phys_u32 must have shape (G, K_prop, 3, 4)"
        );
    }
    if (tok_h.shape(0) != gu) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: tok_h must have shape (G, 39, 128)"
        );
    }
    if (sl_faces.shape(0) != gu) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: sl_faces must have shape (G, M_sl)"
        );
    }
    if (k0 < 1 || k0 > hydra3::tpu::v8::kMaxRankCubeTarget) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: k0 must satisfy 1 <= k0 <= 128"
        );
    }
    if (k1 < 0 || k1 > hydra3::tpu::v8::kMaxRankCubeTarget) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: k1 must satisfy 0 <= k1 <= 128"
        );
    }
    if (!std::isfinite(temp)) {
        throw std::invalid_argument("rank_cube_action_diff_stage0_batch: temp must be finite");
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: tol must be finite and > 0"
        );
    }
    if (prefix_k < 1) {
        throw std::invalid_argument("rank_cube_action_diff_stage0_batch: prefix_k must be >= 1");
    }
    if (num_threads < 0) {
        throw std::invalid_argument("rank_cube_action_diff_stage0_batch: num_threads must be >= 0");
    }

    const std::uint8_t* wv_ptr = require_rank_cube_u8_or_bool_2d(
        wv_raw,
        gu,
        ku,
        "rank_cube_action_diff_stage0_batch",
        "wv_raw"
    );
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_hnd;
    const std::uint8_t* hnd_ptr = parse_rank_cube_u8_or_bool_1d_opt(
        has_non_discard,
        gu,
        "rank_cube_action_diff_stage0_batch",
        "has_non_discard",
        h_hnd
    );
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_ruids;
    const std::uint64_t* ruids_ptr =
        parse_opt_root_seeds_u64(root_uids, gu, "rank_cube_action_diff_stage0_batch", h_ruids);

    hydra3::tpu::v8::RankCubeStage0Config cfg{};
    cfg.temp = temp;
    cfg.tol = tol;
    const auto pdt = payoff.dtype();
    if (pdt.lanes == 1U && pdt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) &&
        pdt.bits == 32U) {
        const auto* pf = static_cast<const float*>(payoff.data());
        for (int i = 0; i < 4; ++i) {
            cfg.payoff[i] = static_cast<double>(pf[i]);
        }
    } else if (
        pdt.lanes == 1U && pdt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) &&
        pdt.bits == 64U
    ) {
        const auto* pd = static_cast<const double*>(payoff.data());
        for (int i = 0; i < 4; ++i) {
            cfg.payoff[i] = pd[i];
        }
    } else {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: payoff must have float32 or float64 dtype"
        );
    }
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(cfg.payoff[i])) {
            throw std::invalid_argument(
                "rank_cube_action_diff_stage0_batch: payoff entries must be finite"
            );
        }
    }
    cfg.k0 = k0;
    cfg.k1 = k1;
    cfg.prefix_k = prefix_k;
    cfg.seed = seed;
    cfg.rank_cap_mode = rank_cap_mode;
    cfg.stage0_only = stage0_only;

    const auto tot_u = static_cast<std::size_t>(k0) + static_cast<std::size_t>(k1);
    auto worlds_buf =
        std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu * tot_u * 148U));
    auto wv_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu * tot_u));
    auto weights_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * tot_u));
    auto p_norm_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * ku));
    auto ctrl_all_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * ku * mu));
    auto ess_frac_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto ess_slot0_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto ess_hid0_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    std::unique_ptr<std::int32_t[]> idx_buf;
    if (return_idx) {
        idx_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu * tot_u));
    }

    if (gu > 0U) {
        hydra3::tpu::v8::RankCubeStage0Inputs in{};
        in.w_raw = (ku > 0U) ? w_raw.data() : nullptr;
        in.wv_raw = wv_ptr;
        in.lw_final = (ku > 0U) ? lw_final.data() : nullptr;
        in.phys_u32 = (ku > 0U) ? phys_u32.data() : nullptr;
        in.tok_h = tok_h.data();
        in.sl_faces = (mu > 0U) ? sl_faces.data() : nullptr;
        in.has_non_discard = hnd_ptr;
        in.root_uids = ruids_ptr;
        in.G = static_cast<std::int32_t>(gu);
        in.K_prop = static_cast<std::int32_t>(ku);
        in.M_sl = static_cast<std::int32_t>(mu);

        hydra3::tpu::v8::RankCubeStage0Outputs out{};
        out.worlds_out = worlds_buf.get();
        out.wv_out = wv_buf.get();
        out.weights_out = weights_buf.get();
        out.p_norm_out = (ku > 0U) ? p_norm_buf.get() : nullptr;
        out.ctrl_all_out = (ku > 0U && mu > 0U) ? ctrl_all_buf.get() : nullptr;
        out.ess_frac_out = ess_frac_buf.get();
        out.ess_slot0_out = ess_slot0_buf.get();
        out.ess_hid0_out = ess_hid0_buf.get();
        out.idx_out = return_idx ? idx_buf.get() : nullptr;

        nb::gil_scoped_release release;
        hydra3::tpu::v8::rank_cube_action_diff_stage0_batch(in, cfg, out, num_threads);
    }

    nb::dict res;
    res["worlds"] = wrap_owned_nd(worlds_buf, {gu, tot_u, 4U, 37U});
    res["wv"] = wrap_owned_nd(wv_buf, {gu, tot_u});
    res["weights"] = wrap_owned_nd(weights_buf, {gu, tot_u});
    res["p_norm"] = wrap_owned_nd(p_norm_buf, {gu, ku});
    res["ctrl_all"] = wrap_owned_nd(ctrl_all_buf, {gu, ku, mu});
    res["ess_frac"] = wrap_owned_nd(ess_frac_buf, {gu});
    res["ess_slot0"] = wrap_owned_nd(ess_slot0_buf, {gu});
    res["ess_hid0"] = wrap_owned_nd(ess_hid0_buf, {gu});
    if (return_idx) {
        res["idx"] = wrap_owned_nd(idx_buf, {gu, tot_u});
    }
    return res;
}

nb::dict rank_cube_recompress_stage2_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu> w_raw,
    RankCubeMaskNd wv_raw,
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> p_norm,
    nb::ndarray<const double, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> ctrl_all,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> global_roots,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> local_roots,
    nb::ndarray<const std::int32_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> surv_cols,
    nb::ndarray<std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu> worlds_inout,
    nb::ndarray<nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> wv_inout,
    nb::ndarray<double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> weights_inout,
    std::int32_t k0,
    std::int32_t k1,
    const nb::object& root_seeds,
    std::uint64_t seed,
    const nb::object& valid_mask,
    double tol,
    bool return_idx1,
    std::int32_t num_threads
) {
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t g_loc_u = w_raw.shape(0);
    const std::size_t ku = w_raw.shape(1);
    const std::size_t mu = ctrl_all.shape(2);
    const std::size_t n_sel_u = global_roots.shape(0);
    const std::size_t g_glob_u = worlds_inout.shape(0);
    if (g_loc_u > kMaxInt || g_glob_u > kMaxInt || mu > kMaxInt || n_sel_u > kMaxInt) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: dimension exceeds int32 range"
        );
    }
    if (ku > static_cast<std::size_t>(hydra3::tpu::v8::kMaxRankCubeWorlds)) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: K_prop must satisfy 0 <= K_prop <= 256"
        );
    }
    if (n_sel_u > 0U && ku == 0U) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: K_prop must be >= 1 when n_sel > 0"
        );
    }
    if (k0 < 0 || k1 < 1 || k1 > hydra3::tpu::v8::kMaxRankCubeTarget) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: require k0 >= 0 and 1 <= k1 <= 128"
        );
    }
    const auto tot_u = static_cast<std::size_t>(k0) + static_cast<std::size_t>(k1);
    if (p_norm.shape(0) != g_loc_u || p_norm.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: p_norm must have shape (G_ctx, K_prop)"
        );
    }
    if (ctrl_all.shape(0) != g_loc_u || ctrl_all.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: ctrl_all must have shape (G_ctx, K_prop, M_sl)"
        );
    }
    if (local_roots.shape(0) != n_sel_u || surv_cols.shape(0) != n_sel_u) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: local_roots and surv_cols must match n_sel"
        );
    }
    if (worlds_inout.shape(1) != tot_u || wv_inout.shape(0) != g_glob_u ||
        wv_inout.shape(1) != tot_u || weights_inout.shape(0) != g_glob_u ||
        weights_inout.shape(1) != tot_u) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: inout arrays must have shape (G_all, k0 + k1, ...)"
        );
    }
    const auto wv_io_dt = wv_inout.dtype();
    const bool ok_wv_io = (wv_io_dt.lanes == 1U) && (wv_io_dt.bits == 8U) &&
        (wv_io_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         wv_io_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    if (!ok_wv_io) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: wv_inout must have writable uint8 or bool dtype"
        );
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: tol must be finite and > 0"
        );
    }
    if (num_threads < 0) {
        throw std::invalid_argument("rank_cube_recompress_stage2_batch: num_threads must be >= 0");
    }

    const std::uint8_t* wv_raw_ptr = require_rank_cube_u8_or_bool_2d(
        wv_raw,
        g_loc_u,
        ku,
        "rank_cube_recompress_stage2_batch",
        "wv_raw"
    );
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_rseeds;
    const std::uint64_t* rseeds_ptr = parse_opt_root_seeds_u64(
        root_seeds,
        n_sel_u,
        "rank_cube_recompress_stage2_batch",
        h_rseeds
    );

    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_vm;
    std::vector<std::uint8_t> expanded_vm;
    const std::uint8_t* vm_ptr = nullptr;
    if (!valid_mask.is_none()) {
        h_vm = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(valid_mask);
        const auto vdt = h_vm.dtype();
        const bool ok_vm = (vdt.lanes == 1U) && (vdt.bits == 8U) &&
            (vdt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
             vdt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
        if (!ok_vm) {
            throw std::invalid_argument(
                "rank_cube_recompress_stage2_batch: valid_mask must have scalar uint8 or bool dtype"
            );
        }
        if (h_vm.ndim() == 2U && h_vm.shape(0) == g_loc_u && h_vm.shape(1) == ku) {
            vm_ptr =
                (g_loc_u > 0U && ku > 0U) ? static_cast<const std::uint8_t*>(h_vm.data()) : nullptr;
        } else if (h_vm.ndim() == 1U && h_vm.shape(0) == g_loc_u) {
            if (g_loc_u > 0U && ku > 0U) {
                const auto* vm1 = static_cast<const std::uint8_t*>(h_vm.data());
                expanded_vm.resize(g_loc_u * ku);
                for (std::size_t g = 0U; g < g_loc_u; ++g) {
                    const bool g_ok = vm1[g] != 0U;
                    for (std::size_t k = 0U; k < ku; ++k) {
                        const std::size_t idx = g * ku + k;
                        expanded_vm[idx] =
                            (g_ok && (wv_raw_ptr == nullptr || wv_raw_ptr[idx] != 0U))
                            ? std::uint8_t{1}
                            : std::uint8_t{0};
                    }
                }
                vm_ptr = expanded_vm.data();
            }
        } else {
            throw std::invalid_argument(
                "rank_cube_recompress_stage2_batch: valid_mask must have shape (G_ctx, K_prop) or "
                "(G_ctx,)"
            );
        }
    }

    if (n_sel_u > 0U) {
        const auto* gr = global_roots.data();
        std::vector<std::uint8_t> seen;
        if (n_sel_u > 1U) {
            seen.assign(g_glob_u, std::uint8_t{0});
        }
        for (std::size_t i = 0U; i < n_sel_u; ++i) {
            const std::int32_t gi = gr[i];
            if (gi < 0 || static_cast<std::size_t>(gi) >= g_glob_u) {
                throw std::out_of_range(
                    "rank_cube_recompress_stage2_batch: global_roots entry out of [0, G_all)"
                );
            }
            if (n_sel_u > 1U && seen[static_cast<std::size_t>(gi)]++ != 0U) {
                throw std::invalid_argument(
                    "rank_cube_recompress_stage2_batch: duplicate global_roots entry"
                );
            }
        }
    }

    const auto k1u = static_cast<std::size_t>(k1);
    auto ess_slot1_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, n_sel_u));
    auto ess_hid1_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, n_sel_u));
    std::unique_ptr<std::int32_t[]> idx1_buf;
    if (return_idx1) {
        idx1_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, n_sel_u * k1u));
    }

    if (n_sel_u > 0U) {
        hydra3::tpu::v8::RankCubeStage2RecompInput in{};
        in.w_raw = (g_loc_u > 0U) ? w_raw.data() : nullptr;
        in.wv_raw = wv_raw_ptr;
        in.p_norm = (g_loc_u > 0U) ? p_norm.data() : nullptr;
        in.ctrl_all = (g_loc_u > 0U && mu > 0U) ? ctrl_all.data() : nullptr;
        in.global_roots = global_roots.data();
        in.local_roots = local_roots.data();
        in.surv_cols = surv_cols.data();
        in.root_seeds = rseeds_ptr;
        in.n_sel = static_cast<std::int32_t>(n_sel_u);
        in.K_prop = static_cast<std::int32_t>(ku);
        in.M_sl = static_cast<std::int32_t>(mu);
        in.k0 = k0;
        in.k1 = k1;
        in.G_global = static_cast<std::int32_t>(g_glob_u);
        in.G_local = static_cast<std::int32_t>(g_loc_u);
        in.seed = seed;
        in.valid_mask = vm_ptr;

        auto* w_io = (g_glob_u > 0U) ? worlds_inout.data() : nullptr;
        auto* wv_io = (g_glob_u > 0U) ? static_cast<std::uint8_t*>(wv_inout.data()) : nullptr;
        auto* wt_io = (g_glob_u > 0U) ? weights_inout.data() : nullptr;

        nb::gil_scoped_release release;
        hydra3::tpu::v8::rank_cube_recompress_stage2_batch(
            in,
            w_io,
            wv_io,
            wt_io,
            tol,
            num_threads,
            ess_slot1_buf.get(),
            ess_hid1_buf.get(),
            return_idx1 ? idx1_buf.get() : nullptr
        );
    }

    nb::dict res;
    res["ess_slot1"] = wrap_owned_nd(ess_slot1_buf, {n_sel_u});
    res["ess_hid1"] = wrap_owned_nd(ess_hid1_buf, {n_sel_u});
    if (return_idx1) {
        res["idx1"] = wrap_owned_nd(idx1_buf, {n_sel_u, k1u});
    }
    return res;
}

using SearchSelF64_2D = nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;
using SearchSelF64_3D =
    nb::ndarray<const double, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu>;
using SearchSelF64_4D =
    nb::ndarray<const double, nb::shape<-1, 3, -1, -1>, nb::c_contig, nb::device::cpu>;
using SearchSelI32_1D =
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using SearchSelI32_2D =
    nb::ndarray<const std::int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;

struct ParsedSearchSelectHolders {
    SearchSelF64_4D q_opps;
    SearchSelF64_2D cv_mean;
    SearchSelF64_3D cv_worlds;
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> root_seeds;
};

inline hydra3::tpu::v8::SearchSelectBatchView parse_search_select_view(
    const SearchSelF64_2D& log_pi,
    const SearchSelF64_3D& q_acc,
    const SearchSelF64_2D& weights,
    const SearchSelI32_2D& surv_in,
    const SearchSelI32_1D& surv_cnt,
    const SearchSelI32_1D& k_used,
    const nb::object& q_opps_acc,
    const nb::object& cv_mean,
    const nb::object& cv_worlds,
    const nb::object& root_seeds,
    bool require_q_opps,
    const char* fn_name,
    ParsedSearchSelectHolders& hold
) {
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t gu = log_pi.shape(0);
    const std::size_t mu = log_pi.shape(1);
    const std::size_t ku = q_acc.shape(2);
    if (gu > kMaxInt || mu > kMaxInt || ku > kMaxInt) {
        throw std::invalid_argument(std::string(fn_name) + ": tensor dimensions exceed int32");
    }
    if (q_acc.shape(0) != gu || q_acc.shape(1) != mu) {
        throw std::invalid_argument(
            std::string(fn_name) + ": q_acc must have shape (G, M_max, K_tot)"
        );
    }
    if (weights.shape(0) != gu || weights.shape(1) != ku) {
        throw std::invalid_argument(std::string(fn_name) + ": weights must have shape (G, K_tot)");
    }
    if (surv_in.shape(0) != gu || surv_in.shape(1) != mu) {
        throw std::invalid_argument(std::string(fn_name) + ": surv_in must have shape (G, M_max)");
    }
    if (surv_cnt.shape(0) != gu || k_used.shape(0) != gu) {
        throw std::invalid_argument(
            std::string(fn_name) + ": surv_cnt and k_used must have shape (G,)"
        );
    }
    if (cv_mean.is_none() != cv_worlds.is_none()) {
        throw std::invalid_argument(
            std::string(fn_name) + ": cv_mean and cv_worlds must both be provided or both be None"
        );
    }
    if (require_q_opps && q_opps_acc.is_none()) {
        throw std::invalid_argument(
            std::string(fn_name) +
            ": q_opps_acc is required when mp_pikl_leak_weight > 0 or margin_gate_tau_m >= 0"
        );
    }

    const double* q_opps_ptr = nullptr;
    if (!q_opps_acc.is_none()) {
        hold.q_opps = nb::cast<SearchSelF64_4D>(q_opps_acc);
        if (hold.q_opps.shape(0) != gu || hold.q_opps.shape(2) != mu ||
            hold.q_opps.shape(3) != ku) {
            throw std::invalid_argument(
                std::string(fn_name) + ": q_opps_acc must have shape (G, 3, M_max, K_tot)"
            );
        }
        q_opps_ptr = (gu > 0U && mu > 0U && ku > 0U) ? hold.q_opps.data() : nullptr;
    }

    const double* cv_mean_ptr = nullptr;
    const double* cv_worlds_ptr = nullptr;
    if (!cv_mean.is_none()) {
        hold.cv_mean = nb::cast<SearchSelF64_2D>(cv_mean);
        hold.cv_worlds = nb::cast<SearchSelF64_3D>(cv_worlds);
        if (hold.cv_mean.shape(0) != gu || hold.cv_mean.shape(1) != mu ||
            hold.cv_worlds.shape(0) != gu || hold.cv_worlds.shape(1) != mu ||
            hold.cv_worlds.shape(2) != ku) {
            throw std::invalid_argument(
                std::string(fn_name) +
                ": cv_mean must have shape (G, M_max) and cv_worlds (G, M_max, K_tot)"
            );
        }
        cv_mean_ptr = (gu > 0U && mu > 0U) ? hold.cv_mean.data() : nullptr;
        cv_worlds_ptr = (gu > 0U && mu > 0U && ku > 0U) ? hold.cv_worlds.data() : nullptr;
    }

    const std::uint64_t* rseeds_ptr =
        parse_opt_root_seeds_u64(root_seeds, gu, fn_name, hold.root_seeds);

    hydra3::tpu::v8::SearchSelectBatchView view{};
    view.log_pi = (gu > 0U && mu > 0U) ? log_pi.data() : nullptr;
    view.q_acc = (gu > 0U && mu > 0U && ku > 0U) ? q_acc.data() : nullptr;
    view.q_opps_acc = q_opps_ptr;
    view.weights = (gu > 0U && ku > 0U) ? weights.data() : nullptr;
    view.cv_mean = cv_mean_ptr;
    view.cv_worlds = cv_worlds_ptr;
    view.surv_in = (gu > 0U && mu > 0U) ? surv_in.data() : nullptr;
    view.surv_cnt = (gu > 0U) ? surv_cnt.data() : nullptr;
    view.k_used = (gu > 0U) ? k_used.data() : nullptr;
    view.root_seeds = rseeds_ptr;
    view.G = static_cast<int>(gu);
    view.M_max = static_cast<int>(mu);
    view.K_tot = static_cast<int>(ku);
    return view;
}

nb::tuple select_halving_survivors_batch_f64_py(
    SearchSelF64_2D log_pi,
    SearchSelF64_3D q_acc,
    SearchSelF64_2D weights,
    SearchSelI32_2D surv_in,
    SearchSelI32_1D surv_cnt,
    SearchSelI32_1D k_used,
    const nb::object& q_opps_acc,
    const nb::object& cv_mean,
    const nb::object& cv_worlds,
    double tau,
    double prior_kl_floor,
    double mp_pikl_leak_weight,
    double margin_gate_tau_m,
    int keep_k,
    bool pin_incumbent,
    int num_threads
) {
    static constexpr const char* kFn = "select_halving_survivors_batch_f64";
    if (!std::isfinite(tau) || tau < 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": tau must be finite and >= 0");
    }
    if (!std::isfinite(prior_kl_floor) || prior_kl_floor > 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": prior_kl_floor must be finite and <= 0");
    }
    if (!std::isfinite(mp_pikl_leak_weight) || mp_pikl_leak_weight < 0.0) {
        throw std::invalid_argument(
            std::string(kFn) + ": mp_pikl_leak_weight must be finite and >= 0"
        );
    }
    if (!std::isfinite(margin_gate_tau_m)) {
        throw std::invalid_argument(std::string(kFn) + ": margin_gate_tau_m must be finite");
    }
    if (mp_pikl_leak_weight > 0.0 && margin_gate_tau_m >= 0.0) {
        throw std::invalid_argument(
            std::string(kFn) +
            ": mp_pikl_leak_weight (> 0) and margin_gate_tau_m (>= 0) are mutually exclusive"
        );
    }
    if (keep_k < 1) {
        throw std::invalid_argument(std::string(kFn) + ": keep_k must be >= 1");
    }
    if (num_threads < 0) {
        throw std::invalid_argument(std::string(kFn) + ": num_threads must be >= 0");
    }

    ParsedSearchSelectHolders hold{};
    const bool need_opps = (mp_pikl_leak_weight > 0.0) || (margin_gate_tau_m >= 0.0);
    const auto view = parse_search_select_view(
        log_pi,
        q_acc,
        weights,
        surv_in,
        surv_cnt,
        k_used,
        q_opps_acc,
        cv_mean,
        cv_worlds,
        nb::none(),
        need_opps,
        kFn,
        hold
    );

    const std::size_t gu = log_pi.shape(0);
    const std::size_t mu = log_pi.shape(1);
    auto surv_out_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu * mu));
    auto surv_cnt_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu));
    if (gu > 0U && mu == 0U) {
        std::fill_n(surv_cnt_buf.get(), gu, std::int32_t{0});
    } else if (gu > 0U) {
        hydra3::tpu::v8::SearchSelectConfig cfg{};
        cfg.tau = tau;
        cfg.prior_kl_floor = prior_kl_floor;
        cfg.mp_pikl_leak_weight = mp_pikl_leak_weight;
        cfg.margin_gate_tau_m = margin_gate_tau_m;
        cfg.keep_k = keep_k;
        cfg.pin_incumbent = pin_incumbent;

        nb::gil_scoped_release release;
        hydra3::tpu::v8::select_halving_survivors_batch_f64(
            view,
            cfg,
            surv_out_buf.get(),
            surv_cnt_buf.get(),
            num_threads
        );
    }
    return nb::make_tuple(wrap_owned_nd(surv_out_buf, {gu, mu}), wrap_owned_nd(surv_cnt_buf, {gu}));
}

nb::dict select_final_actions_batch_f64_py(
    SearchSelF64_2D log_pi,
    SearchSelF64_3D q_acc,
    SearchSelF64_2D weights,
    SearchSelI32_2D surv_in,
    SearchSelI32_1D surv_cnt,
    SearchSelI32_1D k_used,
    const nb::object& q_opps_acc,
    const nb::object& cv_mean,
    const nb::object& cv_worlds,
    const nb::object& root_seeds,
    double tau,
    double prior_kl_floor,
    double mp_pikl_tau,
    double mp_pikl_leak_weight,
    double margin_gate_tau_m,
    double ggse_eps,
    bool mp_pikl_deterministic,
    int num_threads
) {
    static constexpr const char* kFn = "select_final_actions_batch_f64";
    if (!std::isfinite(tau) || tau < 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": tau must be finite and >= 0");
    }
    if (!std::isfinite(prior_kl_floor) || prior_kl_floor > 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": prior_kl_floor must be finite and <= 0");
    }
    if (!std::isfinite(mp_pikl_tau) || mp_pikl_tau < 0.0) {
        throw std::invalid_argument(std::string(kFn) + ": mp_pikl_tau must be finite and >= 0");
    }
    if (!std::isfinite(mp_pikl_leak_weight) || mp_pikl_leak_weight < 0.0) {
        throw std::invalid_argument(
            std::string(kFn) + ": mp_pikl_leak_weight must be finite and >= 0"
        );
    }
    if (!std::isfinite(margin_gate_tau_m)) {
        throw std::invalid_argument(std::string(kFn) + ": margin_gate_tau_m must be finite");
    }
    if (!std::isfinite(ggse_eps) || ggse_eps < 0.0 || ggse_eps > 1.0) {
        throw std::invalid_argument(std::string(kFn) + ": ggse_eps must be finite in [0, 1]");
    }
    if (mp_pikl_tau > 0.0 && margin_gate_tau_m >= 0.0) {
        throw std::invalid_argument(
            std::string(kFn) +
            ": mp_pikl_tau (> 0) and margin_gate_tau_m (>= 0) are mutually exclusive"
        );
    }
    if (mp_pikl_leak_weight > 0.0 && mp_pikl_tau <= 0.0) {
        throw std::invalid_argument(
            std::string(kFn) + ": mp_pikl_leak_weight > 0 requires mp_pikl_tau > 0"
        );
    }
    if (num_threads < 0) {
        throw std::invalid_argument(std::string(kFn) + ": num_threads must be >= 0");
    }

    ParsedSearchSelectHolders hold{};
    const bool need_opps = (mp_pikl_leak_weight > 0.0) || (margin_gate_tau_m >= 0.0);
    const auto view = parse_search_select_view(
        log_pi,
        q_acc,
        weights,
        surv_in,
        surv_cnt,
        k_used,
        q_opps_acc,
        cv_mean,
        cv_worlds,
        root_seeds,
        need_opps,
        kFn,
        hold
    );

    const std::size_t gu = log_pi.shape(0);
    auto pos_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu));
    auto ess_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto jensen_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto se_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto kl_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto leak_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto blk_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
    auto flip_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));

    if (gu > 0U) {
        hydra3::tpu::v8::SearchSelectConfig cfg{};
        cfg.tau = tau;
        cfg.prior_kl_floor = prior_kl_floor;
        cfg.mp_pikl_tau = mp_pikl_tau;
        cfg.mp_pikl_leak_weight = mp_pikl_leak_weight;
        cfg.margin_gate_tau_m = margin_gate_tau_m;
        cfg.ggse_eps = ggse_eps;
        cfg.mp_pikl_deterministic = mp_pikl_deterministic;

        hydra3::tpu::v8::SearchFinalSelectOut out{};
        out.chosen_cand_pos = pos_buf.get();
        out.ess_ratio = ess_buf.get();
        out.jensen_gap = jensen_buf.get();
        out.crn_se = se_buf.get();
        out.kl_div = kl_buf.get();
        out.chosen_leakage = leak_buf.get();
        out.margin_blocked = blk_buf.get();
        out.stoch_flipped = flip_buf.get();

        nb::gil_scoped_release release;
        hydra3::tpu::v8::select_final_actions_batch_f64(view, cfg, out, num_threads);
    }

    nb::dict res;
    res["chosen_cand_pos"] = wrap_owned_nd(pos_buf, {gu});
    res["ess_ratio"] = wrap_owned_nd(ess_buf, {gu});
    res["jensen_gap"] = wrap_owned_nd(jensen_buf, {gu});
    res["crn_se"] = wrap_owned_nd(se_buf, {gu});
    res["kl_div"] = wrap_owned_nd(kl_buf, {gu});
    res["chosen_leakage"] = wrap_owned_nd(leak_buf, {gu});
    res["margin_blocked"] = wrap_owned_nd(blk_buf, {gu});
    res["stoch_flipped"] = wrap_owned_nd(flip_buf, {gu});
    return res;
}

using RootGateLogitsNd = nb::ndarray<const float, nb::shape<-1, 32>, nb::c_contig, nb::device::cpu>;
using RootGateDescNd =
    nb::ndarray<const std::int8_t, nb::shape<-1, 32, 16>, nb::c_contig, nb::device::cpu>;
using RootGateLegalCntNd =
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using RootGateTokPubNd =
    nb::ndarray<const std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu>;
using RootGateB2DangerNd =
    nb::ndarray<const float, nb::shape<-1, 3, 34>, nb::c_contig, nb::device::cpu>;

inline bool parse_strict_bool_kwarg(
    const nb::object& obj,
    const char* fn_name,
    const char* arg_name
) {
    if (!PyBool_Check(obj.ptr())) {
        throw nb::type_error((std::string(fn_name) + ": " + arg_name + " must be a bool").c_str());
    }
    return obj.ptr() == Py_True;
}

inline int parse_strict_int_kwarg(
    const nb::object& obj,
    const char* fn_name,
    const char* arg_name
) {
    if (PyBool_Check(obj.ptr())) {
        throw nb::type_error(
            (std::string(fn_name) + ": " + arg_name + " must be an int, not bool").c_str()
        );
    }
    try {
        return nb::cast<int>(obj);
    } catch (const nb::cast_error&) {
        throw nb::type_error((std::string(fn_name) + ": " + arg_name + " must be an int").c_str());
    }
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> compact_owned_nd(
    std::unique_ptr<T[]>& scratch,
    std::size_t bu,
    std::size_t nh,
    std::size_t row_elems,
    const std::size_t (&shape)[N]
) {
    if (bu > 0U && nh == bu) {
        return wrap_owned_nd(scratch, shape);
    }
    const std::size_t total = nh * row_elems;
    if (total == 0U) {
        auto empty_buf = std::make_unique<T[]>(1U);
        return wrap_owned_nd(empty_buf, shape);
    }
    auto compact = std::make_unique_for_overwrite<T[]>(total);
    std::memcpy(compact.get(), scratch.get(), total * sizeof(T));
    return wrap_owned_nd(compact, shape);
}

nb::dict gate_and_build_shortlists_batch_py(
    RootGateLogitsNd logits,
    RootGateDescNd desc_bk,
    RootGateLegalCntNd legal_counts,
    RootGateTokPubNd tok_pub_128,
    const nb::object& b2_danger,
    float margin_thr,
    float threat_margin_thr,
    float hard_gate_b2_danger_thr,
    float min_prior,
    double prior_kl_floor,
    const nb::object& shortlist_m_obj,
    const nb::object& agari_certified_obj,
    const nb::object& collapse_red5_dominated_obj,
    const nb::object& hard_gate_threat_only_obj,
    const nb::object& hard_gate_exclude_calm_hero_rc_obj,
    const nb::object& inject_safe_shortlist_obj,
    const nb::object& stratify_defensive_obj,
    const nb::object& oorasu_4th_kl_guard_obj,
    const nb::object& num_threads_obj
) {
    static constexpr const char* kFn = "gate_and_build_shortlists_batch";
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t bu = logits.shape(0);
    if (bu > kMaxInt) {
        throw std::invalid_argument(std::string(kFn) + ": batch dimension B exceeds int32");
    }
    if (desc_bk.shape(0) != bu) {
        throw std::invalid_argument(std::string(kFn) + ": desc_bk must have shape (B, 32, 16)");
    }
    if (legal_counts.shape(0) != bu) {
        throw std::invalid_argument(std::string(kFn) + ": legal_counts must have shape (B,)");
    }
    if (tok_pub_128.shape(0) != bu) {
        throw std::invalid_argument(
            std::string(kFn) + ": tok_pub_128 must have shape (B, 39, 128)"
        );
    }

    RootGateB2DangerNd b2_hold;
    const float* b2_ptr = nullptr;
    if (!b2_danger.is_none()) {
        try {
            b2_hold = nb::cast<RootGateB2DangerNd>(b2_danger, /*convert=*/false);
        } catch (const nb::cast_error&) {
            throw nb::type_error(
                "gate_and_build_shortlists_batch: b2_danger must be a C-contiguous float32 "
                "ndarray of shape (B, 3, 34) or None"
            );
        }
        if (b2_hold.shape(0) != bu) {
            throw std::invalid_argument(
                std::string(kFn) + ": b2_danger must have shape (B, 3, 34)"
            );
        }
        b2_ptr = (bu > 0U) ? b2_hold.data() : nullptr;
    }

    if (!std::isfinite(margin_thr)) {
        throw std::invalid_argument(std::string(kFn) + ": margin_thr must be finite");
    }
    if (!std::isfinite(threat_margin_thr)) {
        throw std::invalid_argument(std::string(kFn) + ": threat_margin_thr must be finite");
    }
    if (!std::isfinite(hard_gate_b2_danger_thr) || hard_gate_b2_danger_thr < 0.0F) {
        throw std::invalid_argument(
            std::string(kFn) + ": hard_gate_b2_danger_thr must be finite and >= 0"
        );
    }
    if (!std::isfinite(min_prior) || min_prior < 0.0F) {
        throw std::invalid_argument(std::string(kFn) + ": min_prior must be finite and >= 0");
    }
    if (!std::isfinite(prior_kl_floor) || prior_kl_floor > 0.0) {
        throw std::invalid_argument(
            std::string(kFn) + ": prior_kl_floor must be finite and <= 0.0"
        );
    }

    const int shortlist_m = parse_strict_int_kwarg(shortlist_m_obj, kFn, "shortlist_m");
    if (shortlist_m < 1 || shortlist_m > hydra3::tpu::v8::kRootGateMaxActions) {
        throw std::invalid_argument(std::string(kFn) + ": shortlist_m must be in [1, 32]");
    }
    const int num_threads = parse_strict_int_kwarg(num_threads_obj, kFn, "num_threads");
    if (num_threads < 0) {
        throw std::invalid_argument(std::string(kFn) + ": num_threads must be >= 0");
    }

    hydra3::tpu::v8::RootGateConfig cfg{};
    cfg.margin_thr = margin_thr;
    cfg.threat_margin_thr = threat_margin_thr;
    cfg.hard_gate_b2_danger_thr = hard_gate_b2_danger_thr;
    cfg.min_prior = min_prior;
    cfg.prior_kl_floor = prior_kl_floor;
    cfg.shortlist_m = shortlist_m;
    cfg.agari_certified = parse_strict_bool_kwarg(agari_certified_obj, kFn, "agari_certified");
    cfg.collapse_red5_dominated =
        parse_strict_bool_kwarg(collapse_red5_dominated_obj, kFn, "collapse_red5_dominated");
    cfg.hard_gate_threat_only =
        parse_strict_bool_kwarg(hard_gate_threat_only_obj, kFn, "hard_gate_threat_only");
    cfg.hard_gate_exclude_calm_hero_rc = parse_strict_bool_kwarg(
        hard_gate_exclude_calm_hero_rc_obj,
        kFn,
        "hard_gate_exclude_calm_hero_rc"
    );
    cfg.inject_safe_shortlist =
        parse_strict_bool_kwarg(inject_safe_shortlist_obj, kFn, "inject_safe_shortlist");
    cfg.stratify_defensive =
        parse_strict_bool_kwarg(stratify_defensive_obj, kFn, "stratify_defensive");
    cfg.oorasu_4th_kl_guard =
        parse_strict_bool_kwarg(oorasu_4th_kl_guard_obj, kFn, "oorasu_4th_kl_guard");

    const auto mu = static_cast<std::size_t>(shortlist_m);
    auto chosen_buf = (bu > 0U) ? std::make_unique_for_overwrite<std::int32_t[]>(bu)
                                : std::make_unique<std::int32_t[]>(1U);
    std::unique_ptr<std::int32_t[]> hard_slots_buf;
    std::unique_ptr<std::int32_t[]> cands_buf;
    std::unique_ptr<std::int32_t[]> cand_cnt_buf;
    std::unique_ptr<double[]> log_pis_buf;
    std::unique_ptr<std::uint8_t[]> genb_buf;
    std::unique_ptr<float[]> cand_mask_buf;
    std::unique_ptr<std::int32_t[]> sl_faces_buf;
    std::unique_ptr<std::uint8_t[]> sl_has_nd_buf;
    std::unique_ptr<std::uint8_t[]> is_s4w_buf;
    std::unique_ptr<std::int32_t[]> hero_seats_buf;

    hydra3::tpu::v8::RootGateOutputs out{};
    if (bu > 0U) {
        hard_slots_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu);
        cands_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu * mu);
        cand_cnt_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu);
        log_pis_buf = std::make_unique_for_overwrite<double[]>(bu * mu);
        genb_buf = std::make_unique_for_overwrite<std::uint8_t[]>(bu * 3U * 34U);
        cand_mask_buf = std::make_unique_for_overwrite<float[]>(bu * 34U);
        sl_faces_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu * mu);
        sl_has_nd_buf = std::make_unique_for_overwrite<std::uint8_t[]>(bu);
        is_s4w_buf = std::make_unique_for_overwrite<std::uint8_t[]>(bu);
        hero_seats_buf = std::make_unique_for_overwrite<std::int32_t[]>(bu);

        hydra3::tpu::v8::RootGateInputs in{};
        in.logits = logits.data();
        in.desc_bk = desc_bk.data();
        in.legal_counts = legal_counts.data();
        in.tok_pub_128 = tok_pub_128.data();
        in.b2_danger = b2_ptr;
        in.B = static_cast<int>(bu);

        out.chosen = chosen_buf.get();
        out.hard_slots = hard_slots_buf.get();
        out.cands = cands_buf.get();
        out.cand_cnt = cand_cnt_buf.get();
        out.log_pis = log_pis_buf.get();
        out.genbutsu_hard = genb_buf.get();
        out.cand_tile_mask = cand_mask_buf.get();
        out.sl_faces = sl_faces_buf.get();
        out.sl_has_non_discard = sl_has_nd_buf.get();
        out.is_s4w_hard = is_s4w_buf.get();
        out.hero_seats = hero_seats_buf.get();

        nb::gil_scoped_release release;
        hydra3::tpu::v8::gate_and_build_shortlists_batch(in, cfg, out, num_threads);
    }

    const auto nh = static_cast<std::size_t>(out.n_hard);
    nb::dict res;
    res["chosen"] = wrap_owned_nd(chosen_buf, {bu});
    res["hard_slots"] = compact_owned_nd(hard_slots_buf, bu, nh, 1U, {nh});
    res["cands"] = compact_owned_nd(cands_buf, bu, nh, mu, {nh, mu});
    res["cand_cnt"] = compact_owned_nd(cand_cnt_buf, bu, nh, 1U, {nh});
    res["log_pis"] = compact_owned_nd(log_pis_buf, bu, nh, mu, {nh, mu});
    res["genbutsu_hard"] = compact_owned_nd(genb_buf, bu, nh, 3U * 34U, {nh, 3U, 34U});
    res["cand_tile_mask"] = compact_owned_nd(cand_mask_buf, bu, nh, 34U, {nh, 34U});
    res["sl_faces"] = compact_owned_nd(sl_faces_buf, bu, nh, mu, {nh, mu});
    res["sl_has_non_discard"] = compact_owned_nd(sl_has_nd_buf, bu, nh, 1U, {nh});
    res["is_s4w_hard"] = compact_owned_nd(is_s4w_buf, bu, nh, 1U, {nh});
    res["hero_seats"] = compact_owned_nd(hero_seats_buf, bu, nh, 1U, {nh});
    res["n_hard"] = nb::int_(out.n_hard);
    res["n_forced"] = nb::int_(out.n_forced);
    res["n_injected"] = nb::int_(out.n_injected);
    return res;
}

using WfSwapInitNd = nb::ndarray<nb::ro, nb::shape<-1, -1, -1, -1>, nb::c_contig, nb::device::cpu>;
using WfSwapRootNd = nb::ndarray<nb::ro, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu>;

nb::tuple wf_swap_rejuv_batch_py(
    WfSwapInitNd init_alloc_u8,
    const std::optional<WfSwapRootNd>& log_pot_opt,
    const std::optional<WfSwapRootNd>& forbidden_opt,
    std::int32_t P_steps,
    double beta,
    std::uint64_t seed,
    bool include_initial,
    std::int32_t num_threads
) {
    static_assert(std::same_as<int, std::int32_t>, "int must match int32_t");
    static_assert(sizeof(bool) == 1U, "bool must be 1 byte");
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    constexpr auto kMaxSz = std::numeric_limits<std::size_t>::max();
    constexpr auto kZones = static_cast<std::size_t>(hydra3::tpu::v8::kWfSwapZones);
    constexpr auto kMaxFaces = static_cast<std::size_t>(hydra3::tpu::v8::kMaxWfSwapFaces);

    const auto init_dt = init_alloc_u8.dtype();
    const bool init_ok = (init_dt.lanes == 1U) && (init_dt.bits == 8U) &&
        (init_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt));
    if (!init_ok) {
        throw nb::value_error("wf_swap_rejuv_batch: init_alloc_u8 must have scalar uint8 dtype");
    }

    const std::size_t gu = init_alloc_u8.shape(0);
    const std::size_t mu = init_alloc_u8.shape(1);
    const std::size_t zu = init_alloc_u8.shape(2);
    const std::size_t fu = init_alloc_u8.shape(3);
    if (zu != kZones) {
        throw nb::value_error("wf_swap_rejuv_batch: init_alloc_u8 must have shape (G, M, 4, F)");
    }
    if (gu > kMaxInt || mu > kMaxInt || fu > kMaxInt || (gu > 0U && mu > kMaxInt / gu)) {
        throw nb::value_error("wf_swap_rejuv_batch: tensor dimensions exceed int32 range");
    }
    if (fu < 1U || fu > kMaxFaces) {
        throw nb::value_error("wf_swap_rejuv_batch: F must satisfy 1 <= F <= 34");
    }
    if (gu > 0U && mu < 1U) {
        throw nb::value_error("wf_swap_rejuv_batch: M must be >= 1 when G > 0");
    }
    if (P_steps < 1) {
        throw nb::value_error("wf_swap_rejuv_batch: P_steps must be >= 1");
    }
    if (!std::isfinite(beta) || beta < 0.0) {
        throw nb::value_error("wf_swap_rejuv_batch: beta must be finite and >= 0");
    }
    if (num_threads < 0) {
        throw nb::value_error("wf_swap_rejuv_batch: num_threads must be >= 0");
    }

    const double* lp_ptr = nullptr;
    if (log_pot_opt.has_value()) {
        const WfSwapRootNd& lp = *log_pot_opt;
        const auto lp_dt = lp.dtype();
        const bool lp_ok = (lp_dt.lanes == 1U) && (lp_dt.bits == 64U) &&
            (lp_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float));
        if (!lp_ok) {
            throw nb::value_error(
                "wf_swap_rejuv_batch: log_pot_f64 must have scalar float64 dtype"
            );
        }
        if (lp.shape(0) != gu || lp.shape(1) != kZones || lp.shape(2) != fu) {
            throw nb::value_error("wf_swap_rejuv_batch: log_pot_f64 must have shape (G, 4, F)");
        }
        if (gu > 0U) {
            lp_ptr = static_cast<const double*>(lp.data());
        }
    } else if (gu > 0U && beta > 0.0) {
        throw nb::value_error("wf_swap_rejuv_batch: log_pot_f64 is required when beta > 0");
    }

    const std::uint8_t* forb_ptr = nullptr;
    if (forbidden_opt.has_value()) {
        const WfSwapRootNd& fb = *forbidden_opt;
        const auto fb_dt = fb.dtype();
        const bool fb_ok = (fb_dt.lanes == 1U) && (fb_dt.bits == 8U) &&
            (fb_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
             fb_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
        if (!fb_ok) {
            throw nb::value_error(
                "wf_swap_rejuv_batch: forbidden_zone_face_u8 must have scalar uint8 or bool dtype"
            );
        }
        if (fb.shape(0) != gu || fb.shape(1) != kZones || fb.shape(2) != fu) {
            throw nb::value_error(
                "wf_swap_rejuv_batch: forbidden_zone_face_u8 must have shape (G, 4, F)"
            );
        }
        if (gu > 0U) {
            forb_ptr = static_cast<const std::uint8_t*>(fb.data());
        }
    }

    const auto pu = static_cast<std::size_t>(P_steps);
    const std::size_t nc_u = gu * mu;
    const std::size_t state_bytes = kZones * fu;
    if (nc_u > 0U && pu > kMaxSz / nc_u) {
        throw nb::value_error("wf_swap_rejuv_batch: output state count overflows size_t");
    }
    const std::size_t n_states = nc_u * pu;
    if (n_states > 0U && state_bytes > kMaxSz / n_states) {
        throw nb::value_error("wf_swap_rejuv_batch: output allocation buffer overflows size_t");
    }
    const std::size_t out_alloc_elems = n_states * state_bytes;

    auto out_alloc_buf =
        std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, out_alloc_elems));
    auto out_lt_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, n_states));
    auto out_acc_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, nc_u));

    if (gu > 0U) {
        const auto* init_ptr = static_cast<const std::uint8_t*>(init_alloc_u8.data());
        const auto G = static_cast<std::int32_t>(gu);
        const auto M = static_cast<std::int32_t>(mu);
        const auto F = static_cast<std::int32_t>(fu);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = hydra3::tpu::v8::run_wf_swap_batch(
                init_ptr,
                lp_ptr,
                forb_ptr,
                G,
                M,
                F,
                P_steps,
                beta,
                seed,
                num_threads,
                out_alloc_buf.get(),
                out_lt_buf.get(),
                out_acc_buf.get(),
                include_initial
            );
        }
        if (!ok) {
            throw nb::value_error(
                "wf_swap_rejuv_batch: run_wf_swap_batch failed (non-finite potential, overflow, "
                "or forbidden initial state)"
            );
        }
    }

    return nb::make_tuple(
        wrap_owned_nd(out_alloc_buf, {gu, mu, pu, kZones, fu}),
        wrap_owned_nd(out_lt_buf, {gu, mu, pu}),
        wrap_owned_nd(out_acc_buf, {gu, mu})
    );
}

}  // namespace

NB_MODULE(_mahcu_tpu_ext, m) {
    m.doc() = "Hydra3 v7.2 high-throughput C++23 MahCu TPU host environment pool";

    m.attr("AIVAT_CHANNELS") = nb::int_(mahcu::kAivatChannels);
    m.attr("DS4_PTS_RAW_POINTS") = nb::bool_(hydra3::tpu_host::kDs4PtsRawPoints);
    m.attr("DS4_PTS_UNIT_PTS") = nb::float_(hydra3::tpu_host::kDs4PtsUnitPts);
    m.attr("EXT_COMBAT_SLOTS") = nb::int_(static_cast<int>(hydra3::tpu_ext::kExtCombatSlots));
    m.attr("MAHCU_STATE_SIZEOF") = nb::int_(sizeof(mahcu::State));
    m.attr("MORTAL_PACKED_BIN_CH") = nb::int_(hydra3::tpu_ext::kMortalPackedBinCh);
    m.attr("MORTAL_PACKED_BIN_WORDS") = nb::int_(hydra3::tpu_ext::kMortalPackedBinWords);
    m.attr("MORTAL_PACKED_CONT_CH") = nb::int_(hydra3::tpu_ext::kMortalPackedContCh);
    m.attr("WIRE_VERSION_V72") = nb::int_(mahcu::kWireVersionV72);
    m.attr("MAX_EVENTS_V72") = nb::int_(mahcu::kMaxEventsV72);
    m.attr("WIRE_VERSION_V73") = nb::int_(mahcu::kWireVersionV73);
    m.attr("MAX_EVENTS_V73") = nb::int_(mahcu::kMaxEventsV73);
    m.attr("TOK_EXT_COLS_V73") = nb::int_(mahcu::kTokExtColsV73);
    m.attr("CAND_FEAT_COLS_V73") = nb::int_(mahcu::kCandFeatColsV73);
    m.attr("WIRE_VERSION_V8") = nb::int_(hydra3::tpu_host::kTpuWireVersionV8);
    m.attr("MAX_EVENTS_V8") = nb::int_(hydra3::tpu_host::kTpuMaxEventsV8);
    m.attr("TOK_EXT_COLS_V8") = nb::int_(hydra3::tpu_host::kTpuV8ExtWidth);
    m.attr("PUBLIC_WIRE_WIDTH") = nb::int_(hydra3::tpu_host::kTpuTokenWidthV72);
    m.attr("PRIV_EXTRA_COLS") = nb::int_(hydra3::tpu_host::kTpuPrivExtraColsV72);
    m.attr("PRIV_WIRE_WIDTH") = nb::int_(hydra3::tpu_host::kTpuPrivTokenWidthV72);
    m.attr("TOK_TILE_U32_WORDS") = nb::int_(hydra3::tpu_host::kTokTileU32Words);
    m.attr("TOK_META_U16_ELEMS") = nb::int_(hydra3::tpu_host::kTokMetaU16Elems);
    m.attr("TOK_META_ROWS") = nb::int_(hydra3::tpu_host::kTokMetaRows);
    m.attr("H3GRP2_HEADER_BYTES") = nb::int_(hydra3::tpu_host::kH3Grp2HeaderBytes);
    m.attr("H3GRP2_PAYLOAD_FLOATS") = nb::int_(hydra3::tpu_host::kH3Grp2PayloadFloats);
    m.attr("H3GRP2_TOTAL_BYTES") = nb::int_(hydra3::tpu_host::kH3Grp2TotalBytes);
    m.attr("AIVAT_V28_CHANNELS") = nb::int_(hydra3::tpu_host::kAivat28Channels);

    m.def(
        "aivat_rl_chan_scale",
        []() {
            const std::size_t n = static_cast<std::size_t>(mahcu::kAivatChannels);
            auto* data = new float[n];
            std::memcpy(data, mahcu::kAivatRlChanScale, n * sizeof(float));
            nb::capsule owner(data, [](void* p) noexcept {
                delete[] static_cast<float*>(p);
            });
            const std::size_t shape[1] = {n};
            return nb::ndarray<nb::numpy, float>(data, 1U, shape, owner);
        },
        "Return exact 20-element float32 VR-2 channel conditioning scales matching CUDA AIVAT."
    );

    m.def(
        "flat_part_slices",
        &flat_part_slices_py,
        nb::arg("b_maj"),
        nb::arg("b_min"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for flat 1D u32 partition H2D."
    );
    m.def(
        "flat_pub_slices",
        &flat_pub_slices_py,
        nb::arg("bucket_size"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for BeliefSearchPool flat_pub "
        "H2D."
    );
    m.def(
        "flat_part4_slices",
        &flat_part4_slices_py,
        nb::arg("b_h"),
        nb::arg("b_o0"),
        nb::arg("b_o1"),
        nb::arg("b_o2"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for 4-bucket flat 1D u32 H2D."
    );
    m.def(
        "flat_boot_slices",
        &flat_boot_slices_py,
        nb::arg("bsz"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for flat 1D u32 Stage-2 boot "
        "H2D."
    );
    m.def(
        "flat_raw_k_slices",
        &flat_raw_k_slices_py,
        nb::arg("K"),
        nb::arg("Bc"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for flat 1D u32 K-step "
        "RolloutRawStep H2D."
    );
    m.def(
        "eps_flat_slices",
        &eps_flat_slices_py,
        nb::arg("bsz"),
        nb::arg("max_ev"),
        nb::arg("max_tr"),
        nb::arg("max_act"),
        nb::arg("rel_attr_only") = true,
        "Compute exact 128-element-aligned (start, end) slices for dtype-pure flat 1D Epsilon H2D."
    );

    nb::class_<MahCuTpuPool>(m, "MahCuTpuPool")
        .def(
            nb::init<
                const std::string&,
                int,
                int,
                int,
                std::uint64_t,
                int,
                int,
                bool,
                int,
                bool,
                bool,
                int,
                bool>(),
            nb::arg("tables_dir"),
            nb::arg("batch_per_cohort"),
            nb::arg("num_cohorts") = 2,
            nb::arg("num_threads") = 0,
            nb::arg("seed") = 1ULL,
            nb::arg("rank") = 0,
            nb::arg("tc_mult") = 16,
            nb::arg("privq_factorization_a") = false,
            nb::arg("crn_group") = 1,
            nb::arg("fork_per_seat_draw_queues") = true,
            nb::arg("enable_aivat_vr2") = false,
            nb::arg("wire_version") = mahcu::kWireVersionV72,
            nb::arg("packed_tok_pub") = false
        )
        .def(
            "reset_cohort",
            [](MahCuTpuPool& self,
               int cohort,
               bool encode_priv,
               bool skip_compact,
               bool encode_belief) {
                nb::gil_scoped_release release;
                self.reset_cohort(cohort, encode_priv, skip_compact, encode_belief);
            },
            nb::arg("cohort"),
            nb::arg("encode_priv") = true,
            nb::arg("skip_compact") = false,
            nb::arg("encode_belief") = true
        )
        .def(
            "reset_eval_quads",
            [](MahCuTpuPool& self,
               int cohort,
               std::uint64_t eval_seed,
               std::uint64_t quad_offset,
               bool encode_priv,
               bool skip_compact,
               bool swap_seats,
               bool indep_dir_seeds) {
                nb::gil_scoped_release release;
                self.reset_eval_quads(
                    cohort,
                    eval_seed,
                    quad_offset,
                    encode_priv,
                    skip_compact,
                    swap_seats,
                    indep_dir_seeds
                );
            },
            nb::arg("cohort"),
            nb::arg("eval_seed"),
            nb::arg("quad_offset") = 0ULL,
            nb::arg("encode_priv") = false,
            nb::arg("skip_compact") = false,
            nb::arg("swap_seats") = false,
            nb::arg("indep_dir_seeds") = true
        )
        .def(
            "reset_cohort_from_kyoku_specs",
            [](MahCuTpuPool& self,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   round_idx,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> honba,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   riichi_sticks,
               nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>
                   scores_4,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   init_dealer,
               nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> seeds,
               bool encode_priv,
               bool skip_compact,
               bool scores_in_pts) {
                const int b = self.batch_per_cohort();
                if (static_cast<int>(round_idx.shape(0)) != b ||
                    static_cast<int>(honba.shape(0)) != b ||
                    static_cast<int>(riichi_sticks.shape(0)) != b ||
                    static_cast<int>(scores_4.shape(0)) != b ||
                    static_cast<int>(init_dealer.shape(0)) != b ||
                    static_cast<int>(seeds.shape(0)) != b) {
                    throw std::invalid_argument(
                        "reset_cohort_from_kyoku_specs: all spec arrays must have length "
                        "batch_per_cohort"
                    );
                }
                MahCuTpuPool::KyokuSpecArrays specs{};
                specs.round_idx = round_idx.data();
                specs.honba = honba.data();
                specs.riichi_sticks = riichi_sticks.data();
                specs.scores_4 = scores_4.data();
                specs.init_dealer = init_dealer.data();
                specs.seeds = seeds.data();
                specs.scores_in_pts = scores_in_pts;
                nb::gil_scoped_release release;
                self.reset_cohort_from_kyoku_specs(cohort, specs, encode_priv, skip_compact);
            },
            nb::arg("cohort"),
            nb::arg("round_idx"),
            nb::arg("honba"),
            nb::arg("riichi_sticks"),
            nb::arg("scores_4"),
            nb::arg("init_dealer"),
            nb::arg("seeds"),
            nb::arg("encode_priv") = false,
            nb::arg("skip_compact") = true,
            nb::arg("scores_in_pts") = false
        )
        .def(
            "reset_lanes_from_kyoku_specs",
            [](MahCuTpuPool& self,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   lane_ids,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   round_idx,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> honba,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   riichi_sticks,
               nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>
                   scores_4,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   init_dealer,
               nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> seeds,
               bool encode_priv,
               bool skip_compact,
               bool scores_in_pts) {
                const int n = static_cast<int>(lane_ids.shape(0));
                if (static_cast<int>(round_idx.shape(0)) != n ||
                    static_cast<int>(honba.shape(0)) != n ||
                    static_cast<int>(riichi_sticks.shape(0)) != n ||
                    static_cast<int>(scores_4.shape(0)) != n ||
                    static_cast<int>(init_dealer.shape(0)) != n ||
                    static_cast<int>(seeds.shape(0)) != n) {
                    throw std::invalid_argument(
                        "reset_lanes_from_kyoku_specs: all spec arrays must match lane_ids length"
                    );
                }
                MahCuTpuPool::KyokuSpecArrays specs{};
                specs.round_idx = round_idx.data();
                specs.honba = honba.data();
                specs.riichi_sticks = riichi_sticks.data();
                specs.scores_4 = scores_4.data();
                specs.init_dealer = init_dealer.data();
                specs.seeds = seeds.data();
                specs.scores_in_pts = scores_in_pts;
                const auto* lid_ptr = lane_ids.data();
                nb::gil_scoped_release release;
                self.reset_lanes_from_kyoku_specs(
                    cohort,
                    lid_ptr,
                    n,
                    specs,
                    encode_priv,
                    skip_compact
                );
            },
            nb::arg("cohort"),
            nb::arg("lane_ids"),
            nb::arg("round_idx"),
            nb::arg("honba"),
            nb::arg("riichi_sticks"),
            nb::arg("scores_4"),
            nb::arg("init_dealer"),
            nb::arg("seeds"),
            nb::arg("encode_priv") = false,
            nb::arg("skip_compact") = true,
            nb::arg("scores_in_pts") = false
        )
        .def(
            "step_and_encode",
            [](MahCuTpuPool& self,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   actions,
               bool encode_priv,
               bool auto_reset,
               bool skip_compact,
               bool stop_at_kyoku,
               bool compute_aivat,
               bool encode_belief,
               bool ch_local_input,
               const nb::object& hero_seat_mask_obj,
               const nb::object& out_step_stats_u32_obj) {
                const int batch = self.batch_per_cohort();
                if (static_cast<int>(actions.shape(0)) != batch) {
                    throw std::invalid_argument("actions length must equal batch_per_cohort");
                }
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hm_hold;
                const auto* hm_ptr = parse_opt_hero_seat_mask(hero_seat_mask_obj, batch, hm_hold);
                nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> st_hold;
                auto* st_ptr = parse_opt_out_step_stats_u32(out_step_stats_u32_obj, st_hold);
                StepStatsOut stats{};
                const auto* ptr = actions.data();
                int actual_tc = 0;
                {
                    nb::gil_scoped_release release;
                    actual_tc = self.step_and_encode(
                        cohort,
                        ptr,
                        encode_priv,
                        auto_reset,
                        skip_compact,
                        stop_at_kyoku,
                        compute_aivat,
                        encode_belief,
                        ch_local_input,
                        hm_ptr,
                        st_ptr != nullptr ? &stats : nullptr
                    );
                }
                if (st_ptr != nullptr) {
                    stats.store_to_u32(st_ptr);
                }
                return actual_tc;
            },
            nb::arg("cohort"),
            nb::arg("actions"),
            nb::arg("encode_priv") = true,
            nb::arg("auto_reset") = true,
            nb::arg("skip_compact") = false,
            nb::arg("stop_at_kyoku") = false,
            nb::arg("compute_aivat") = true,
            nb::arg("encode_belief") = true,
            nb::arg("ch_local_input") = false,
            nb::arg("hero_seat_mask") = nb::none(),
            nb::arg("out_step_stats_u32") = nb::none()
        )
        .def(
            "step_encode_and_pack_flat_u32",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   actions,
               int b_maj,
               int b_min,
               const nb::object& seat_is_minor_obj,
               bool encode_priv,
               bool auto_reset,
               bool skip_compact,
               bool stop_at_kyoku,
               bool compute_aivat,
               bool encode_belief,
               int stage_buf_slot,
               int stage_k_slot,
               int stage_k_steps,
               bool skip_belief_targets,
               const nb::object& comb_out_obj,
               bool ch_local_input,
               const nb::object& replacement_seat_is_minor_obj,
               const nb::object& hero_seat_mask_obj,
               const nb::object& out_step_stats_u32_obj,
               const nb::object& out_ev_trunc_cnt_obj) {
                const int batch = pool.batch_per_cohort();
                if (static_cast<int>(actions.shape(0)) != batch) {
                    throw std::invalid_argument("actions length must equal batch_per_cohort");
                }
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> sm_hold;
                bool per_seat = false;
                const auto* sm_ptr =
                    parse_opt_seat_is_minor(seat_is_minor_obj, batch, sm_hold, per_seat);
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> rsm_hold;
                const auto* rsm_ptr = parse_opt_replacement_seat_is_minor(
                    replacement_seat_is_minor_obj,
                    batch,
                    sm_ptr != nullptr,
                    per_seat,
                    rsm_hold
                );
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hm_hold;
                const auto* hm_ptr = parse_opt_hero_seat_mask(hero_seat_mask_obj, batch, hm_hold);
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> comb_hold;
                auto* comb_ptr = parse_opt_comb_out(comb_out_obj, batch, comb_hold);
                nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> st_hold;
                auto* st_ptr = parse_opt_out_step_stats_u32(out_step_stats_u32_obj, st_hold);
                const bool want_stats = (st_ptr != nullptr) || (!out_ev_trunc_cnt_obj.is_none());
                StepStatsOut stats{};
                const auto* act_ptr = actions.data();
                const StepEncodeOpts opts{
                    encode_priv,
                    auto_reset,
                    skip_compact,
                    stop_at_kyoku,
                    compute_aivat,
                    encode_belief,
                    ch_local_input
                };
                const RawKStageSpec stage{
                    stage_buf_slot,
                    stage_k_slot,
                    stage_k_steps,
                    skip_belief_targets
                };
                StepPackFlatResult res{};
                {
                    nb::gil_scoped_release release;
                    res = pool.step_encode_and_pack_flat_u32(
                        cohort,
                        act_ptr,
                        sm_ptr,
                        per_seat,
                        b_maj,
                        b_min,
                        opts,
                        stage,
                        comb_ptr,
                        rsm_ptr,
                        hm_ptr,
                        want_stats ? &stats : nullptr
                    );
                }
                if (st_ptr != nullptr) {
                    stats.store_to_u32(st_ptr);
                }
                write_opt_ev_trunc_cnt(out_ev_trunc_cnt_obj, stats.ev_trunc_cnt);
                auto& fb = *res.fb;
                const std::size_t tw = fb.layout.total_words;
                const std::size_t bm = static_cast<std::size_t>(b_maj);
                const std::size_t bn = static_cast<std::size_t>(b_min);
                return nb::make_tuple(
                    nb::int_(res.actual_tc),
                    view_nd_or_empty(fb.flat_u32, {tw}),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd_or_empty(fb.maj_gids, {bm}),
                    view_nd_or_empty(fb.min_gids, {bn})
                );
            },
            nb::arg("cohort"),
            nb::arg("actions"),
            nb::arg("b_maj"),
            nb::arg("b_min"),
            nb::arg("seat_is_minor") = nb::none(),
            nb::arg("encode_priv") = true,
            nb::arg("auto_reset") = true,
            nb::arg("skip_compact") = true,
            nb::arg("stop_at_kyoku") = false,
            nb::arg("compute_aivat") = true,
            nb::arg("encode_belief") = true,
            nb::arg("stage_buf_slot") = -1,
            nb::arg("stage_k_slot") = 0,
            nb::arg("stage_k_steps") = 0,
            nb::arg("skip_belief_targets") = false,
            nb::arg("comb_out") = nb::none(),
            nb::arg("ch_local_input") = false,
            nb::arg("replacement_seat_is_minor") = nb::none(),
            nb::arg("hero_seat_mask") = nb::none(),
            nb::arg("out_step_stats_u32") = nb::none(),
            nb::arg("out_ev_trunc_cnt") = nb::none()
        )
        .def(
            "step_encode_and_pack_flat_split",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   actions,
               int b_maj,
               int b_min,
               const nb::object& seat_is_minor_obj,
               bool encode_priv,
               bool auto_reset,
               bool skip_compact,
               bool stop_at_kyoku,
               bool compute_aivat,
               bool encode_belief,
               int stage_buf_slot,
               int stage_k_slot,
               int stage_k_steps,
               bool skip_belief_targets,
               const nb::object& comb_out_obj,
               bool ch_local_input,
               const nb::object& replacement_seat_is_minor_obj,
               const nb::object& hero_seat_mask_obj,
               const nb::object& out_step_stats_u32_obj,
               const nb::object& out_ev_trunc_cnt_obj) {
                const int batch = pool.batch_per_cohort();
                if (static_cast<int>(actions.shape(0)) != batch) {
                    throw std::invalid_argument("actions length must equal batch_per_cohort");
                }
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> sm_hold;
                bool per_seat = false;
                const auto* sm_ptr =
                    parse_opt_seat_is_minor(seat_is_minor_obj, batch, sm_hold, per_seat);
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> rsm_hold;
                const auto* rsm_ptr = parse_opt_replacement_seat_is_minor(
                    replacement_seat_is_minor_obj,
                    batch,
                    sm_ptr != nullptr,
                    per_seat,
                    rsm_hold
                );
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hm_hold;
                const auto* hm_ptr = parse_opt_hero_seat_mask(hero_seat_mask_obj, batch, hm_hold);
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> comb_hold;
                auto* comb_ptr = parse_opt_comb_out(comb_out_obj, batch, comb_hold);
                nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> st_hold;
                auto* st_ptr = parse_opt_out_step_stats_u32(out_step_stats_u32_obj, st_hold);
                const bool want_stats = (st_ptr != nullptr) || (!out_ev_trunc_cnt_obj.is_none());
                StepStatsOut stats{};
                const auto* act_ptr = actions.data();
                const StepEncodeOpts opts{
                    encode_priv,
                    auto_reset,
                    skip_compact,
                    stop_at_kyoku,
                    compute_aivat,
                    encode_belief,
                    ch_local_input
                };
                const RawKStageSpec stage{
                    stage_buf_slot,
                    stage_k_slot,
                    stage_k_steps,
                    skip_belief_targets
                };
                StepPackFlatSplitResult res{};
                {
                    nb::gil_scoped_release release;
                    res = pool.step_encode_and_pack_flat_split(
                        cohort,
                        act_ptr,
                        sm_ptr,
                        per_seat,
                        b_maj,
                        b_min,
                        opts,
                        stage,
                        comb_ptr,
                        rsm_ptr,
                        hm_ptr,
                        want_stats ? &stats : nullptr
                    );
                }
                if (st_ptr != nullptr) {
                    stats.store_to_u32(st_ptr);
                }
                write_opt_ev_trunc_cnt(out_ev_trunc_cnt_obj, stats.ev_trunc_cnt);
                auto& fb = *res.view.fb;
                const std::size_t bm = static_cast<std::size_t>(b_maj);
                const std::size_t bn = static_cast<std::size_t>(b_min);
                return nb::make_tuple(
                    nb::int_(res.actual_tc),
                    view_shared_nd_or_empty(
                        res.view.bf16_u16,
                        fb.flat_u32.owner,
                        {res.view.bf16_u16_len}
                    ),
                    view_shared_nd_or_empty(
                        res.view.tail_u32,
                        fb.flat_u32.owner,
                        {res.view.tail_u32_len}
                    ),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd_or_empty(fb.maj_gids, {bm}),
                    view_nd_or_empty(fb.min_gids, {bn})
                );
            },
            nb::arg("cohort"),
            nb::arg("actions"),
            nb::arg("b_maj"),
            nb::arg("b_min"),
            nb::arg("seat_is_minor") = nb::none(),
            nb::arg("encode_priv") = true,
            nb::arg("auto_reset") = true,
            nb::arg("skip_compact") = true,
            nb::arg("stop_at_kyoku") = false,
            nb::arg("compute_aivat") = true,
            nb::arg("encode_belief") = true,
            nb::arg("stage_buf_slot") = -1,
            nb::arg("stage_k_slot") = 0,
            nb::arg("stage_k_steps") = 0,
            nb::arg("skip_belief_targets") = false,
            nb::arg("comb_out") = nb::none(),
            nb::arg("ch_local_input") = false,
            nb::arg("replacement_seat_is_minor") = nb::none(),
            nb::arg("hero_seat_mask") = nb::none(),
            nb::arg("out_step_stats_u32") = nb::none(),
            nb::arg("out_ev_trunc_cnt") = nb::none()
        )
        .def(
            "step_encode_and_pack_flat_3opp_split",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   actions,
               int b_h,
               int b_o0,
               int b_o1,
               int b_o2,
               nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>
                   seat_opp_slot,
               const nb::object& default_palette_obj,
               bool encode_priv,
               bool auto_reset,
               bool skip_compact,
               bool stop_at_kyoku,
               bool compute_aivat,
               bool encode_belief,
               int stage_buf_slot,
               int stage_k_slot,
               int stage_k_steps,
               bool skip_belief_targets,
               const nb::object& comb_out_obj,
               bool ch_local_input,
               const nb::object& replacement_seat_opp_slot_obj,
               const nb::object& hero_seat_mask_obj,
               const nb::object& out_step_stats_u32_obj,
               const nb::object& out_ev_trunc_cnt_obj,
               const nb::object& out_bucket_id_u8_obj,
               const nb::object& out_seat_slot_i32_obj) {
                const int batch = pool.batch_per_cohort();
                if (static_cast<int>(actions.shape(0)) != batch) {
                    throw std::invalid_argument("actions length must equal batch_per_cohort");
                }
                if (static_cast<int>(seat_opp_slot.shape(0)) != batch) {
                    throw std::invalid_argument(
                        "seat_opp_slot shape must be (batch_per_cohort, 4)"
                    );
                }
                nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>
                    repl_hold;
                const auto* repl_ptr = parse_opt_seat_opp_slot(
                    replacement_seat_opp_slot_obj,
                    batch,
                    "replacement_seat_opp_slot",
                    repl_hold
                );
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hm_hold;
                const auto* hm_ptr = parse_opt_hero_seat_mask(hero_seat_mask_obj, batch, hm_hold);
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> comb_hold;
                auto* comb_ptr = parse_opt_comb_out(comb_out_obj, batch, comb_hold);
                nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> st_hold;
                auto* st_ptr = parse_opt_out_step_stats_u32(out_step_stats_u32_obj, st_hold);
                nb::ndarray<std::uint8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> bid_hold;
                auto* bid_ptr =
                    parse_opt_out_u8_1d(out_bucket_id_u8_obj, batch, "out_bucket_id_u8", bid_hold);
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> ss_hold;
                auto* ss_ptr = parse_opt_out_i32_1d(
                    out_seat_slot_i32_obj,
                    batch,
                    "out_seat_slot_i32",
                    ss_hold
                );
                const bool want_stats = (st_ptr != nullptr) || (!out_ev_trunc_cnt_obj.is_none());
                StepStatsOut stats{};
                StepPack3OppArgs args{};
                args.actions_ext = actions.data();
                args.seat_opp_slot = seat_opp_slot.data();
                args.replacement_seat_opp_slot = repl_ptr;
                args.default_palette = parse_opt_default_palette(default_palette_obj);
                args.b_h = b_h;
                args.b_o0 = b_o0;
                args.b_o1 = b_o1;
                args.b_o2 = b_o2;
                args.step_opts = StepEncodeOpts{
                    encode_priv,
                    auto_reset,
                    skip_compact,
                    stop_at_kyoku,
                    compute_aivat,
                    encode_belief,
                    ch_local_input
                };
                args.stage =
                    RawKStageSpec{stage_buf_slot, stage_k_slot, stage_k_steps, skip_belief_targets};
                args.comb_out = comb_ptr;
                args.hero_seat_mask = hm_ptr;
                args.out_stats = want_stats ? &stats : nullptr;
                args.out_bucket_id_u8 = bid_ptr;
                args.out_seat_slot_i32 = ss_ptr;

                StepPackFlat4SplitResult res{};
                {
                    nb::gil_scoped_release release;
                    res = pool.step_encode_and_pack_flat_3opp_split(cohort, args);
                }
                if (st_ptr != nullptr) {
                    stats.store_to_u32(st_ptr);
                }
                write_opt_ev_trunc_cnt(out_ev_trunc_cnt_obj, stats.ev_trunc_cnt);
                auto& fb = *res.view.fb;
                return nb::make_tuple(
                    nb::int_(res.actual_tc),
                    view_shared_nd_or_empty(
                        res.view.bf16_u16,
                        fb.flat_u32.owner,
                        {res.view.bf16_u16_len}
                    ),
                    view_shared_nd_or_empty(
                        res.view.tail_u32,
                        fb.flat_u32.owner,
                        {res.view.tail_u32_len}
                    ),
                    view_nd(fb.counts, {4U}),
                    nb::bool_(fb.last_overflow),
                    nb::make_tuple(
                        nb::int_(res.b_slots[0]),
                        nb::int_(res.b_slots[1]),
                        nb::int_(res.b_slots[2])
                    ),
                    nb::int_(res.n_strag),
                    view_nd_or_empty(fb.gids[0], {static_cast<std::size_t>(b_h)}),
                    view_nd_or_empty(fb.gids[1], {static_cast<std::size_t>(b_o0)}),
                    view_nd_or_empty(fb.gids[2], {static_cast<std::size_t>(b_o1)}),
                    view_nd_or_empty(fb.gids[3], {static_cast<std::size_t>(b_o2)})
                );
            },
            nb::arg("cohort"),
            nb::arg("actions"),
            nb::arg("b_h"),
            nb::arg("b_o0"),
            nb::arg("b_o1"),
            nb::arg("b_o2"),
            nb::arg("seat_opp_slot"),
            nb::arg("default_palette") = nb::none(),
            nb::arg("encode_priv") = true,
            nb::arg("auto_reset") = true,
            nb::arg("skip_compact") = true,
            nb::arg("stop_at_kyoku") = false,
            nb::arg("compute_aivat") = true,
            nb::arg("encode_belief") = true,
            nb::arg("stage_buf_slot") = -1,
            nb::arg("stage_k_slot") = 0,
            nb::arg("stage_k_steps") = 0,
            nb::arg("skip_belief_targets") = false,
            nb::arg("comb_out") = nb::none(),
            nb::arg("ch_local_input") = false,
            nb::arg("replacement_seat_opp_slot") = nb::none(),
            nb::arg("hero_seat_mask") = nb::none(),
            nb::arg("out_step_stats_u32") = nb::none(),
            nb::arg("out_ev_trunc_cnt") = nb::none(),
            nb::arg("out_bucket_id_u8") = nb::none(),
            nb::arg("out_seat_slot_i32") = nb::none()
        )
        .def(
            "encode_priv_only",
            [](MahCuTpuPool& self, int cohort, bool encode_belief) {
                nb::gil_scoped_release release;
                self.encode_priv_only(cohort, encode_belief);
            },
            nb::arg("cohort"),
            nb::arg("encode_belief") = true
        )
        .def(
            "clone_crn_pairs",
            [](MahCuTpuPool& self,
               int src_cohort,
               int dst_cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   src_indices,
               std::uint64_t pair_seed_base,
               bool skip_compact,
               const nb::object& per_seat_draw_queues) {
                const int n_pairs = static_cast<int>(src_indices.shape(0));
                const auto* ptr = src_indices.data();
                const int ps_mode =
                    parse_optional_tri_bool(per_seat_draw_queues, "per_seat_draw_queues");
                nb::gil_scoped_release release;
                self.clone_crn_pairs(
                    src_cohort,
                    dst_cohort,
                    ptr,
                    n_pairs,
                    pair_seed_base,
                    skip_compact,
                    ps_mode
                );
            },
            nb::arg("src_cohort"),
            nb::arg("dst_cohort"),
            nb::arg("src_indices"),
            nb::arg("pair_seed_base"),
            nb::arg("skip_compact") = false,
            nb::arg("per_seat_draw_queues") = nb::none()
        )
        .def(
            "clear_fork_snaps",
            [](MahCuTpuPool& self) {
                self.clear_fork_snaps();
            }
        )
        .def(
            "save_fork_snaps",
            [](MahCuTpuPool& self,
               int src_cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   src_indices,
               int dst_offset,
               int tick_meta) {
                const int cnt = static_cast<int>(src_indices.shape(0));
                const auto* ptr = src_indices.data();
                nb::gil_scoped_release release;
                self.save_fork_snaps(src_cohort, ptr, dst_offset, cnt, tick_meta);
            },
            nb::arg("src_cohort"),
            nb::arg("src_indices"),
            nb::arg("dst_offset"),
            nb::arg("tick_meta") = -1
        )
        .def(
            "get_fork_snap_live_walls",
            [](const MahCuTpuPool& self, int count) {
                const auto& src = self.fork_snap_live_walls();
                const std::size_t total = src.size();
                const std::size_t n = (count < 0) ? total : static_cast<std::size_t>(count);
                if (n > total) {
                    throw std::out_of_range(
                        "get_fork_snap_live_walls: count exceeds buffered snapshot count"
                    );
                }
                auto* data = new std::int32_t[std::max<std::size_t>(1U, n)];
                if (n > 0U) {
                    std::memcpy(data, src.data(), n * sizeof(std::int32_t));
                }
                nb::capsule owner(data, [](void* p) noexcept {
                    delete[] static_cast<std::int32_t*>(p);
                });
                const std::size_t shape[1] = {n};
                return nb::ndarray<nb::numpy, std::int32_t>(data, 1U, shape, owner);
            },
            nb::arg("count") = -1
        )
        .def(
            "get_fork_snap_meta",
            [](const MahCuTpuPool& self, int count) {
                const auto& src = self.fork_snap_meta();
                const std::size_t total = src.size() / 4U;
                const std::size_t n = (count < 0) ? total : static_cast<std::size_t>(count);
                if (n > total) {
                    throw std::out_of_range(
                        "get_fork_snap_meta: count exceeds buffered snapshot count"
                    );
                }
                const std::size_t elems = n * 4U;
                auto* data = new std::int32_t[std::max<std::size_t>(1U, elems)];
                if (elems > 0U) {
                    std::memcpy(data, src.data(), elems * sizeof(std::int32_t));
                }
                nb::capsule owner(data, [](void* p) noexcept {
                    delete[] static_cast<std::int32_t*>(p);
                });
                const std::size_t shape[2] = {n, 4U};
                return nb::ndarray<nb::numpy, std::int32_t>(data, 2U, shape, owner);
            },
            nb::arg("count") = -1
        )
        .def(
            "materialize_crn_forks",
            [](MahCuTpuPool& self,
               int dst_cohort,
               int num_pairs,
               std::uint64_t pair_seed_base,
               bool encode_priv,
               int src_pair_offset,
               bool skip_compact,
               const nb::object& per_seat_draw_queues,
               bool encode_belief) {
                const int ps_mode =
                    parse_optional_tri_bool(per_seat_draw_queues, "per_seat_draw_queues");
                nb::gil_scoped_release release;
                self.materialize_crn_forks(
                    dst_cohort,
                    num_pairs,
                    pair_seed_base,
                    encode_priv,
                    src_pair_offset,
                    skip_compact,
                    ps_mode,
                    encode_belief
                );
            },
            nb::arg("dst_cohort"),
            nb::arg("num_pairs"),
            nb::arg("pair_seed_base"),
            nb::arg("encode_priv") = true,
            nb::arg("src_pair_offset") = 0,
            nb::arg("skip_compact") = false,
            nb::arg("per_seat_draw_queues") = nb::none(),
            nb::arg("encode_belief") = true
        )
        .def(
            "materialize_crn_forks_indexed",
            [](MahCuTpuPool& self,
               int dst_cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   snap_indices,
               int k_branches,
               std::uint64_t pair_seed_base,
               bool encode_priv,
               bool skip_compact,
               const nb::object& per_seat_draw_queues,
               bool encode_belief) {
                const int num_roots = static_cast<int>(snap_indices.shape(0));
                const auto* ptr = snap_indices.data();
                const int ps_mode =
                    parse_optional_tri_bool(per_seat_draw_queues, "per_seat_draw_queues");
                nb::gil_scoped_release release;
                self.materialize_crn_forks_indexed(
                    dst_cohort,
                    ptr,
                    num_roots,
                    k_branches,
                    pair_seed_base,
                    encode_priv,
                    skip_compact,
                    ps_mode,
                    encode_belief
                );
            },
            nb::arg("dst_cohort"),
            nb::arg("snap_indices"),
            nb::arg("k_branches"),
            nb::arg("pair_seed_base"),
            nb::arg("encode_priv") = true,
            nb::arg("skip_compact") = false,
            nb::arg("per_seat_draw_queues") = nb::none(),
            nb::arg("encode_belief") = true
        )
        .def(
            "materialize_imag_deals",
            [](MahCuTpuPool& self,
               int cohort,
               int imag_deal_m,
               std::uint64_t seed,
               bool include_real,
               bool only_kyoku_done,
               const nb::object& antithetic) {
                const int anti_mode = parse_optional_tri_bool(antithetic, "antithetic");
                std::unique_ptr<ImagDealBatch> batch;
                {
                    nb::gil_scoped_release release;
                    batch = self.materialize_imag_deals(
                        cohort,
                        imag_deal_m,
                        seed,
                        include_real,
                        only_kyoku_done,
                        false,
                        anti_mode
                    );
                }
                return imag_deal_batch_to_dict(*batch);
            },
            nb::arg("cohort"),
            nb::arg("imag_deal_m") = 4,
            nb::arg("seed") = 1ULL,
            nb::arg("include_real") = false,
            nb::arg("only_kyoku_done") = true,
            nb::arg("antithetic") = nb::none()
        )
        .def(
            "clear_imag_deals",
            [](MahCuTpuPool& self) {
                self.clear_imag_deals();
            }
        )
        .def(
            "capture_imag_deals",
            [](MahCuTpuPool& self, int cohort, int tick_meta) {
                nb::gil_scoped_release release;
                return self.capture_imag_deals(cohort, tick_meta);
            },
            nb::arg("cohort"),
            nb::arg("tick_meta") = -1
        )
        .def(
            "materialize_captured_imag_deals",
            [](MahCuTpuPool& pool,
               int imag_deal_m,
               std::uint64_t seed,
               bool include_real,
               const nb::object& antithetic) {
                const int anti_mode = parse_optional_tri_bool(antithetic, "antithetic");
                ImagDealBatch* raw = nullptr;
                {
                    nb::gil_scoped_release release;
                    raw = &pool.materialize_captured_imag_deals(
                        imag_deal_m,
                        seed,
                        include_real,
                        false,
                        anti_mode
                    );
                }
                return imag_deal_batch_to_dict(*raw);
            },
            nb::arg("imag_deal_m") = 4,
            nb::arg("seed") = 1ULL,
            nb::arg("include_real") = true,
            nb::arg("antithetic") = nb::none()
        )
        .def(
            "set_imag_deal_anti",
            [](MahCuTpuPool& self, bool on) {
                self.set_imag_deal_anti(on);
            },
            nb::arg("on")
        )
        .def(
            "set_aivat_v28",
            [](MahCuTpuPool& self, bool on, const std::string& vgrp_path) {
                nb::gil_scoped_release release;
                self.set_aivat_v28(on, vgrp_path);
            },
            nb::arg("on"),
            nb::arg("vgrp_path") = ""
        )
        .def(
            "set_aivat_u4",
            [](MahCuTpuPool& self, const nb::object& u4_obj) {
                bool parsed_nd = false;
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> arr;
                try {
                    arr = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(u4_obj);
                    parsed_nd = true;
                } catch (const nb::cast_error&) {
                    parsed_nd = false;
                }
                if (parsed_nd) {
                    const auto dt = arr.dtype();
                    const bool is_f32 =
                        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) &&
                         dt.bits == 32U);
                    const bool is_f64 =
                        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) &&
                         dt.bits == 64U);
                    if (!is_f32 && !is_f64) {
                        throw std::invalid_argument(
                            "set_aivat_u4: ndarray must have float32 or float64 dtype"
                        );
                    }
                    auto read_f = [&](std::size_t idx) -> float {
                        return is_f32
                            ? static_cast<const float*>(arr.data())[idx]
                            : static_cast<float>(static_cast<const double*>(arr.data())[idx]);
                    };
                    if (arr.ndim() == 1U && arr.shape(0) == 4U) {
                        float u4[4];
                        for (std::size_t r = 0; r < 4U; ++r) {
                            u4[r] = read_f(r);
                        }
                        self.set_aivat_u4(u4);
                        return;
                    }
                    if (arr.ndim() == 2U && arr.shape(0) == 4U && arr.shape(1) == 4U) {
                        float u4_4x4[4][4];
                        for (std::size_t s = 0; s < 4U; ++s) {
                            for (std::size_t r = 0; r < 4U; ++r) {
                                u4_4x4[s][r] = read_f(s * 4U + r);
                            }
                        }
                        self.set_aivat_u4_per_seat(u4_4x4);
                        return;
                    }
                    throw std::invalid_argument("set_aivat_u4: expected shape (4,) or (4, 4)");
                }
                std::vector<float> flat;
                for (nb::handle item : u4_obj) {
                    try {
                        flat.push_back(nb::cast<float>(item));
                    } catch (const nb::cast_error&) {
                        for (nb::handle sub : item) {
                            flat.push_back(nb::cast<float>(sub));
                        }
                    }
                }
                if (flat.size() == 4U) {
                    self.set_aivat_u4(flat.data());
                } else if (flat.size() == 16U) {
                    float u4_4x4[4][4];
                    std::memcpy(u4_4x4, flat.data(), 16U * sizeof(float));
                    self.set_aivat_u4_per_seat(u4_4x4);
                } else {
                    throw std::invalid_argument(
                        "set_aivat_u4: expected 4 floats or 4x4 sequence of floats"
                    );
                }
            },
            nb::arg("u4")
        )
        .def(
            "set_emit_draw_cv37",
            [](MahCuTpuPool& self, bool on) {
                nb::gil_scoped_release release;
                self.set_emit_draw_cv37(on);
            },
            nb::arg("on")
        )
        .def(
            "views",
            [](MahCuTpuPool& pool, int cohort) {
                return get_cohort_views(pool, cohort);
            },
            nb::arg("cohort")
        )
        .def(
            "pack_partitioned_step",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> use_minor,
               int b_maj,
               int b_min,
               bool include_tok96) {
                const auto* ptr = require_u8_mask(use_minor, pool.batch_per_cohort(), "use_minor");
                {
                    nb::gil_scoped_release release;
                    pool.pack_partitioned_step(cohort, ptr, b_maj, b_min, include_tok96);
                }
                return get_partition_views(pool, cohort);
            },
            nb::arg("cohort"),
            nb::arg("use_minor"),
            nb::arg("b_maj"),
            nb::arg("b_min"),
            nb::arg("include_tok96") = true
        )
        .def(
            "pack_rollout_step_flat_u32",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> use_minor,
               int b_maj,
               int b_min) {
                const auto* ptr = require_u8_mask(use_minor, pool.batch_per_cohort(), "use_minor");
                FlatPartBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &pool.pack_rollout_step_flat_u32(cohort, ptr, b_maj, b_min);
                }
                auto& fb = *fb_ptr;
                const std::size_t tw = fb.layout.total_words;
                const std::size_t bm = static_cast<std::size_t>(b_maj);
                const std::size_t bn = static_cast<std::size_t>(b_min);
                return nb::make_tuple(
                    view_nd(fb.flat_u32, {tw}),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd(fb.maj_gids, {bm}),
                    view_nd(fb.min_gids, {bn})
                );
            },
            nb::arg("cohort"),
            nb::arg("use_minor"),
            nb::arg("b_maj"),
            nb::arg("b_min")
        )
        .def(
            "pack_rollout_step_flat_3opp_u32",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> bucket_id_u8,
               int b_h,
               int b_o0,
               int b_o1,
               int b_o2) {
                const auto* ptr =
                    require_u8_mask(bucket_id_u8, pool.batch_per_cohort(), "bucket_id_u8");
                FlatPart4Buffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr =
                        &pool.pack_rollout_step_flat_3opp_u32(cohort, ptr, b_h, b_o0, b_o1, b_o2);
                }
                auto& fb = *fb_ptr;
                const std::size_t tw = fb.layout.total_words;
                return nb::make_tuple(
                    view_nd_or_empty(fb.flat_u32, {tw}),
                    view_nd(fb.counts, {4U}),
                    nb::bool_(fb.last_overflow),
                    view_nd_or_empty(fb.gids[0], {static_cast<std::size_t>(b_h)}),
                    view_nd_or_empty(fb.gids[1], {static_cast<std::size_t>(b_o0)}),
                    view_nd_or_empty(fb.gids[2], {static_cast<std::size_t>(b_o1)}),
                    view_nd_or_empty(fb.gids[3], {static_cast<std::size_t>(b_o2)})
                );
            },
            nb::arg("cohort"),
            nb::arg("bucket_id_u8"),
            nb::arg("b_h"),
            nb::arg("b_o0"),
            nb::arg("b_o1"),
            nb::arg("b_o2")
        )
        .def(
            "pack_and_stage_flat_u32",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> use_minor,
               int b_maj,
               int b_min,
               int stage_buf_slot,
               int stage_k_slot,
               int stage_k_steps,
               bool skip_belief_targets,
               const nb::object& comb_out_obj) {
                const int batch = pool.batch_per_cohort();
                const auto* ptr = require_u8_mask(use_minor, batch, "use_minor");
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> comb_hold;
                auto* comb_ptr = parse_opt_comb_out(comb_out_obj, batch, comb_hold);
                const RawKStageSpec stage{
                    stage_buf_slot,
                    stage_k_slot,
                    stage_k_steps,
                    skip_belief_targets
                };
                FlatPartBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr =
                        &pool.pack_and_stage_flat_u32(cohort, ptr, b_maj, b_min, stage, comb_ptr);
                }
                auto& fb = *fb_ptr;
                const std::size_t tw = fb.layout.total_words;
                const std::size_t bm = static_cast<std::size_t>(b_maj);
                const std::size_t bn = static_cast<std::size_t>(b_min);
                return nb::make_tuple(
                    view_nd_or_empty(fb.flat_u32, {tw}),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd_or_empty(fb.maj_gids, {bm}),
                    view_nd_or_empty(fb.min_gids, {bn})
                );
            },
            nb::arg("cohort"),
            nb::arg("use_minor"),
            nb::arg("b_maj"),
            nb::arg("b_min"),
            nb::arg("stage_buf_slot") = -1,
            nb::arg("stage_k_slot") = 0,
            nb::arg("stage_k_steps") = 0,
            nb::arg("skip_belief_targets") = false,
            nb::arg("comb_out") = nb::none()
        )
        .def(
            "pack_and_stage_flat_split",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> use_minor,
               int b_maj,
               int b_min,
               int stage_buf_slot,
               int stage_k_slot,
               int stage_k_steps,
               bool skip_belief_targets,
               const nb::object& comb_out_obj) {
                const int batch = pool.batch_per_cohort();
                const auto* ptr = require_u8_mask(use_minor, batch, "use_minor");
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> comb_hold;
                auto* comb_ptr = parse_opt_comb_out(comb_out_obj, batch, comb_hold);
                const RawKStageSpec stage{
                    stage_buf_slot,
                    stage_k_slot,
                    stage_k_steps,
                    skip_belief_targets
                };
                FlatPartSplitView sv{};
                {
                    nb::gil_scoped_release release;
                    sv = pool.pack_and_stage_flat_split(cohort, ptr, b_maj, b_min, stage, comb_ptr);
                }
                auto& fb = *sv.fb;
                const std::size_t bm = static_cast<std::size_t>(b_maj);
                const std::size_t bn = static_cast<std::size_t>(b_min);
                return nb::make_tuple(
                    view_shared_nd_or_empty(sv.bf16_u16, fb.flat_u32.owner, {sv.bf16_u16_len}),
                    view_shared_nd_or_empty(sv.tail_u32, fb.flat_u32.owner, {sv.tail_u32_len}),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd_or_empty(fb.maj_gids, {bm}),
                    view_nd_or_empty(fb.min_gids, {bn})
                );
            },
            nb::arg("cohort"),
            nb::arg("use_minor"),
            nb::arg("b_maj"),
            nb::arg("b_min"),
            nb::arg("stage_buf_slot") = -1,
            nb::arg("stage_k_slot") = 0,
            nb::arg("stage_k_steps") = 0,
            nb::arg("skip_belief_targets") = false,
            nb::arg("comb_out") = nb::none()
        )
        .def(
            "pack_and_stage_flat_3opp_u32",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> bucket_id_u8,
               int b_h,
               int b_o0,
               int b_o1,
               int b_o2,
               int stage_buf_slot,
               int stage_k_slot,
               int stage_k_steps,
               bool skip_belief_targets,
               const nb::object& comb_out_obj) {
                const int batch = pool.batch_per_cohort();
                const auto* ptr = require_u8_mask(bucket_id_u8, batch, "bucket_id_u8");
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> comb_hold;
                auto* comb_ptr = parse_opt_comb_out(comb_out_obj, batch, comb_hold);
                const RawKStageSpec stage{
                    stage_buf_slot,
                    stage_k_slot,
                    stage_k_steps,
                    skip_belief_targets
                };
                FlatPart4Buffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &pool.pack_and_stage_flat_3opp_u32(
                        cohort,
                        ptr,
                        b_h,
                        b_o0,
                        b_o1,
                        b_o2,
                        stage,
                        comb_ptr
                    );
                }
                auto& fb = *fb_ptr;
                const std::size_t tw = fb.layout.total_words;
                return nb::make_tuple(
                    view_nd_or_empty(fb.flat_u32, {tw}),
                    view_nd(fb.counts, {4U}),
                    nb::bool_(fb.last_overflow),
                    view_nd_or_empty(fb.gids[0], {static_cast<std::size_t>(b_h)}),
                    view_nd_or_empty(fb.gids[1], {static_cast<std::size_t>(b_o0)}),
                    view_nd_or_empty(fb.gids[2], {static_cast<std::size_t>(b_o1)}),
                    view_nd_or_empty(fb.gids[3], {static_cast<std::size_t>(b_o2)})
                );
            },
            nb::arg("cohort"),
            nb::arg("bucket_id_u8"),
            nb::arg("b_h"),
            nb::arg("b_o0"),
            nb::arg("b_o1"),
            nb::arg("b_o2"),
            nb::arg("stage_buf_slot") = -1,
            nb::arg("stage_k_slot") = 0,
            nb::arg("stage_k_steps") = 0,
            nb::arg("skip_belief_targets") = false,
            nb::arg("comb_out") = nb::none()
        )
        .def(
            "pack_and_stage_flat_3opp_split",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> bucket_id_u8,
               int b_h,
               int b_o0,
               int b_o1,
               int b_o2,
               int stage_buf_slot,
               int stage_k_slot,
               int stage_k_steps,
               bool skip_belief_targets,
               const nb::object& comb_out_obj) {
                const int batch = pool.batch_per_cohort();
                const auto* ptr = require_u8_mask(bucket_id_u8, batch, "bucket_id_u8");
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> comb_hold;
                auto* comb_ptr = parse_opt_comb_out(comb_out_obj, batch, comb_hold);
                const RawKStageSpec stage{
                    stage_buf_slot,
                    stage_k_slot,
                    stage_k_steps,
                    skip_belief_targets
                };
                FlatPart4SplitView sv{};
                {
                    nb::gil_scoped_release release;
                    sv = pool.pack_and_stage_flat_3opp_split(
                        cohort,
                        ptr,
                        b_h,
                        b_o0,
                        b_o1,
                        b_o2,
                        stage,
                        comb_ptr
                    );
                }
                auto& fb = *sv.fb;
                return nb::make_tuple(
                    view_shared_nd_or_empty(sv.bf16_u16, fb.flat_u32.owner, {sv.bf16_u16_len}),
                    view_shared_nd_or_empty(sv.tail_u32, fb.flat_u32.owner, {sv.tail_u32_len}),
                    view_nd(fb.counts, {4U}),
                    nb::bool_(fb.last_overflow),
                    view_nd_or_empty(fb.gids[0], {static_cast<std::size_t>(b_h)}),
                    view_nd_or_empty(fb.gids[1], {static_cast<std::size_t>(b_o0)}),
                    view_nd_or_empty(fb.gids[2], {static_cast<std::size_t>(b_o1)}),
                    view_nd_or_empty(fb.gids[3], {static_cast<std::size_t>(b_o2)})
                );
            },
            nb::arg("cohort"),
            nb::arg("bucket_id_u8"),
            nb::arg("b_h"),
            nb::arg("b_o0"),
            nb::arg("b_o1"),
            nb::arg("b_o2"),
            nb::arg("stage_buf_slot") = -1,
            nb::arg("stage_k_slot") = 0,
            nb::arg("stage_k_steps") = 0,
            nb::arg("skip_belief_targets") = false,
            nb::arg("comb_out") = nb::none()
        )
        .def(
            "pack_eval_step_flat_u32",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> use_minor,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> done_mask,
               int b_maj,
               int b_min) {
                const auto* um_ptr =
                    require_u8_mask(use_minor, pool.batch_per_cohort(), "use_minor");
                const auto* dm_ptr =
                    require_u8_mask(done_mask, pool.batch_per_cohort(), "done_mask");
                FlatPartBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &pool.pack_eval_step_flat_u32(cohort, um_ptr, dm_ptr, b_maj, b_min);
                }
                auto& fb = *fb_ptr;
                const std::size_t tw = fb.layout.total_words;
                const std::size_t bm = static_cast<std::size_t>(b_maj);
                const std::size_t bn = static_cast<std::size_t>(b_min);
                return nb::make_tuple(
                    view_nd(fb.flat_u32, {tw}),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd(fb.maj_gids, {bm}),
                    view_nd(fb.min_gids, {bn}),
                    nb::int_(fb.last_n_alive)
                );
            },
            nb::arg("cohort"),
            nb::arg("use_minor"),
            nb::arg("done_mask"),
            nb::arg("b_maj"),
            nb::arg("b_min")
        )
        .def(
            "pack_slice_actor_flat_u32",
            [](MahCuTpuPool& pool, int cohort, int b_len) {
                FlatPartBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &pool.pack_slice_actor_flat_u32(cohort, b_len);
                }
                auto& fb = *fb_ptr;
                const std::size_t tw = fb.layout.total_words;
                return view_nd(fb.flat_u32, {tw});
            },
            nb::arg("cohort"),
            nb::arg("b_len")
        )
        .def(
            "select_tv_capture",
            &select_tv_capture_py,
            nb::arg("cohort"),
            nb::arg("c_tv"),
            nb::arg("p_calib"),
            nb::arg("crn_group"),
            nb::arg("total_lanes"),
            nb::arg("step_seed"),
            nb::arg("hero_mask") = nb::none(),
            nb::arg("uniform_train") = false
        )
        .def(
            "select_tv_capture_into",
            &select_tv_capture_into_py,
            nb::arg("cohort"),
            nb::arg("c_tv"),
            nb::arg("p_calib"),
            nb::arg("crn_group"),
            nb::arg("total_lanes"),
            nb::arg("step_seed"),
            nb::arg("out_game_id"),
            nb::arg("hero_mask") = nb::none(),
            nb::arg("ch_local") = nb::none(),
            nb::arg("out_tok_pub") = nb::none(),
            nb::arg("out_priv_extra") = nb::none(),
            nb::arg("out_events") = nb::none(),
            nb::arg("out_event_lens") = nb::none(),
            nb::arg("out_ch_desc") = nb::none(),
            nb::arg("out_seat") = nb::none(),
            nb::arg("out_weight") = nb::none(),
            nb::arg("out_tok_ext") = nb::none(),
            nb::arg("out_ch_cand_feat") = nb::none(),
            nb::arg("uniform_train") = false,
            nb::arg("out_tok_tile_u32") = nb::none(),
            nb::arg("out_tok_meta_u16") = nb::none()
        )
        .def(
            "select_tv_uniform_into",
            [](const MahCuTpuPool& pool,
               int cohort,
               float c_tv,
               float p_calib,
               int crn_group,
               int total_lanes,
               std::uint64_t step_seed,
               nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> out_game_id,
               const nb::object& hero_mask_obj,
               const nb::object& ch_local_obj,
               const nb::object& out_tok_pub_obj,
               const nb::object& out_priv_extra_obj,
               const nb::object& out_events_obj,
               const nb::object& out_event_lens_obj,
               const nb::object& out_ch_desc_obj,
               const nb::object& out_seat_obj,
               const nb::object& out_weight_obj,
               const nb::object& out_tok_ext_obj,
               const nb::object& out_ch_cand_feat_obj,
               const nb::object& out_tok_tile_u32_obj,
               const nb::object& out_tok_meta_u16_obj) {
                return select_tv_capture_into_py(
                    pool,
                    cohort,
                    c_tv,
                    p_calib,
                    crn_group,
                    total_lanes,
                    step_seed,
                    out_game_id,
                    hero_mask_obj,
                    ch_local_obj,
                    out_tok_pub_obj,
                    out_priv_extra_obj,
                    out_events_obj,
                    out_event_lens_obj,
                    out_ch_desc_obj,
                    out_seat_obj,
                    out_weight_obj,
                    out_tok_ext_obj,
                    out_ch_cand_feat_obj,
                    true,
                    out_tok_tile_u32_obj,
                    out_tok_meta_u16_obj
                );
            },
            nb::arg("cohort"),
            nb::arg("c_tv"),
            nb::arg("p_calib"),
            nb::arg("crn_group"),
            nb::arg("total_lanes"),
            nb::arg("step_seed"),
            nb::arg("out_game_id"),
            nb::arg("hero_mask") = nb::none(),
            nb::arg("ch_local") = nb::none(),
            nb::arg("out_tok_pub") = nb::none(),
            nb::arg("out_priv_extra") = nb::none(),
            nb::arg("out_events") = nb::none(),
            nb::arg("out_event_lens") = nb::none(),
            nb::arg("out_ch_desc") = nb::none(),
            nb::arg("out_seat") = nb::none(),
            nb::arg("out_weight") = nb::none(),
            nb::arg("out_tok_ext") = nb::none(),
            nb::arg("out_ch_cand_feat") = nb::none(),
            nb::arg("out_tok_tile_u32") = nb::none(),
            nb::arg("out_tok_meta_u16") = nb::none()
        )
        .def(
            "init_raw_k_staging",
            [](MahCuTpuPool& self, int k_steps, int num_slots) {
                nb::gil_scoped_release release;
                self.init_raw_k_staging(k_steps, num_slots);
            },
            nb::arg("k_steps"),
            nb::arg("num_slots") = 4
        )
        .def(
            "stage_raw_tick",
            [](MahCuTpuPool& self,
               int cohort,
               int buf_slot,
               int tick_in_k,
               int k_steps,
               bool skip_belief_targets) {
                nb::gil_scoped_release release;
                self.stage_raw_tick(cohort, buf_slot, tick_in_k, k_steps, skip_belief_targets);
            },
            nb::arg("cohort"),
            nb::arg("buf_slot"),
            nb::arg("tick_in_k"),
            nb::arg("k_steps") = 0,
            nb::arg("skip_belief_targets") = false
        )
        .def(
            "get_raw_k_flat_u32",
            [](MahCuTpuPool& pool, int buf_slot) {
                RawKFlatBuffer& rk = pool.raw_k_buffer(buf_slot);
                const std::size_t tw = rk.layout.total_words;
                return view_nd(rk.flat_u32, {tw});
            },
            nb::arg("buf_slot")
        )
        .def(
            "get_raw_k_split_u16_u32",
            [](MahCuTpuPool& pool, int buf_slot, bool lean) {
                RawKFlatBuffer& rk = pool.raw_k_buffer(buf_slot);
                const std::size_t s_tail = rk.layout.split_tail_u32();
                const std::size_t end_words =
                    lean ? rk.layout.lean_total_words() : rk.layout.total_words;
                const std::size_t tail_len = (end_words > s_tail) ? (end_words - s_tail) : 0U;
                std::uint16_t* bf16_ptr = (rk.flat_u32.ptr != nullptr && s_tail > 0U)
                    ? reinterpret_cast<std::uint16_t*>(rk.flat_u32.ptr)
                    : nullptr;
                std::uint32_t* tail_ptr = (rk.flat_u32.ptr != nullptr && tail_len > 0U)
                    ? (rk.flat_u32.ptr + s_tail)
                    : nullptr;
                return nb::make_tuple(
                    view_shared_nd_or_empty(bf16_ptr, rk.flat_u32.owner, {s_tail * 2U}),
                    view_shared_nd_or_empty(tail_ptr, rk.flat_u32.owner, {tail_len})
                );
            },
            nb::arg("buf_slot"),
            nb::arg("lean") = false
        )
        .def(
            "raw1_slices",
            [](const MahCuTpuPool& pool) {
                return flat_raw_k_slices_py(
                    1,
                    pool.batch_per_cohort(),
                    pool.wire_version(),
                    pool.packed_tok_pub()
                );
            }
        )
        .def(
            "raw_k_slices",
            [](const MahCuTpuPool& pool, int k_steps) {
                return flat_raw_k_slices_py(
                    k_steps,
                    pool.batch_per_cohort(),
                    pool.wire_version(),
                    pool.packed_tok_pub()
                );
            },
            nb::arg("k_steps")
        )
        .def(
            "get_state_bytes",
            [](const MahCuTpuPool& pool, int cohort, int game_idx) {
                const mahcu::State& st = pool.state(cohort, game_idx);
                return nb::bytes(reinterpret_cast<const char*>(&st), sizeof(mahcu::State));
            },
            nb::arg("cohort"),
            nb::arg("game_idx")
        )
        .def("set_rollout_spin_us", &MahCuTpuPool::set_rollout_spin_us, nb::arg("us"))
        .def_prop_ro("rollout_spin_us", &MahCuTpuPool::rollout_spin_us)
        .def_prop_ro("batch_per_cohort", &MahCuTpuPool::batch_per_cohort)
        .def_prop_ro("num_cohorts", &MahCuTpuPool::num_cohorts)
        .def_prop_ro("num_threads", &MahCuTpuPool::num_threads)
        .def_prop_ro("privq_factorization_a", &MahCuTpuPool::privq_factorization_a)
        .def_prop_ro("crn_group", &MahCuTpuPool::crn_group)
        .def_prop_ro("fork_per_seat_draw_queues", &MahCuTpuPool::fork_per_seat_draw_queues)
        .def_prop_ro("enable_aivat_vr2", &MahCuTpuPool::enable_aivat_vr2)
        .def_prop_ro("imag_deal_anti", &MahCuTpuPool::imag_deal_anti)
        .def_prop_ro("aivat_v28", &MahCuTpuPool::aivat_v28)
        .def_prop_ro("aivat_use_vgrp", &MahCuTpuPool::aivat_use_vgrp)
        .def_prop_ro("emit_draw_cv37", &MahCuTpuPool::emit_draw_cv37)
        .def_prop_ro("wire_version", &MahCuTpuPool::wire_version)
        .def_prop_ro("max_events", &MahCuTpuPool::max_events)
        .def_prop_ro("packed_tok_pub", &MahCuTpuPool::packed_tok_pub)
        .def_prop_ro("fork_snap_count", &MahCuTpuPool::fork_snap_count)
        .def_prop_ro("imag_deal_snap_count", &MahCuTpuPool::imag_deal_snap_count);

    nb::class_<ExtEvalPool>(m, "ExtEvalPool")
        .def(
            nb::init<const std::string&, int, int, int, const std::string&, bool, bool, int, int>(),
            nb::arg("tables_dir"),
            nb::arg("batch_per_cohort"),
            nb::arg("num_cohorts") = 2,
            nb::arg("num_threads") = 0,
            nb::arg("opp_type") = "mortal0308",
            nb::arg("packed_mortal") = false,
            nb::arg("epsilon_rel_attr") = false,
            nb::arg("hero_wire_version") = mahcu::kWireVersionV72,
            nb::arg("opp_wire_version") = mahcu::kWireVersionV72
        )
        .def(
            "reset_ext_eval",
            [](ExtEvalPool& self,
               std::uint64_t seed,
               int total_games,
               bool bidirectional,
               bool indep_dir_seeds,
               bool use_aivat,
               const std::string& opp_type,
               const nb::object& packed_mortal,
               const nb::object& epsilon_rel_attr,
               const nb::object& hero_wire_version,
               const nb::object& opp_wire_version) {
                const int pm_mode = parse_optional_tri_bool(packed_mortal, "packed_mortal");
                const int era_mode = parse_optional_tri_bool(epsilon_rel_attr, "epsilon_rel_attr");
                const int hwv_ov =
                    hero_wire_version.is_none() ? -1 : nb::cast<int>(hero_wire_version);
                const int owv_ov =
                    opp_wire_version.is_none() ? -1 : nb::cast<int>(opp_wire_version);
                nb::gil_scoped_release release;
                self.reset_ext_eval(
                    seed,
                    total_games,
                    bidirectional,
                    indep_dir_seeds,
                    use_aivat,
                    opp_type,
                    pm_mode,
                    era_mode,
                    hwv_ov,
                    owv_ov
                );
            },
            nb::arg("seed"),
            nb::arg("total_games"),
            nb::arg("bidirectional") = true,
            nb::arg("indep_dir_seeds") = true,
            nb::arg("use_aivat") = true,
            nb::arg("opp_type") = "mortal0308",
            nb::arg("packed_mortal") = nb::none(),
            nb::arg("epsilon_rel_attr") = nb::none(),
            nb::arg("hero_wire_version") = nb::none(),
            nb::arg("opp_wire_version") = nb::none()
        )
        .def(
            "prepare_cohort_initial",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets) {
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.prepare_cohort_initial(cohort, hb, ob);
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("b_hero_buckets"),
            nb::arg("b_opp_buckets")
        )
        .def(
            "check_mortal_pass2",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& opp_act46_p1,
               const nb::object& b_p2_buckets) {
                OptionalMortalArg p1_arg;
                p1_arg.parse(opp_act46_p1, "opp_act46_p1");
                const std::vector<int> p2b = parse_bucket_seq(b_p2_buckets, "b_p2_buckets");
                {
                    nb::gil_scoped_release release;
                    (void)self
                        .check_mortal_pass2(cohort, p1_arg.act_ptr, p1_arg.q_ptr, p1_arg.len, p2b);
                }
                return ext_mortal_p2_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("opp_act46_p1"),
            nb::arg("b_p2_buckets")
        )
        .def(
            "find_mortal_pass2_lanes",
            [](ExtEvalPool& self, int cohort, const nb::object& opp_act46_p1) {
                OptionalMortalArg p1_arg;
                p1_arg.parse(opp_act46_p1, "opp_act46_p1");
                nb::gil_scoped_release release;
                return self
                    .find_mortal_pass2_lanes(cohort, p1_arg.act_ptr, p1_arg.q_ptr, p1_arg.len);
            },
            nb::arg("cohort"),
            nb::arg("opp_act46_p1")
        )
        .def(
            "encode_mortal_pass2_batch",
            [](ExtEvalPool& self, int cohort, const nb::object& b_p2_buckets) {
                const std::vector<int> p2b = parse_bucket_seq(b_p2_buckets, "b_p2_buckets");
                {
                    nb::gil_scoped_release release;
                    (void)self.encode_mortal_pass2_batch(cohort, p2b);
                }
                return ext_mortal_p2_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("b_p2_buckets")
        )
        .def(
            "step_and_prepare_mortal",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_act46_p1,
               const nb::object& opp_act46_p2,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalMortalArg p1_arg;
                p1_arg.parse(opp_act46_p1, "opp_act46_p1");
                OptionalMortalArg p2_arg;
                p2_arg.parse(opp_act46_p2, "opp_act46_p2");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_and_prepare_mortal(
                        cohort,
                        h_arg.ptr,
                        h_arg.len,
                        p1_arg.act_ptr,
                        p1_arg.q_ptr,
                        p1_arg.len,
                        p2_arg.act_ptr,
                        p2_arg.q_ptr,
                        p2_arg.len,
                        hb,
                        ob,
                        allow_pause_neg1
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_act46_p1") = nb::none(),
            nb::arg("opp_act46_p2") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list(),
            nb::arg("allow_pause_neg1") = false
        )
        .def(
            "step_mortal_phase1_nonp2",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_act46_p1,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalMortalArg p1_arg;
                p1_arg.parse(opp_act46_p1, "opp_act46_p1");
                nb::gil_scoped_release release;
                self.step_mortal_phase1_nonp2(
                    cohort,
                    h_arg.ptr,
                    h_arg.len,
                    p1_arg.act_ptr,
                    p1_arg.q_ptr,
                    p1_arg.len,
                    allow_pause_neg1
                );
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_act46_p1") = nb::none(),
            nb::arg("allow_pause_neg1") = false
        )
        .def(
            "step_mortal_phase2_finish",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& opp_act46_p2,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets) {
                OptionalMortalArg p2_arg;
                p2_arg.parse(opp_act46_p2, "opp_act46_p2");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_mortal_phase2_finish(
                        cohort,
                        p2_arg.act_ptr,
                        p2_arg.q_ptr,
                        p2_arg.len,
                        hb,
                        ob
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("opp_act46_p2") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list()
        )
        .def(
            "step_and_prepare_epsilon",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_cand_idx,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalInt32Arg o_arg;
                o_arg.parse(opp_cand_idx, "opp_cand_idx");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_and_prepare_indexed(
                        cohort,
                        ExtOppKind::kEpsilon,
                        h_arg.ptr,
                        h_arg.len,
                        o_arg.ptr,
                        o_arg.len,
                        hb,
                        ob,
                        allow_pause_neg1
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_cand_idx") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list(),
            nb::arg("allow_pause_neg1") = false
        )
        .def(
            "step_and_prepare_v71",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_cand_idx,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalInt32Arg o_arg;
                o_arg.parse(opp_cand_idx, "opp_cand_idx");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_and_prepare_indexed(
                        cohort,
                        ExtOppKind::kV71,
                        h_arg.ptr,
                        h_arg.len,
                        o_arg.ptr,
                        o_arg.len,
                        hb,
                        ob,
                        allow_pause_neg1
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_cand_idx") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list(),
            nb::arg("allow_pause_neg1") = false
        )
        .def(
            "step_and_prepare_v72",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& hero_cand_idx,
               const nb::object& opp_cand_idx,
               const nb::object& b_hero_buckets,
               const nb::object& b_opp_buckets,
               bool allow_pause_neg1) {
                OptionalInt32Arg h_arg;
                h_arg.parse(hero_cand_idx, "hero_cand_idx");
                OptionalInt32Arg o_arg;
                o_arg.parse(opp_cand_idx, "opp_cand_idx");
                const std::vector<int> hb = parse_bucket_seq(b_hero_buckets, "b_hero_buckets");
                const std::vector<int> ob = parse_bucket_seq(b_opp_buckets, "b_opp_buckets");
                {
                    nb::gil_scoped_release release;
                    self.step_and_prepare_indexed(
                        cohort,
                        ExtOppKind::kV72,
                        h_arg.ptr,
                        h_arg.len,
                        o_arg.ptr,
                        o_arg.len,
                        hb,
                        ob,
                        allow_pause_neg1
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("hero_cand_idx") = nb::none(),
            nb::arg("opp_cand_idx") = nb::none(),
            nb::arg("b_hero_buckets") = nb::list(),
            nb::arg("b_opp_buckets") = nb::list(),
            nb::arg("allow_pause_neg1") = false
        )
        .def(
            "unpause_lanes_with_actions",
            [](ExtEvalPool& self,
               int cohort_idx,
               const nb::object& lanes,
               const nb::object& mahcu_actions) {
                if (lanes.is_none() || mahcu_actions.is_none()) {
                    throw std::invalid_argument(
                        "unpause_lanes_with_actions: lanes and mahcu_actions must not be None"
                    );
                }
                OptionalInt32Arg l_arg;
                parse_int32_1d_or_seq(lanes, "lanes", l_arg);
                OptionalInt32Arg a_arg;
                parse_int32_1d_or_seq(mahcu_actions, "mahcu_actions", a_arg);
                if (l_arg.len != a_arg.len) {
                    throw std::invalid_argument(
                        "unpause_lanes_with_actions: lanes and mahcu_actions must have same length"
                    );
                }
                nb::gil_scoped_release release;
                self.unpause_lanes_with_actions(cohort_idx, l_arg.ptr, a_arg.ptr, l_arg.len);
            },
            nb::arg("cohort_idx"),
            nb::arg("lanes"),
            nb::arg("mahcu_actions")
        )
        .def(
            "get_hero_root_uids",
            [](const ExtEvalPool& self, int cohort_idx, const nb::object& hero_slots) {
                if (hero_slots.is_none()) {
                    throw std::invalid_argument("get_hero_root_uids: hero_slots must not be None");
                }
                OptionalInt32Arg hs_arg;
                parse_int32_1d_or_seq(hero_slots, "hero_slots", hs_arg);
                const auto nu = static_cast<std::size_t>(std::max(0, hs_arg.len));
                auto out_buf = std::make_unique<std::uint64_t[]>(std::max<std::size_t>(1U, nu));
                {
                    nb::gil_scoped_release release;
                    self.get_hero_root_uids(cohort_idx, hs_arg.ptr, hs_arg.len, out_buf.get());
                }
                return wrap_owned_nd(out_buf, {nu});
            },
            nb::arg("cohort_idx"),
            nb::arg("hero_slots")
        )
        .def(
            "get_finished_quad_aivat_and_combat",
            [](const ExtEvalPool& self) {
                ExtHarvestResult h;
                {
                    nb::gil_scoped_release release;
                    h = self.get_finished_quad_aivat_and_combat();
                }
                return ext_harvest_to_dict(h);
            }
        )
        .def(
            "debug_cohort_summary",
            [](const ExtEvalPool& self, int cohort) {
                const ExtCohort& coh = self.cohort(cohort);
                nb::dict d;
                d["cohort_done"] = nb::bool_(coh.cohort_done);
                d["n_alive"] = nb::int_(coh.n_alive);
                d["n_paused"] = nb::int_(coh.n_paused);
                d["n_quick_bypass"] = nb::int_(coh.n_quick_bypass);
                d["n_hero"] = nb::int_(coh.n_hero);
                d["n_opp"] = nb::int_(coh.n_opp);
                d["n_opp_main"] = nb::int_(coh.n_opp_main);
                d["n_opp_strag"] = nb::int_(coh.n_opp_strag);
                d["n_pass2"] = nb::int_(coh.n_pass2);
                d["lane_quad"] =
                    copy_ptr_nd(coh.lane_quad.data(), coh.lane_quad.size(), {coh.lane_quad.size()});
                d["lane_dir"] =
                    copy_ptr_nd(coh.lane_dir.data(), coh.lane_dir.size(), {coh.lane_dir.size()});
                d["lane_seat"] =
                    copy_ptr_nd(coh.lane_seat.data(), coh.lane_seat.size(), {coh.lane_seat.size()});
                d["hero_nn_lanes"] = copy_ptr_nd(
                    coh.hero_nn_lanes.data(),
                    coh.hero_nn_lanes.size(),
                    {coh.hero_nn_lanes.size()}
                );
                d["opp_nn_lanes"] = copy_ptr_nd(
                    coh.opp_nn_lanes.data(),
                    static_cast<std::size_t>(std::max(0, coh.n_opp)),
                    {static_cast<std::size_t>(std::max(0, coh.n_opp))}
                );
                return d;
            },
            nb::arg("cohort")
        )
        .def(
            "get_hero_state_bytes_and_actions",
            [](const ExtEvalPool& self,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   hero_slots) {
                const ExtCohort& coh = self.cohort(cohort);
                const int g_cnt = static_cast<int>(hero_slots.shape(0));
                const int n_hero = static_cast<int>(coh.hero_nn_lanes.size());
                nb::list sb_list;
                std::vector<std::int32_t> act_out(
                    static_cast<std::size_t>(std::max(1, g_cnt)) * 32U,
                    -1
                );
                for (int i = 0; i < g_cnt; ++i) {
                    const int hs = hero_slots.data()[i];
                    if (hs < 0 || hs >= n_hero) {
                        throw std::out_of_range(
                            "get_hero_state_bytes_and_actions: hero_slot out of range"
                        );
                    }
                    const int lane = coh.hero_nn_lanes[static_cast<std::size_t>(hs)];
                    const mahcu::State& st = coh.states[static_cast<std::size_t>(lane)];
                    sb_list.append(
                        nb::bytes(reinterpret_cast<const char*>(&st), sizeof(mahcu::State))
                    );
                    const std::size_t src_off = static_cast<std::size_t>(hs) * 32U;
                    if (src_off + 32U <= coh.hero_cand_actions.size()) {
                        std::memcpy(
                            act_out.data() + static_cast<std::size_t>(i) * 32U,
                            coh.hero_cand_actions.data() + src_off,
                            32U * sizeof(std::int32_t)
                        );
                    }
                }
                const auto gu = static_cast<std::size_t>(g_cnt);
                return nb::make_tuple(
                    std::move(sb_list),
                    copy_ptr_nd(act_out.data(), gu * 32U, {gu, 32U})
                );
            },
            nb::arg("cohort"),
            nb::arg("hero_slots")
        )
        .def(
            "get_hero_riichi_snaps",
            [](const ExtEvalPool& self, int cohort_idx, const nb::object& hero_slots) {
                if (hero_slots.is_none()) {
                    throw std::invalid_argument(
                        "get_hero_riichi_snaps: hero_slots must not be None"
                    );
                }
                OptionalInt32Arg hs_arg;
                hs_arg.parse(hero_slots, "hero_slots");
                const int g_cnt = hs_arg.len;
                const auto gu = static_cast<std::size_t>(g_cnt);
                constexpr std::size_t kSlotBytes = sizeof(RiichiSnapSlot);
                std::vector<std::uint8_t> snaps_out(
                    std::max<std::size_t>(1U, gu * 4U * kSlotBytes),
                    0U
                );
                std::vector<std::uint8_t> mask_out(std::max<std::size_t>(1U, gu), 0U);
                {
                    nb::gil_scoped_release release;
                    self.get_hero_riichi_snaps(
                        cohort_idx,
                        hs_arg.ptr,
                        g_cnt,
                        snaps_out.data(),
                        mask_out.data()
                    );
                }
                nb::dict d;
                d["snaps_bytes"] =
                    copy_ptr_nd(snaps_out.data(), gu * 4U * kSlotBytes, {gu, 4U, kSlotBytes});
                d["snap_mask"] = copy_ptr_nd(mask_out.data(), gu, {gu});
                return d;
            },
            nb::arg("cohort_idx"),
            nb::arg("hero_slots")
        )
        .def(
            "set_mixed_seat_patterns",
            [](ExtEvalPool& self,
               bool enabled,
               const nb::object& rel_patterns,
               int hero_b_wire_version,
               bool force_swap_seed) {
                std::array<std::array<std::uint8_t, 4>, 3> pats{};
                if (!rel_patterns.is_none()) {
                    pats = parse_mixed_rel_patterns(rel_patterns);
                } else if (enabled) {
                    throw std::invalid_argument(
                        "set_mixed_seat_patterns: rel_patterns must not be None when enabled=True"
                    );
                }
                nb::gil_scoped_release release;
                self.set_mixed_seat_patterns(enabled, pats, hero_b_wire_version, force_swap_seed);
            },
            nb::arg("enabled"),
            nb::arg("rel_patterns") = nb::none(),
            nb::arg("hero_b_wire_version") = mahcu::kWireVersionV72,
            nb::arg("force_swap_seed") = true
        )
        .def(
            "get_mixed_game_records",
            [](const ExtEvalPool& self) {
                std::vector<MixedGameRecord> recs;
                {
                    nb::gil_scoped_release release;
                    recs = self.get_mixed_game_records();
                }
                return ext_mixed_records_to_dict(recs);
            }
        )
        .def(
            "clear_hanchan_snaps",
            [](ExtEvalPool& self) {
                nb::gil_scoped_release release;
                self.clear_hanchan_snaps();
            }
        )
        .def(
            "save_hanchan_snaps",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& lanes,
               const nb::object& dst_slots) {
                if (lanes.is_none() || dst_slots.is_none()) {
                    throw std::invalid_argument(
                        "save_hanchan_snaps: lanes and dst_slots must not be None"
                    );
                }
                OptionalInt32Arg lanes_arg;
                parse_int32_1d_or_seq(lanes, "lanes", lanes_arg);
                OptionalInt32Arg dst_arg;
                parse_int32_1d_or_seq(dst_slots, "dst_slots", dst_arg);
                if (lanes_arg.len != dst_arg.len) {
                    throw std::invalid_argument(
                        "save_hanchan_snaps: lanes and dst_slots must have identical length"
                    );
                }
                nb::gil_scoped_release release;
                self.save_hanchan_snaps(cohort, lanes_arg.ptr, dst_arg.ptr, lanes_arg.len);
            },
            nb::arg("cohort"),
            nb::arg("lanes"),
            nb::arg("dst_slots")
        )
        .def(
            "load_hanchan_snaps",
            [](ExtEvalPool& self,
               int cohort,
               const nb::object& snap_ids,
               const nb::object& force_first_actions,
               const nb::object& b_hero_bucket,
               const nb::object& b_opp_bucket,
               const nb::kwargs& kw) {
                nb::object hb_obj = b_hero_bucket;
                nb::object ob_obj = b_opp_bucket;
                for (auto [k, v] : kw) {
                    const std::string key = nb::cast<std::string>(k);
                    if (key == "b_hero_buckets") {
                        if (!hb_obj.is_none()) {
                            throw std::invalid_argument(
                                "load_hanchan_snaps: pass only one of b_hero_bucket or "
                                "b_hero_buckets"
                            );
                        }
                        hb_obj = nb::borrow<nb::object>(v);
                    } else if (key == "b_opp_buckets") {
                        if (!ob_obj.is_none()) {
                            throw std::invalid_argument(
                                "load_hanchan_snaps: pass only one of b_opp_bucket or "
                                "b_opp_buckets"
                            );
                        }
                        ob_obj = nb::borrow<nb::object>(v);
                    } else {
                        throw std::invalid_argument(
                            "load_hanchan_snaps: unexpected keyword argument '" + key + "'"
                        );
                    }
                }
                if (snap_ids.is_none()) {
                    throw std::invalid_argument("load_hanchan_snaps: snap_ids must not be None");
                }
                OptionalInt32Arg sid_arg;
                parse_int32_1d_or_seq(snap_ids, "snap_ids", sid_arg);
                OptionalInt32Arg fa_arg;
                parse_int32_1d_or_seq(force_first_actions, "force_first_actions", fa_arg);
                const std::vector<int> hb = parse_bucket_int_or_seq(hb_obj, "b_hero_bucket");
                const std::vector<int> ob = parse_bucket_int_or_seq(ob_obj, "b_opp_bucket");
                {
                    nb::gil_scoped_release release;
                    self.load_hanchan_snaps(
                        cohort,
                        sid_arg.ptr,
                        sid_arg.len,
                        fa_arg.ptr,
                        fa_arg.len,
                        hb,
                        ob
                    );
                }
                return ext_cohort_prep_to_dict(self, cohort);
            },
            nb::arg("cohort"),
            nb::arg("snap_ids"),
            nb::arg("force_first_actions") = nb::none(),
            nb::arg("b_hero_bucket") = nb::none(),
            nb::arg("b_opp_bucket") = nb::none(),
            nb::arg("kwargs")
        )
        .def(
            "get_cohort_terminal_results",
            [](const ExtEvalPool& self, int cohort) {
                ExtCohortTerminalResults res;
                {
                    nb::gil_scoped_release release;
                    res = self.get_cohort_terminal_results(cohort);
                }
                return ext_cohort_terminal_results_to_dict(res);
            },
            nb::arg("cohort")
        )
        .def_prop_ro("batch_per_cohort", &ExtEvalPool::batch_per_cohort)
        .def_prop_ro("num_cohorts", &ExtEvalPool::num_cohorts)
        .def_prop_ro("num_threads", &ExtEvalPool::num_threads)
        .def_prop_ro("hero_wire_version", &ExtEvalPool::hero_wire_version)
        .def_prop_ro("hero_b_wire_version", &ExtEvalPool::hero_b_wire_version)
        .def_prop_ro("mixed_mode", &ExtEvalPool::mixed_mode)
        .def_prop_ro("disable_refill", &ExtEvalPool::disable_refill)
        .def_prop_ro("hanchan_snap_count", &ExtEvalPool::hanchan_snap_count)
        .def_prop_ro("opp_wire_version", &ExtEvalPool::opp_wire_version)
        .def_prop_ro("opp_type", &ExtEvalPool::opp_type)
        .def_prop_rw(
            "enable_agari_guard",
            &ExtEvalPool::enable_agari_guard,
            &ExtEvalPool::set_enable_agari_guard
        )
        .def_prop_rw("packed_mortal", &ExtEvalPool::packed_mortal, &ExtEvalPool::set_packed_mortal)
        .def_prop_rw(
            "epsilon_rel_attr",
            &ExtEvalPool::epsilon_rel_attr,
            &ExtEvalPool::set_epsilon_rel_attr
        )
        .def_prop_rw(
            "epsilon_2d_pack",
            &ExtEvalPool::epsilon_2d_pack,
            &ExtEvalPool::set_epsilon_2d_pack
        )
        .def_prop_rw(
            "epsilon_force_max_bucket",
            &ExtEvalPool::epsilon_force_max_bucket,
            &ExtEvalPool::set_epsilon_force_max_bucket
        );

    nb::class_<ExtParityHelper>(m, "ExtParityHelper")
        .def(nb::init<const std::string&>(), nb::arg("tables_dir"))
        .def(
            "sample_states",
            [](ExtParityHelper& self,
               std::uint64_t seed,
               int n_games,
               int steps_per_game,
               bool include_nchw) {
                ExtParityHelper::SampledBatch sb;
                {
                    nb::gil_scoped_release release;
                    sb = self.sample_states(seed, n_games, steps_per_game, include_nchw);
                }
                return sampled_batch_to_dict(sb, include_nchw);
            },
            nb::arg("seed") = 91000ULL,
            nb::arg("n_games") = 16,
            nb::arg("steps_per_game") = 12,
            nb::arg("include_nchw") = true
        )
        .def(
            "encode_state_bytes",
            [](ExtParityHelper& self, const nb::bytes& raw_state, bool include_nchw) {
                const char* ptr = raw_state.c_str();
                const std::size_t len = raw_state.size();
                ExtParityHelper::SampledBatch sb;
                {
                    nb::gil_scoped_release release;
                    sb = self.encode_raw_state_bytes(ptr, len, include_nchw);
                }
                return sampled_batch_to_dict(sb, include_nchw);
            },
            nb::arg("state_bytes"),
            nb::arg("include_nchw") = true
        )
        .def(
            "mortal_decode_pass1_from_bytes",
            [](const ExtParityHelper& self,
               const nb::bytes& raw_state,
               nb::ndarray<const float, nb::shape<46>, nb::c_contig, nb::device::cpu> q46,
               nb::ndarray<const std::uint8_t, nb::shape<46>, nb::c_contig, nb::device::cpu> mask46,
               bool enable_agari_guard) {
                const char* ptr = raw_state.c_str();
                const std::size_t len = raw_state.size();
                const auto* qp = q46.data();
                const auto* mp = mask46.data();
                hydra3::tpu_ext::MortalDecodeResult res;
                {
                    nb::gil_scoped_release release;
                    res = self.decode_mortal_pass1_from_bytes(ptr, len, qp, mp, enable_agari_guard);
                }
                nb::dict d;
                d["mahcu_action"] = nb::int_(res.mahcu_action);
                d["needs_pass2_kan"] = nb::bool_(res.needs_pass2_kan);
                d["needs_step2_riichi"] = nb::bool_(res.needs_step2_riichi);
                return d;
            },
            nb::arg("state_bytes"),
            nb::arg("q46"),
            nb::arg("mask46"),
            nb::arg("enable_agari_guard") = true
        );

    nb::class_<H3Grp2Mlp>(m, "H3Grp2Mlp")
        .def(nb::init<>())
        .def("load_file", &H3Grp2Mlp::load_file, nb::arg("path"))
        .def(
            "load_bytes",
            [](H3Grp2Mlp& self, const nb::bytes& data) {
                self.load_bytes(reinterpret_cast<const std::uint8_t*>(data.c_str()), data.size());
            },
            nb::arg("data")
        )
        .def(
            "save_bytes",
            [](const H3Grp2Mlp& self) {
                const auto b = self.save_bytes();
                return nb::bytes(reinterpret_cast<const char*>(b.data()), b.size());
            }
        )
        .def("save_file", &H3Grp2Mlp::save_file, nb::arg("path"))
        .def(
            "set_flat_weights",
            [](H3Grp2Mlp& self,
               nb::ndarray<const float, nb::shape<22936>, nb::c_contig, nb::device::cpu> w) {
                self.set_flat_weights(w.data(), 22936U);
            },
            nb::arg("weights")
        )
        .def(
            "set_weights",
            [](H3Grp2Mlp& self,
               nb::ndarray<const float, nb::shape<128, 25>, nb::c_contig, nb::device::cpu> w1,
               nb::ndarray<const float, nb::shape<128>, nb::c_contig, nb::device::cpu> b1,
               nb::ndarray<const float, nb::shape<128, 128>, nb::c_contig, nb::device::cpu> w2,
               nb::ndarray<const float, nb::shape<128>, nb::c_contig, nb::device::cpu> b2,
               nb::ndarray<const float, nb::shape<24, 128>, nb::c_contig, nb::device::cpu> w3,
               nb::ndarray<const float, nb::shape<24>, nb::c_contig, nb::device::cpu> b3) {
                self.set_weights(w1.data(), b1.data(), w2.data(), b2.data(), w3.data(), b3.data());
            },
            nb::arg("w1"),
            nb::arg("b1"),
            nb::arg("w2"),
            nb::arg("b2"),
            nb::arg("w3"),
            nb::arg("b3")
        )
        .def_static(
            "encode_features",
            [](nb::ndarray<const std::int32_t, nb::shape<4>, nb::c_contig, nb::device::cpu> sc,
               nb::ndarray<const std::uint8_t, nb::shape<4>, nb::c_contig, nb::device::cpu> iw,
               int grand_kyoku,
               int honba,
               int kyotaku,
               bool west_round_enabled,
               int round_limit) {
                mahcu::AgariCertRuleParams cr{};
                cr.west_round_enabled = west_round_enabled;
                cr.round_limit = round_limit;
                float x[25];
                H3Grp2Mlp::encode_features(
                    sc.data(),
                    iw.data(),
                    grand_kyoku,
                    honba,
                    kyotaku,
                    cr,
                    x
                );
                return copy_ptr_nd(x, 25U, {25U});
            },
            nb::arg("scores_pts"),
            nb::arg("init_wind"),
            nb::arg("grand_kyoku"),
            nb::arg("honba"),
            nb::arg("kyotaku"),
            nb::arg("west_round_enabled") = true,
            nb::arg("round_limit") = 7
        )
        .def(
            "eval_mlp_only",
            [](const H3Grp2Mlp& self,
               nb::ndarray<const std::int32_t, nb::shape<4>, nb::c_contig, nb::device::cpu> sc,
               nb::ndarray<const std::uint8_t, nb::shape<4>, nb::c_contig, nb::device::cpu> iw,
               int grand_kyoku,
               int honba,
               int kyotaku,
               const nb::object& payoff,
               bool west_round_enabled,
               int round_limit) {
                float pf[4];
                parse_payoff4(payoff, pf);
                mahcu::AgariCertRuleParams cr{};
                cr.west_round_enabled = west_round_enabled;
                cr.round_limit = round_limit;
                const auto* sc_ptr = sc.data();
                const auto* iw_ptr = iw.data();
                GrpEvalResult res{};
                {
                    nb::gil_scoped_release release;
                    res = self.eval_mlp_only(sc_ptr, iw_ptr, grand_kyoku, honba, kyotaku, pf, cr);
                }
                return grp_eval_to_dict(res);
            },
            nb::arg("scores_pts"),
            nb::arg("init_wind"),
            nb::arg("grand_kyoku"),
            nb::arg("honba"),
            nb::arg("kyotaku"),
            nb::arg("payoff") = nb::none(),
            nb::arg("west_round_enabled") = true,
            nb::arg("round_limit") = 7
        )
        .def(
            "eval_post_kyoku",
            [](const H3Grp2Mlp& self,
               nb::ndarray<const std::int32_t, nb::shape<4>, nb::c_contig, nb::device::cpu> sc,
               nb::ndarray<const std::uint8_t, nb::shape<4>, nb::c_contig, nb::device::cpu> iw,
               int dealer,
               int round_num,
               bool dealer_continues,
               int next_honba,
               int next_kyotaku,
               const nb::object& payoff,
               bool west_round_enabled,
               bool agariyame_enabled,
               bool tobi_enabled,
               int round_limit,
               int target_score) {
                float pf[4];
                parse_payoff4(payoff, pf);
                mahcu::AgariCertRuleParams cr{};
                cr.west_round_enabled = west_round_enabled;
                cr.agariyame_enabled = agariyame_enabled;
                cr.tobi_enabled = tobi_enabled;
                cr.round_limit = round_limit;
                cr.target_score = target_score;
                const auto* sc_ptr = sc.data();
                const auto* iw_ptr = iw.data();
                GrpEvalResult res{};
                {
                    nb::gil_scoped_release release;
                    res = self.eval_post_kyoku(
                        sc_ptr,
                        iw_ptr,
                        dealer,
                        round_num,
                        dealer_continues,
                        next_honba,
                        next_kyotaku,
                        pf,
                        cr
                    );
                }
                return grp_eval_to_dict(res);
            },
            nb::arg("scores_pts"),
            nb::arg("init_wind"),
            nb::arg("dealer"),
            nb::arg("round_num"),
            nb::arg("dealer_continues"),
            nb::arg("next_honba"),
            nb::arg("next_kyotaku"),
            nb::arg("payoff") = nb::none(),
            nb::arg("west_round_enabled") = true,
            nb::arg("agariyame_enabled") = true,
            nb::arg("tobi_enabled") = true,
            nb::arg("round_limit") = 7,
            nb::arg("target_score") = 30000
        )
        .def(
            "eval_state_bytes",
            [](const H3Grp2Mlp& self,
               const nb::bytes& raw_state,
               const nb::object& payoff,
               bool tobi_enabled,
               bool west_round_enabled,
               const nb::object& round_limit) {
                const mahcu::State st = state_from_bytes(raw_state, "H3Grp2Mlp::eval_state_bytes");
                float pf[4];
                parse_payoff4(payoff, pf);
                mahcu::AgariCertRuleParams cr{};
                cr.tobi_enabled = tobi_enabled;
                cr.west_round_enabled = west_round_enabled;
                cr.round_limit = static_cast<int>(st.round.round_limit);
                if (!round_limit.is_none()) {
                    const int rl = nb::cast<int>(round_limit);
                    if (rl >= 0) {
                        cr.round_limit = rl;
                    }
                }
                GrpEvalResult res{};
                {
                    nb::gil_scoped_release release;
                    res = self.eval_state(st, pf, cr);
                }
                return grp_eval_to_dict(res);
            },
            nb::arg("state_bytes"),
            nb::arg("payoff") = nb::none(),
            nb::arg("tobi_enabled") = true,
            nb::arg("west_round_enabled") = true,
            nb::arg("round_limit") = nb::none()
        )
        .def_prop_ro("is_loaded", &H3Grp2Mlp::is_loaded);

    nb::class_<BeliefSearchPool>(m, "BeliefSearchPool")
        .def(
            "__init__",
            [](BeliefSearchPool* self,
               const std::string& tables_dir,
               int batch_size,
               int num_threads,
               int wire_version,
               int num_slots,
               bool packed_tok_pub) {
                new (self) BeliefSearchPool(
                    tables_dir,
                    batch_size,
                    num_threads,
                    mahcu::RuleConfig::tenhou_houou(),
                    wire_version,
                    num_slots,
                    packed_tok_pub
                );
            },
            nb::arg("tables_dir"),
            nb::arg("batch_size") = 512,
            nb::arg("num_threads") = 0,
            nb::arg("wire_version") = mahcu::kWireVersionV72,
            nb::arg("num_slots") = 2,
            nb::arg("packed_tok_pub") = false
        )
        .def("load_vgrp", &BeliefSearchPool::load_vgrp, nb::arg("path"))
        .def("set_vgrp", &BeliefSearchPool::set_vgrp, nb::arg("vgrp"))
        .def(
            "load_stage2_wave",
            [](BeliefSearchPool& self,
               int slot,
               const nb::list& state_bytes_list,
               nb::ndarray<
                   const std::uint8_t,
                   nb::shape<-1, -1, 4, 37>,
                   nb::c_contig,
                   nb::device::cpu> worlds,
               nb::ndarray<const std::int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>
                   cand_actions,
               const nb::object& world_valid,
               const nb::object& src_kw,
               const nb::object& copy_idx,
               std::uint64_t wave_seed,
               const nb::object& payoff,
               int active_bucket,
               bool auto_step_forced) {
                const int G = static_cast<int>(state_bytes_list.size());
                const int K = static_cast<int>(worlds.shape(1));
                const int m = static_cast<int>(cand_actions.shape(1));
                if (static_cast<int>(worlds.shape(0)) != G ||
                    static_cast<int>(cand_actions.shape(0)) != G) {
                    throw std::invalid_argument(
                        "load_stage2_wave: G mismatch across state_bytes, worlds, cand_actions"
                    );
                }
                std::vector<mahcu::State> roots(static_cast<std::size_t>(G));
                for (int g = 0; g < G; ++g) {
                    roots[static_cast<std::size_t>(g)] = state_from_bytes(
                        nb::cast<nb::bytes>(state_bytes_list[static_cast<std::size_t>(g)]),
                        "BeliefSearchPool::load_stage2_wave"
                    );
                }
                nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> wv_hold;
                const std::uint8_t* wv_ptr = nullptr;
                if (!world_valid.is_none()) {
                    wv_hold =
                        nb::cast<nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>(
                            world_valid
                        );
                    if (static_cast<int>(wv_hold.size()) != G * K) {
                        throw std::invalid_argument("world_valid must have G*K elements");
                    }
                    wv_ptr = wv_hold.data();
                }
                nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu> sk_hold, ci_hold;
                const std::int32_t* sk_ptr = nullptr;
                const std::int32_t* ci_ptr = nullptr;
                if (!src_kw.is_none()) {
                    sk_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            src_kw
                        );
                    if (static_cast<int>(sk_hold.size()) != G * K) {
                        throw std::invalid_argument("src_kw must have G*K elements");
                    }
                    sk_ptr = sk_hold.data();
                }
                if (!copy_idx.is_none()) {
                    ci_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            copy_idx
                        );
                    if (static_cast<int>(ci_hold.size()) != G * K) {
                        throw std::invalid_argument("copy_idx must have G*K elements");
                    }
                    ci_ptr = ci_hold.data();
                }
                float pf[4];
                parse_payoff4(payoff, pf);
                Stage2WaveInput in{};
                in.root_states = roots.data();
                in.G = G;
                in.m = m;
                in.K = K;
                in.worlds_g_k_4x37 = worlds.data();
                in.cand_actions_g_m = cand_actions.data();
                in.world_valid_g_k = wv_ptr;
                in.src_kw_g_k = sk_ptr;
                in.copy_idx_g_k = ci_ptr;
                in.wave_seed = wave_seed;
                in.payoff = pf;
                nb::gil_scoped_release release;
                return self.load_stage2_wave(slot, in, active_bucket, auto_step_forced);
            },
            nb::arg("slot"),
            nb::arg("state_bytes_list"),
            nb::arg("worlds"),
            nb::arg("cand_actions"),
            nb::arg("world_valid") = nb::none(),
            nb::arg("src_kw") = nb::none(),
            nb::arg("copy_idx") = nb::none(),
            nb::arg("wave_seed") = 1ULL,
            nb::arg("payoff") = nb::none(),
            nb::arg("active_bucket") = 0,
            nb::arg("auto_step_forced") = false
        )
        .def(
            "load_stage2_wave_ragged",
            [](BeliefSearchPool& self,
               int slot,
               const nb::object& state_bytes_list,
               nb::ndarray<
                   const std::uint8_t,
                   nb::shape<-1, -1, 4, 37>,
                   nb::c_contig,
                   nb::device::cpu> worlds,
               const nb::object& pair_root_idx,
               const nb::object& pair_cand_actions,
               const nb::object& world_valid,
               const nb::object& pair_max_ply,
               const nb::object& src_kw,
               const nb::object& copy_idx,
               std::uint64_t wave_seed,
               const nb::object& payoff,
               int active_bucket,
               bool auto_step_forced,
               int min_bucket) {
                const std::vector<mahcu::State> roots = parse_state_bytes_list(
                    state_bytes_list,
                    "BeliefSearchPool::load_stage2_wave_ragged"
                );
                const int G = static_cast<int>(roots.size());
                const int K = static_cast<int>(worlds.shape(1));
                if (static_cast<int>(worlds.shape(0)) != G) {
                    throw std::invalid_argument(
                        "load_stage2_wave_ragged: G mismatch between state_bytes_list and worlds"
                    );
                }
                if (pair_root_idx.is_none() || pair_cand_actions.is_none()) {
                    throw std::invalid_argument(
                        "load_stage2_wave_ragged: pair_root_idx and pair_cand_actions must not be "
                        "None"
                    );
                }
                OptionalInt32Arg root_idx_arg, cand_act_arg, max_ply_arg;
                root_idx_arg.parse(pair_root_idx, "pair_root_idx");
                cand_act_arg.parse(pair_cand_actions, "pair_cand_actions");
                const int n_pairs = root_idx_arg.len;
                if (cand_act_arg.len != n_pairs) {
                    throw std::invalid_argument(
                        "load_stage2_wave_ragged: length mismatch between pair_root_idx and "
                        "pair_cand_actions"
                    );
                }
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> wv_hold;
                const std::uint8_t* wv_ptr = parse_opt_u8_flat(
                    world_valid,
                    static_cast<std::size_t>(G) * static_cast<std::size_t>(K),
                    "world_valid",
                    wv_hold
                );
                const std::int32_t* mp_ptr = nullptr;
                if (!pair_max_ply.is_none()) {
                    max_ply_arg.parse(pair_max_ply, "pair_max_ply");
                    if (max_ply_arg.len != n_pairs) {
                        throw std::invalid_argument(
                            "load_stage2_wave_ragged: pair_max_ply length must equal n_pairs"
                        );
                    }
                    mp_ptr = max_ply_arg.ptr;
                }
                nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu> sk_hold, ci_hold;
                const std::int32_t* sk_ptr = nullptr;
                const std::int32_t* ci_ptr = nullptr;
                if (!src_kw.is_none()) {
                    sk_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            src_kw
                        );
                    if (static_cast<int>(sk_hold.size()) != G * K) {
                        throw std::invalid_argument("src_kw must have G*K elements");
                    }
                    sk_ptr = sk_hold.data();
                }
                if (!copy_idx.is_none()) {
                    ci_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            copy_idx
                        );
                    if (static_cast<int>(ci_hold.size()) != G * K) {
                        throw std::invalid_argument("copy_idx must have G*K elements");
                    }
                    ci_ptr = ci_hold.data();
                }
                float pf[4];
                parse_payoff4(payoff, pf);
                Stage2WaveRaggedInput in{};
                in.root_states = roots.data();
                in.G = G;
                in.K = K;
                in.n_pairs = n_pairs;
                in.worlds_g_k_4x37 = worlds.data();
                in.pair_root_idx = root_idx_arg.ptr;
                in.pair_cand_actions = cand_act_arg.ptr;
                in.world_valid_g_k = wv_ptr;
                in.pair_max_ply = mp_ptr;
                in.src_kw_g_k = sk_ptr;
                in.copy_idx_g_k = ci_ptr;
                in.wave_seed = wave_seed;
                in.payoff = pf;
                nb::gil_scoped_release release;
                return self
                    .load_stage2_wave_ragged(slot, in, active_bucket, auto_step_forced, min_bucket);
            },
            nb::arg("slot"),
            nb::arg("state_bytes_list"),
            nb::arg("worlds"),
            nb::arg("pair_root_idx"),
            nb::arg("pair_cand_actions"),
            nb::arg("world_valid") = nb::none(),
            nb::arg("pair_max_ply") = nb::none(),
            nb::arg("src_kw") = nb::none(),
            nb::arg("copy_idx") = nb::none(),
            nb::arg("wave_seed") = 1ULL,
            nb::arg("payoff") = nb::none(),
            nb::arg("active_bucket") = 0,
            nb::arg("auto_step_forced") = false,
            nb::arg("min_bucket") = 0
        )
        .def(
            "load_stage2_wave_from_pool",
            [](BeliefSearchPool& self,
               int slot,
               const MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   game_ids,
               nb::ndarray<
                   const std::uint8_t,
                   nb::shape<-1, -1, 4, 37>,
                   nb::c_contig,
                   nb::device::cpu> worlds,
               nb::ndarray<const std::int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>
                   cand_actions,
               const nb::object& world_valid,
               const nb::object& src_kw,
               const nb::object& copy_idx,
               std::uint64_t wave_seed,
               const nb::object& payoff,
               int active_bucket,
               bool auto_step_forced) {
                const int G = static_cast<int>(game_ids.shape(0));
                const int K = static_cast<int>(worlds.shape(1));
                const int m = static_cast<int>(cand_actions.shape(1));
                if (static_cast<int>(worlds.shape(0)) != G ||
                    static_cast<int>(cand_actions.shape(0)) != G) {
                    throw std::invalid_argument(
                        "load_stage2_wave_from_pool: G mismatch across game_ids, worlds, "
                        "cand_actions"
                    );
                }
                std::vector<mahcu::State> roots(static_cast<std::size_t>(G));
                for (int g = 0; g < G; ++g) {
                    roots[static_cast<std::size_t>(g)] = pool.state(cohort, game_ids.data()[g]);
                }
                nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> wv_hold;
                const std::uint8_t* wv_ptr = nullptr;
                if (!world_valid.is_none()) {
                    wv_hold =
                        nb::cast<nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>(
                            world_valid
                        );
                    if (static_cast<int>(wv_hold.size()) != G * K) {
                        throw std::invalid_argument("world_valid must have G*K elements");
                    }
                    wv_ptr = wv_hold.data();
                }
                nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu> sk_hold, ci_hold;
                const std::int32_t* sk_ptr = nullptr;
                const std::int32_t* ci_ptr = nullptr;
                if (!src_kw.is_none()) {
                    sk_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            src_kw
                        );
                    if (static_cast<int>(sk_hold.size()) != G * K) {
                        throw std::invalid_argument("src_kw must have G*K elements");
                    }
                    sk_ptr = sk_hold.data();
                }
                if (!copy_idx.is_none()) {
                    ci_hold =
                        nb::cast<nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>>(
                            copy_idx
                        );
                    if (static_cast<int>(ci_hold.size()) != G * K) {
                        throw std::invalid_argument("copy_idx must have G*K elements");
                    }
                    ci_ptr = ci_hold.data();
                }
                float pf[4];
                parse_payoff4(payoff, pf);
                Stage2WaveInput in{};
                in.root_states = roots.data();
                in.G = G;
                in.m = m;
                in.K = K;
                in.worlds_g_k_4x37 = worlds.data();
                in.cand_actions_g_m = cand_actions.data();
                in.world_valid_g_k = wv_ptr;
                in.src_kw_g_k = sk_ptr;
                in.copy_idx_g_k = ci_ptr;
                in.wave_seed = wave_seed;
                in.payoff = pf;
                nb::gil_scoped_release release;
                return self.load_stage2_wave(slot, in, active_bucket, auto_step_forced);
            },
            nb::arg("slot"),
            nb::arg("pool"),
            nb::arg("cohort"),
            nb::arg("game_ids"),
            nb::arg("worlds"),
            nb::arg("cand_actions"),
            nb::arg("world_valid") = nb::none(),
            nb::arg("src_kw") = nb::none(),
            nb::arg("copy_idx") = nb::none(),
            nb::arg("wave_seed") = 1ULL,
            nb::arg("payoff") = nb::none(),
            nb::arg("active_bucket") = 0,
            nb::arg("auto_step_forced") = false
        )
        .def(
            "step_wave",
            [](BeliefSearchPool& self,
               int slot,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> acts,
               bool actions_are_cand_idx,
               const nb::object& payoff,
               bool skip_hero_turn,
               bool auto_step_forced) {
                if (static_cast<int>(acts.shape(0)) < self.slot_bank(slot).n_lanes) {
                    throw std::invalid_argument("step_wave: actions length < n_lanes");
                }
                float pf[4];
                parse_payoff4(payoff, pf);
                nb::gil_scoped_release release;
                return self.step_wave(
                    slot,
                    acts.data(),
                    actions_are_cand_idx,
                    pf,
                    skip_hero_turn,
                    auto_step_forced
                );
            },
            nb::arg("slot"),
            nb::arg("actions"),
            nb::arg("actions_are_cand_idx") = true,
            nb::arg("payoff") = nb::none(),
            nb::arg("skip_hero_turn") = false,
            nb::arg("auto_step_forced") = false
        )
        .def(
            "step_wave_and_pack_pub",
            [](BeliefSearchPool& self,
               int slot,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> acts,
               bool actions_are_cand_idx,
               const nb::object& buckets,
               const nb::object& payoff,
               bool auto_step_forced) {
                std::vector<int> bvec;
                if (buckets.is_none()) {
                    bvec.push_back(self.slot_bank(slot).active_pub_bucket);
                } else {
                    bvec = parse_bucket_seq(buckets, "buckets");
                }
                float pf[4];
                parse_payoff4(payoff, pf);
                const int n_actions = static_cast<int>(acts.shape(0));
                const auto* act_ptr = acts.data();
                StepAndPackResult res{};
                {
                    nb::gil_scoped_release release;
                    res = self.step_wave_and_pack_pub(
                        slot,
                        act_ptr,
                        n_actions,
                        actions_are_cand_idx,
                        bvec.data(),
                        static_cast<int>(bvec.size()),
                        pf,
                        auto_step_forced
                    );
                }
                if (res.n_active <= 0 || res.flat_buf == nullptr) {
                    return nb::make_tuple(nb::int_(0), nb::int_(0), nb::none(), nb::none());
                }
                if (res.is_indexed) {
                    return nb::make_tuple(
                        nb::int_(res.n_active),
                        nb::int_(res.bucket),
                        view_nd(
                            self.slot_bank(slot).scratch_act_ids,
                            {static_cast<std::size_t>(res.n_active)}
                        ),
                        view_nd(res.flat_buf->flat_u32, {res.flat_buf->layout.total_words})
                    );
                }
                return nb::make_tuple(
                    nb::int_(res.n_active),
                    nb::int_(res.bucket),
                    nb::none(),
                    view_nd(res.flat_buf->flat_u32, {res.flat_buf->layout.total_words})
                );
            },
            nb::arg("slot"),
            nb::arg("actions"),
            nb::arg("actions_are_cand_idx") = true,
            nb::arg("buckets") = nb::none(),
            nb::arg("payoff") = nb::none(),
            nb::arg("auto_step_forced") = false
        )
        .def(
            "configure_step_defaults",
            [](BeliefSearchPool& self, const nb::object& buckets, const nb::object& payoff) {
                const std::vector<int> bvec = parse_bucket_seq(buckets, "buckets");
                float pf[4];
                if (nb::isinstance<nb::list>(payoff) || nb::isinstance<nb::tuple>(payoff)) {
                    if (nb::len(payoff) != 4U) {
                        throw nb::value_error("configure_step_defaults: payoff must have length 4");
                    }
                    std::size_t idx = 0U;
                    try {
                        for (nb::handle item : payoff) {
                            if (nb::isinstance<nb::bool_>(item)) {
                                throw nb::value_error(
                                    "configure_step_defaults: payoff must not contain bool values"
                                );
                            }
                            const double v = nb::cast<double>(item);
                            if (!std::isfinite(v)) {
                                throw nb::value_error(
                                    "configure_step_defaults: payoff must be finite"
                                );
                            }
                            pf[idx++] = static_cast<float>(v);
                        }
                    } catch (const nb::cast_error&) {
                        throw nb::value_error(
                            "configure_step_defaults: payoff entries must be numeric"
                        );
                    }
                } else {
                    parse_payoff4(payoff, pf);
                }
                self.configure_step_defaults(bvec, pf);
            },
            nb::arg("buckets"),
            nb::arg("payoff") = nb::none()
        )
        .def(
            "step_wave_and_pack_pub_fast",
            [](BeliefSearchPool& self,
               int slot_id,
               nb::ndarray<nb::ro, nb::shape<-1>, nb::c_contig, nb::device::cpu> act_arr,
               bool compact_mode,
               bool actions_are_cand_idx,
               bool auto_step_forced,
               bool return_done_roots) {
                if (self.cached_step_buckets().empty()) {
                    throw nb::value_error(
                        "step_wave_and_pack_pub_fast: call configure_step_defaults() first"
                    );
                }
                const auto dt = act_arr.dtype();
                const bool ok_i32 = (dt.lanes == 1U) && (dt.bits == 32U) &&
                    (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int));
                if (!ok_i32) {
                    throw nb::value_error(
                        "step_wave_and_pack_pub_fast: act_arr must be contiguous 1D scalar int32"
                    );
                }
                const auto& bk = self.slot_bank(slot_id);
                const std::size_t n_act_u = act_arr.shape(0);
                if (n_act_u > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    throw nb::value_error(
                        "step_wave_and_pack_pub_fast: act_arr length exceeds int32 range"
                    );
                }
                const int n_actions = static_cast<int>(n_act_u);
                if (n_actions < bk.n_compacted) {
                    throw nb::value_error(
                        "step_wave_and_pack_pub_fast: act_arr length < n_compacted"
                    );
                }
                const auto* act_ptr = static_cast<const std::int32_t*>(act_arr.data());
                if (bk.n_compacted > 0 && act_ptr == nullptr) {
                    throw nb::value_error("step_wave_and_pack_pub_fast: null act_arr data");
                }
                static constexpr std::int32_t kZeroAct = 0;
                const std::int32_t* safe_act_ptr = (act_ptr != nullptr) ? act_ptr : &kZeroAct;
                StepAndPackResult res{};
                {
                    nb::gil_scoped_release release;
                    res = self.step_wave_and_pack_pub_fast(
                        slot_id,
                        safe_act_ptr,
                        n_actions,
                        compact_mode,
                        actions_are_cand_idx,
                        auto_step_forced
                    );
                }
                const int out_act =
                    (res.n_active <= 0 || res.flat_buf == nullptr) ? 0 : res.n_active;
                const int out_bkt = (res.n_active <= 0 || res.flat_buf == nullptr) ? 0 : res.bucket;
                if (return_done_roots) {
                    return nb::make_tuple(
                        nb::int_(out_act),
                        nb::int_(out_bkt),
                        nb::int_(res.n_newly_done_roots)
                    );
                }
                return nb::make_tuple(nb::int_(out_act), nb::int_(out_bkt));
            },
            nb::arg("slot_id"),
            nb::arg("act_arr"),
            nb::arg("compact_mode") = true,
            nb::arg("actions_are_cand_idx") = true,
            nb::arg("auto_step_forced") = true,
            nb::arg("return_done_roots") = false
        )
        .def(
            "step_fused_group_and_pack_pub_fast",
            [](BeliefSearchPool& self,
               const nb::object& slot_ids_obj,
               nb::ndarray<nb::ro, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> actions_2d,
               bool actions_are_cand_idx,
               bool auto_step_forced,
               bool lock_unified_bucket) {
                if (self.cached_step_buckets().empty()) {
                    throw nb::value_error(
                        "step_fused_group_and_pack_pub_fast: call configure_step_defaults() first"
                    );
                }
                const std::vector<int> sids = parse_bucket_seq(slot_ids_obj, "slot_ids");
                const int n_slots = static_cast<int>(sids.size());
                if (n_slots < 1 || n_slots > 3) {
                    throw nb::value_error(
                        "step_fused_group_and_pack_pub_fast: len(slot_ids) must be in [1, 3]"
                    );
                }
                const auto dt = actions_2d.dtype();
                const bool ok_i32 = (dt.lanes == 1U) && (dt.bits == 32U) &&
                    (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int));
                if (!ok_i32) {
                    throw nb::value_error(
                        "step_fused_group_and_pack_pub_fast: actions_2d must be contiguous 2D "
                        "scalar int32"
                    );
                }
                if (static_cast<int>(actions_2d.shape(0)) != n_slots) {
                    throw nb::value_error(
                        "step_fused_group_and_pack_pub_fast: actions_2d.shape[0] != len(slot_ids)"
                    );
                }
                const std::size_t stride_u = actions_2d.shape(1);
                if (stride_u > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    throw nb::value_error(
                        "step_fused_group_and_pack_pub_fast: actions_2d stride exceeds int32 range"
                    );
                }
                const int action_stride = static_cast<int>(stride_u);
                const auto* act_ptr = static_cast<const std::int32_t*>(actions_2d.data());
                if (action_stride > 0 && act_ptr == nullptr) {
                    throw nb::value_error(
                        "step_fused_group_and_pack_pub_fast: null actions_2d data"
                    );
                }
                static constexpr std::int32_t kZeroAct = 0;
                const std::int32_t* safe_act_ptr = (act_ptr != nullptr) ? act_ptr : &kZeroAct;
                FusedStepGroupResult res{};
                {
                    nb::gil_scoped_release release;
                    res = self.step_fused_group_and_pack_pub_fast(
                        sids.data(),
                        n_slots,
                        safe_act_ptr,
                        action_stride,
                        actions_are_cand_idx,
                        auto_step_forced,
                        lock_unified_bucket
                    );
                }
                nb::list n_act_list;
                nb::list bkt_list;
                nb::list done_list;
                nb::list comp_list;
                for (int k = 0; k < n_slots; ++k) {
                    n_act_list.append(nb::int_(res.n_active[k]));
                    bkt_list.append(nb::int_(res.slot_bucket[k]));
                    done_list.append(nb::int_(res.n_newly_done_roots[k]));
                    comp_list.append(
                        nb::int_(self.slot_bank(sids[static_cast<std::size_t>(k)]).n_compacted)
                    );
                }
                nb::dict out;
                out["n_active"] = std::move(n_act_list);
                out["slot_bucket"] = std::move(bkt_list);
                out["n_newly_done_roots"] = std::move(done_list);
                out["n_compacted"] = std::move(comp_list);
                out["fused_bucket"] = nb::int_(res.fused_bucket);
                out["fused_ok"] = nb::bool_(res.fused_ok);
                return out;
            },
            nb::arg("slot_ids"),
            nb::arg("actions_2d"),
            nb::arg("actions_are_cand_idx") = true,
            nb::arg("auto_step_forced") = true,
            nb::arg("lock_unified_bucket") = true
        )
        .def(
            "coalesce_slots_flat_pub_u32",
            [](BeliefSearchPool& self, const nb::object& slot_ids_obj, int dst_bucket) {
                const std::vector<int> sids = parse_bucket_seq(slot_ids_obj, "slot_ids");
                FlatPartBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &self.coalesce_slots_flat_pub_u32(
                        sids.data(),
                        static_cast<int>(sids.size()),
                        dst_bucket
                    );
                }
                return view_nd(fb_ptr->flat_u32, {fb_ptr->layout.total_words});
            },
            nb::arg("slot_ids"),
            nb::arg("dst_bucket")
        )
        .def(
            "pop_finished_roots",
            [](BeliefSearchPool& self, int slot) {
                std::vector<std::int32_t> done = self.pop_finished_roots(slot);
                return copy_ptr_nd(done.data(), done.size(), {done.size()});
            },
            nb::arg("slot")
        )
        .def("count_nonhero_active", &BeliefSearchPool::count_nonhero_active, nb::arg("slot"))
        .def("count_steppable_active", &BeliefSearchPool::count_steppable_active, nb::arg("slot"))
        .def(
            "eval_open_leaves_vgrp",
            [](BeliefSearchPool& self, int slot, const nb::object& payoff) {
                float pf[4];
                parse_payoff4(payoff, pf);
                nb::gil_scoped_release release;
                return self.eval_open_leaves_vgrp(slot, pf);
            },
            nb::arg("slot"),
            nb::arg("payoff") = nb::none()
        )
        .def(
            "encode_open_leaves_priv",
            [](BeliefSearchPool& self, int slot) {
                nb::gil_scoped_release release;
                self.encode_open_leaves_priv(slot);
            },
            nb::arg("slot")
        )
        .def(
            "pack_slot_flat_pub_u32",
            [](BeliefSearchPool& self, int slot, int bucket) {
                FlatPartBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &self.pack_slot_flat_pub_u32(slot, bucket);
                }
                return view_nd(fb_ptr->flat_u32, {fb_ptr->layout.total_words});
            },
            nb::arg("slot"),
            nb::arg("bucket")
        )
        .def(
            "pack_slot_flat_pub_indexed_u32",
            [](BeliefSearchPool& self,
               int slot,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   lane_ids,
               int bucket) {
                const int n_sel = static_cast<int>(lane_ids.shape(0));
                const auto* ptr = lane_ids.data();
                FlatPartBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &self.pack_slot_flat_pub_indexed_u32(slot, ptr, n_sel, bucket);
                }
                return view_nd(fb_ptr->flat_u32, {fb_ptr->layout.total_words});
            },
            nb::arg("slot"),
            nb::arg("lane_ids"),
            nb::arg("bucket")
        )
        .def(
            "pack_slot_flat_boot_u32",
            [](BeliefSearchPool& self, int slot, int bucket) {
                FlatBootBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &self.pack_slot_flat_boot_u32(slot, bucket);
                }
                return view_nd(fb_ptr->flat_u32, {fb_ptr->layout.total_words});
            },
            nb::arg("slot"),
            nb::arg("bucket")
        )
        .def(
            "pack_slot_flat_boot_indexed_u32",
            [](BeliefSearchPool& self, int slot, const nb::object& lane_ids, int bucket) {
                if (lane_ids.is_none()) {
                    throw std::invalid_argument(
                        "pack_slot_flat_boot_indexed_u32: lane_ids must not be None"
                    );
                }
                OptionalInt32Arg idx_arg;
                idx_arg.parse(lane_ids, "lane_ids");
                FlatBootBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &self.pack_slot_flat_boot_indexed_u32(
                        slot,
                        idx_arg.ptr,
                        idx_arg.len,
                        bucket
                    );
                }
                return view_nd(fb_ptr->flat_u32, {fb_ptr->layout.total_words});
            },
            nb::arg("slot"),
            nb::arg("lane_ids"),
            nb::arg("bucket")
        )
        .def(
            "get_slot_views",
            [](BeliefSearchPool& self, int slot) {
                return search_slot_views_to_dict(self.slot_bank(slot));
            },
            nb::arg("slot")
        )
        .def(
            "get_state_bytes",
            [](BeliefSearchPool& self, int slot, int lane) {
                const auto& bk = self.slot_bank(slot);
                if (lane < 0 || lane >= bk.capacity) {
                    throw std::out_of_range("get_state_bytes: lane out of range");
                }
                const mahcu::State& st = bk.states[static_cast<std::size_t>(lane)];
                return nb::bytes(reinterpret_cast<const char*>(&st), sizeof(mahcu::State));
            },
            nb::arg("slot"),
            nb::arg("lane")
        )
        .def(
            "flat_pub_slices",
            [](const BeliefSearchPool& self, int bucket_size) {
                return flat_pub_slices_py(bucket_size, self.wire_version(), self.packed_tok_pub());
            },
            nb::arg("bucket_size")
        )
        .def_prop_ro("batch_size", &BeliefSearchPool::batch_size)
        .def_prop_ro("num_slots", &BeliefSearchPool::num_slots)
        .def_prop_ro("num_threads", &BeliefSearchPool::num_threads)
        .def_prop_ro("wire_version", &BeliefSearchPool::wire_version)
        .def_prop_ro("max_events", &BeliefSearchPool::max_events)
        .def_prop_ro("packed_tok_pub", &BeliefSearchPool::packed_tok_pub)
        .def_prop_ro("has_fused_group_step", [](const BeliefSearchPool&) {
            return true;
        });

    m.def(
        "sample_conserved_worlds_b1_b2",
        [](const MahCuTpuPool& pool,
           int cohort,
           int game_idx,
           const nb::object& b1_probs,
           const nb::object& b2_wait_probs,
           int K,
           std::uint64_t seed,
           float defensive_temp,
           int defensive_count,
           bool enable_non_riichi_shanten_match,
           float b2_logit_bias) {
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2;
            const float* p_b1 = parse_opt_f32_flat(b1_probs, 148U, "b1_probs", h_b1);
            const float* p_b2 = parse_opt_f32_flat(b2_wait_probs, 102U, "b2_wait_probs", h_b2);
            const mahcu::State& st = pool.state(cohort, game_idx);
            SampledWorldsResult res;
            {
                nb::gil_scoped_release release;
                res = sample_conserved_worlds_b1_b2(
                    pool.tables(),
                    st,
                    p_b1,
                    p_b2,
                    K,
                    seed,
                    defensive_temp,
                    defensive_count,
                    pool.rules(),
                    enable_non_riichi_shanten_match,
                    b2_logit_bias
                );
            }
            return sampled_worlds_to_dict(res);
        },
        nb::arg("pool"),
        nb::arg("cohort"),
        nb::arg("game_idx"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_wait_probs") = nb::none(),
        nb::arg("K") = 32,
        nb::arg("seed") = 1ULL,
        nb::arg("defensive_temp") = 1.35F,
        nb::arg("defensive_count") = 0,
        nb::arg("enable_non_riichi_shanten_match") = true,
        nb::arg("b2_logit_bias") = 0.0F
    );

    m.def(
        "sample_conserved_worlds_b1_b2",
        [](const BeliefSearchPool& sp,
           const nb::bytes& raw_state,
           const nb::object& b1_probs,
           const nb::object& b2_wait_probs,
           int K,
           std::uint64_t seed,
           float defensive_temp,
           int defensive_count,
           bool enable_non_riichi_shanten_match,
           float b2_logit_bias) {
            const mahcu::State st = state_from_bytes(raw_state, "sample_conserved_worlds_b1_b2");
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2;
            const float* p_b1 = parse_opt_f32_flat(b1_probs, 148U, "b1_probs", h_b1);
            const float* p_b2 = parse_opt_f32_flat(b2_wait_probs, 102U, "b2_wait_probs", h_b2);
            SampledWorldsResult res;
            {
                nb::gil_scoped_release release;
                res = sample_conserved_worlds_b1_b2(
                    sp.tables(),
                    st,
                    p_b1,
                    p_b2,
                    K,
                    seed,
                    defensive_temp,
                    defensive_count,
                    sp.rules(),
                    enable_non_riichi_shanten_match,
                    b2_logit_bias
                );
            }
            return sampled_worlds_to_dict(res);
        },
        nb::arg("search_pool"),
        nb::arg("state_bytes"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_wait_probs") = nb::none(),
        nb::arg("K") = 32,
        nb::arg("seed") = 1ULL,
        nb::arg("defensive_temp") = 1.35F,
        nb::arg("defensive_count") = 0,
        nb::arg("enable_non_riichi_shanten_match") = true,
        nb::arg("b2_logit_bias") = 0.0F
    );

    m.def(
        "inject_worlds_priv_extra_and_dealin",
        [](const MahCuTpuPool& pool,
           int cohort,
           int game_idx,
           nb::ndarray<const std::uint8_t, nb::shape<-1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds,
           const nb::object& world_valid,
           std::uint64_t seed,
           const H3Grp2Mlp* vgrp,
           const nb::object& payoff) {
            const int K = static_cast<int>(worlds.shape(0));
            nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> wv_hold;
            const std::uint8_t* wv_ptr = nullptr;
            if (!world_valid.is_none()) {
                wv_hold = nb::cast<nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>(
                    world_valid
                );
                if (static_cast<int>(wv_hold.size()) != K) {
                    throw std::invalid_argument("world_valid length must equal K");
                }
                wv_ptr = wv_hold.data();
            }
            float pf[4];
            parse_payoff4(payoff, pf);
            const mahcu::State& st = pool.state(cohort, game_idx);
            WorldsPrivAndDealInResult res;
            {
                nb::gil_scoped_release release;
                res = inject_worlds_priv_extra_and_dealin(
                    pool.tables(),
                    st,
                    pool.rules(),
                    worlds.data(),
                    wv_ptr,
                    K,
                    seed,
                    vgrp,
                    pf
                );
            }
            return priv_and_dealin_to_dict(res);
        },
        nb::arg("pool"),
        nb::arg("cohort"),
        nb::arg("game_idx"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 1ULL,
        nb::arg("vgrp").none() = nb::none(),
        nb::arg("payoff") = nb::none()
    );

    m.def(
        "inject_worlds_priv_extra_and_dealin",
        [](const BeliefSearchPool& sp,
           const nb::bytes& raw_state,
           nb::ndarray<const std::uint8_t, nb::shape<-1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds,
           const nb::object& world_valid,
           std::uint64_t seed,
           const H3Grp2Mlp* vgrp,
           const nb::object& payoff) {
            const mahcu::State st =
                state_from_bytes(raw_state, "inject_worlds_priv_extra_and_dealin");
            const int K = static_cast<int>(worlds.shape(0));
            nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> wv_hold;
            const std::uint8_t* wv_ptr = nullptr;
            if (!world_valid.is_none()) {
                wv_hold = nb::cast<nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>>(
                    world_valid
                );
                if (static_cast<int>(wv_hold.size()) != K) {
                    throw std::invalid_argument("world_valid length must equal K");
                }
                wv_ptr = wv_hold.data();
            }
            float pf[4];
            parse_payoff4(payoff, pf);
            WorldsPrivAndDealInResult res;
            {
                nb::gil_scoped_release release;
                res = inject_worlds_priv_extra_and_dealin(
                    sp.tables(),
                    st,
                    sp.rules(),
                    worlds.data(),
                    wv_ptr,
                    K,
                    seed,
                    vgrp,
                    pf
                );
            }
            return priv_and_dealin_to_dict(res);
        },
        nb::arg("search_pool"),
        nb::arg("state_bytes"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 1ULL,
        nb::arg("vgrp").none() = nb::none(),
        nb::arg("payoff") = nb::none()
    );

    m.def(
        "repair_and_validate_riichi_worlds_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds_4x37,
           const nb::object& genbutsu_3x34,
           std::uint64_t seed,
           const nb::object& b1_probs,
           const nb::object& b2_wait_probs) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "repair_and_validate_riichi_worlds_batch");
            const int G = static_cast<int>(roots.size());
            const int K = static_cast<int>(worlds_4x37.shape(1));
            if (static_cast<int>(worlds_4x37.shape(0)) != G) {
                throw std::invalid_argument(
                    "repair_and_validate_riichi_worlds_batch: G mismatch between "
                    "state_bytes_list and worlds_4x37"
                );
            }
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_gb, h_b1, h_b2;
            const std::uint8_t* p_gb = parse_opt_u8_flat(
                genbutsu_3x34,
                static_cast<std::size_t>(G) * 102U,
                "genbutsu_3x34",
                h_gb
            );
            const float* p_b1 =
                parse_opt_f32_flat(b1_probs, static_cast<std::size_t>(G) * 148U, "b1_probs", h_b1);
            const float* p_b2 = parse_opt_f32_flat(
                b2_wait_probs,
                static_cast<std::size_t>(G) * 102U,
                "b2_wait_probs",
                h_b2
            );
            const std::uint8_t* w_ptr = worlds_4x37.data();
            RepairValidateRiichiBatchResult res;
            {
                nb::gil_scoped_release release;
                res = repair_and_validate_riichi_worlds_batch(
                    sp,
                    roots.data(),
                    G,
                    w_ptr,
                    K,
                    p_gb,
                    seed,
                    p_b1,
                    p_b2
                );
            }
            return repair_validate_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("worlds_4x37"),
        nb::arg("genbutsu_3x34") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_wait_probs") = nb::none()
    );

    m.def(
        "inject_worlds_priv_extra_and_dealin_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds_4x37,
           const nb::object& world_valid,
           std::uint64_t seed,
           const nb::object& payoff,
           bool compute_dealin,
           bool compute_ron_util,
           bool encode_priv_extra) {
            const std::vector<mahcu::State> roots = parse_state_bytes_list(
                state_bytes_list,
                "inject_worlds_priv_extra_and_dealin_batch"
            );
            const int G = static_cast<int>(roots.size());
            const int K = static_cast<int>(worlds_4x37.shape(1));
            if (static_cast<int>(worlds_4x37.shape(0)) != G) {
                throw std::invalid_argument(
                    "inject_worlds_priv_extra_and_dealin_batch: G mismatch between "
                    "state_bytes_list and worlds_4x37"
                );
            }
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_wv;
            const std::uint8_t* p_wv = parse_opt_u8_flat(
                world_valid,
                static_cast<std::size_t>(G) * static_cast<std::size_t>(K),
                "world_valid",
                h_wv
            );
            float pf[4];
            parse_payoff4(payoff, pf);
            const std::uint8_t* w_ptr = worlds_4x37.data();
            InjectWorldsBatchResult res;
            {
                nb::gil_scoped_release release;
                res = inject_worlds_priv_extra_and_dealin_batch(
                    sp,
                    roots.data(),
                    G,
                    w_ptr,
                    p_wv,
                    K,
                    seed,
                    compute_dealin,
                    pf,
                    compute_ron_util,
                    encode_priv_extra
                );
            }
            return inject_worlds_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("payoff") = nb::none(),
        nb::arg("compute_dealin") = true,
        nb::arg("compute_ron_util") = true,
        nb::arg("encode_priv_extra") = true
    );

    m.def(
        "eval_live_wall_le3_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds_4x37,
           const nb::object& world_valid,
           std::uint64_t seed,
           const nb::object& payoff) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "eval_live_wall_le3_batch");
            const int G = static_cast<int>(roots.size());
            const int K = static_cast<int>(worlds_4x37.shape(1));
            if (static_cast<int>(worlds_4x37.shape(0)) != G) {
                throw std::invalid_argument(
                    "eval_live_wall_le3_batch: G mismatch between state_bytes_list and worlds_4x37"
                );
            }
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_wv;
            const std::uint8_t* p_wv = parse_opt_u8_flat(
                world_valid,
                static_cast<std::size_t>(G) * static_cast<std::size_t>(K),
                "world_valid",
                h_wv
            );
            float pf[4];
            parse_payoff4(payoff, pf);
            const std::uint8_t* w_ptr = worlds_4x37.data();
            LiveWallLe3BatchResult res;
            {
                nb::gil_scoped_release release;
                res = eval_live_wall_le3_batch(sp, roots.data(), G, w_ptr, p_wv, K, seed, pf);
            }
            return live_wall_le3_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("payoff") = nb::none()
    );

    m.def(
        "sample_conserved_worlds_b1_b2_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           const nb::object& b1_probs,
           const nb::object& b2_wait_probs,
           int K,
           std::uint64_t seed,
           float defensive_temp,
           int defensive_count,
           const nb::object& genbutsu_3x34,
           float defensive_anchor_frac,
           bool enable_non_riichi_shanten_match,
           float b2_logit_bias,
           bool constructive_tenpai,
           bool b2_is_nwm) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "sample_conserved_worlds_b1_b2_batch");
            const int G = static_cast<int>(roots.size());
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2, h_gb;
            const float* p_b1 =
                parse_opt_f32_flat(b1_probs, static_cast<std::size_t>(G) * 148U, "b1_probs", h_b1);
            const float* p_b2 = parse_opt_f32_flat(
                b2_wait_probs,
                static_cast<std::size_t>(G) * 102U,
                "b2_wait_probs",
                h_b2
            );
            const std::uint8_t* p_gb = parse_opt_u8_flat(
                genbutsu_3x34,
                static_cast<std::size_t>(G) * 102U,
                "genbutsu_3x34",
                h_gb
            );
            SampleWorldsBatchOpts opts{};
            opts.seed = seed;
            opts.defensive_temp = defensive_temp;
            opts.defensive_count = defensive_count;
            opts.defensive_anchor_frac = defensive_anchor_frac;
            opts.enable_non_riichi_shanten_match = enable_non_riichi_shanten_match;
            opts.b2_logit_bias = b2_logit_bias;
            opts.constructive_tenpai = constructive_tenpai;
            opts.b2_is_nwm = b2_is_nwm;
            SampleWorldsBatchResult res;
            {
                nb::gil_scoped_release release;
                res = sample_conserved_worlds_b1_b2_batch(
                    sp,
                    roots.data(),
                    G,
                    p_b1,
                    p_b2,
                    K,
                    opts,
                    p_gb
                );
            }
            return sampled_worlds_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_wait_probs") = nb::none(),
        nb::arg("K") = 32,
        nb::arg("seed") = 0ULL,
        nb::arg("defensive_temp") = 1.35F,
        nb::arg("defensive_count") = 0,
        nb::arg("genbutsu_3x34") = nb::none(),
        nb::arg("defensive_anchor_frac") = 0.15F,
        nb::arg("enable_non_riichi_shanten_match") = true,
        nb::arg("b2_logit_bias") = 0.0F,
        nb::arg("constructive_tenpai") = false,
        nb::arg("b2_is_nwm") = false
    );

    m.def(
        "extract_true_worlds_batch",
        [](const nb::object& state_bytes_list, bool use_red_fives) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "extract_true_worlds_batch");
            mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
            rules.use_red_fives = use_red_fives;
            ExtractTrueWorldsBatchResult res;
            {
                nb::gil_scoped_release release;
                res = extract_true_worlds_batch(roots, rules);
            }
            return extract_true_worlds_batch_to_dict(res);
        },
        nb::arg("state_bytes_list"),
        nb::arg("use_red_fives") = true,
        "Extract exact ground-truth hidden tile counts [G, 1, 4, 37] (opp0, opp1, opp2, wall) and "
        "conservation validity [G, 1] from raw MahCu State bytes."
    );

    m.def(
        "compute_world_physics_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> worlds_4x37,
           const nb::object& world_valid,
           bool use_red_fives) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "compute_world_physics_batch");
            const int G = static_cast<int>(roots.size());
            if (worlds_4x37.ndim() != 4U || static_cast<int>(worlds_4x37.shape(0)) != G ||
                worlds_4x37.shape(2) != 4U || worlds_4x37.shape(3) != 37U) {
                throw std::invalid_argument(
                    "compute_world_physics_batch: worlds_4x37 must have shape (G, K, 4, 37)"
                );
            }
            const int K = static_cast<int>(worlds_4x37.shape(1));
            const auto gu = static_cast<std::size_t>(G);
            const auto ku = static_cast<std::size_t>(K);
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_wv;
            const std::uint8_t* p_wv = parse_opt_u8_flat(world_valid, gu * ku, "world_valid", h_wv);
            if (!world_valid.is_none() &&
                (h_wv.ndim() != 2U || static_cast<int>(h_wv.shape(0)) != G ||
                 static_cast<int>(h_wv.shape(1)) != K)) {
                throw std::invalid_argument(
                    "compute_world_physics_batch: world_valid must have shape (G, K)"
                );
            }
            mahcu::RuleConfig rules = sp.rules();
            rules.use_red_fives = use_red_fives;
            const std::uint8_t* w_ptr = worlds_4x37.data();
            WorldPhysicsBatchResult res;
            {
                nb::gil_scoped_release release;
                res = compute_world_physics_batch(sp, roots.data(), G, w_ptr, K, p_wv, rules);
            }
            return view_nd_or_empty(res.phys_u32, {gu, ku, 3U, 4U});
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("use_red_fives") = true,
        "Compute zero-copy SWAR opponent physics [G, K, 3, 4] uint32 (can_win_34, legal_ron_34, "
        "flags/shanten/wait_live/dora+red, omote base-point tier/bp10) across sampled or "
        "ground-truth worlds."
    );

    m.def(
        "compute_true_ron_settlement_batch",
        [](BeliefSearchPool& sp, const nb::object& state_bytes_list, bool use_red_fives) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "compute_true_ron_settlement_batch");
            const int G = static_cast<int>(roots.size());
            mahcu::RuleConfig rules = sp.rules();
            rules.use_red_fives = use_red_fives;
            TrueRonSettlementBatchResult res;
            {
                nb::gil_scoped_release release;
                res = compute_true_ron_settlement_batch(sp, roots.data(), G, rules);
            }
            return true_ron_settlement_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("use_red_fives") = true,
        "Compute exact offline omote-only Ron settlement targets (ron_tier_u8 [G,3,34], "
        "ron_pts_f32 [G,3,34], opp_is_dealer_u8 [G,3], opp_is_riichi_u8 [G,3], valid_u8 [G]) "
        "from full ground-truth MahCu states. Offline supervision/diagnostics only."
    );

    m.def(
        "encode_safebayes_riichi_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> snaps_bytes,
           nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds_4x37,
           const nb::object& world_valid,
           std::uint64_t seed,
           bool include_last_disc,
           int last_disc_min_turn) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "encode_safebayes_riichi_batch");
            const int G = static_cast<int>(roots.size());
            if (snaps_bytes.ndim() != 3U || static_cast<int>(snaps_bytes.shape(0)) != G ||
                snaps_bytes.shape(1) != 4U || snaps_bytes.shape(2) != sizeof(RiichiSnapSlot)) {
                throw std::invalid_argument(
                    "encode_safebayes_riichi_batch: snaps_bytes must have shape "
                    "(G, 4, sizeof(RiichiSnapSlot))"
                );
            }
            const int K = static_cast<int>(worlds_4x37.shape(1));
            if (static_cast<int>(worlds_4x37.shape(0)) != G) {
                throw std::invalid_argument(
                    "encode_safebayes_riichi_batch: G mismatch between state_bytes_list and "
                    "worlds_4x37"
                );
            }
            const auto gu = static_cast<std::size_t>(G);
            const auto ku = static_cast<std::size_t>(K);
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_wv;
            const std::uint8_t* p_wv = parse_opt_u8_flat(world_valid, gu * ku, "world_valid", h_wv);
            const std::uint8_t* s_ptr = snaps_bytes.data();
            const std::uint8_t* w_ptr = worlds_4x37.data();
            SafeBayesRiichiBatchResult res;
            {
                nb::gil_scoped_release release;
                res = encode_safebayes_riichi_batch(
                    sp,
                    roots.data(),
                    G,
                    s_ptr,
                    w_ptr,
                    p_wv,
                    K,
                    seed,
                    include_last_disc,
                    last_disc_min_turn
                );
            }
            return safebayes_riichi_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("snaps_bytes"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("include_last_disc") = false,
        nb::arg("last_disc_min_turn") = 8
    );

#ifdef HYDRA3_HAS_BC_RUST
    m.attr("HAS_BC_RUST") = nb::bool_(true);

    nb::class_<BcTpuPrefetcher>(m, "BcTpuPrefetcher")
        .def(
            "__init__",
            [](BcTpuPrefetcher* self,
               const std::string& tables_dir,
               std::vector<std::string> train_dirs,
               std::vector<std::string> val_dirs,
               const std::string& manifest_cache,
               int batch_size,
               int wire_version,
               int max_events,
               int max_cands,
               std::int64_t reservoir_decisions,
               std::int64_t chunk_decisions,
               int rust_workers,
               int encode_workers,
               std::uint64_t seed,
               bool tenhou_00a9_only,
               bool privq_factorization_a,
               bool critic_subsample_kyoku,
               bool is_val,
               int epochs,
               bool drop_forced,
               int privq_batch_size,
               int augment_mode) {
                if (reservoir_decisions < 0) {
                    throw std::invalid_argument(
                        "BcTpuPrefetcher: reservoir_decisions must be >= 0"
                    );
                }
                if (chunk_decisions <= 0) {
                    throw std::invalid_argument("BcTpuPrefetcher: chunk_decisions must be > 0");
                }
                BcTpuPrefetcherConfig cfg{};
                cfg.tables_dir = tables_dir;
                cfg.train_dirs = std::move(train_dirs);
                cfg.val_dirs = std::move(val_dirs);
                cfg.manifest_cache = manifest_cache;
                cfg.batch_size = batch_size;
                cfg.wire_version = wire_version;
                cfg.max_events = max_events;
                cfg.max_cands = max_cands;
                cfg.reservoir_decisions = static_cast<std::size_t>(reservoir_decisions);
                cfg.chunk_decisions = static_cast<std::size_t>(chunk_decisions);
                cfg.rust_workers = rust_workers;
                cfg.encode_workers = encode_workers;
                cfg.seed = seed;
                cfg.tenhou_00a9_only = tenhou_00a9_only;
                cfg.privq_factorization_a = privq_factorization_a;
                cfg.critic_subsample_kyoku = critic_subsample_kyoku;
                cfg.is_val = is_val;
                cfg.epochs = epochs;
                cfg.drop_forced = drop_forced;
                cfg.privq_batch_size = privq_batch_size;
                cfg.augment_mode = augment_mode;
                nb::gil_scoped_release release;
                new (self) BcTpuPrefetcher(std::move(cfg));
            },
            nb::arg("tables_dir"),
            nb::arg("train_dirs"),
            nb::arg("val_dirs"),
            nb::arg("manifest_cache") = "",
            nb::arg("batch_size") = 8192,
            nb::arg("wire_version") = 6,
            nb::arg("max_events") = 72,
            nb::arg("max_cands") = 32,
            nb::arg("reservoir_decisions") = 2097152,
            nb::arg("chunk_decisions") = 65536,
            nb::arg("rust_workers") = 14,
            nb::arg("encode_workers") = 16,
            nb::arg("seed") = 742026ULL,
            nb::arg("tenhou_00a9_only") = true,
            nb::arg("privq_factorization_a") = true,
            nb::arg("critic_subsample_kyoku") = true,
            nb::arg("is_val") = false,
            nb::arg("epochs") = 1,
            nb::arg("drop_forced") = false,
            nb::arg("privq_batch_size") = 0,
            nb::arg("augment_mode") = 0
        )
        .def(
            "manifest_summary",
            [](const BcTpuPrefetcher& self) {
                const BcTpuManifestSummary s = self.manifest_summary();
                nb::dict d;
                d["train_games"] = nb::int_(s.train_games);
                d["val_games"] = nb::int_(s.val_games);
                return d;
            }
        )
        .def(
            "pop_batch",
            [](BcTpuPrefetcher& self) -> nb::object {
                int slot_id = -1;
                {
                    nb::gil_scoped_release release;
                    slot_id = self.pop_batch_slot();
                }
                if (slot_id < 0) {
                    return nb::none();
                }
                return bc_slot_to_dict(self, slot_id);
            }
        )
        .def("release_slot", &BcTpuPrefetcher::release_slot, nb::arg("slot_id"))
        .def(
            "pop_privq_batch",
            [](BcTpuPrefetcher& self, bool wait) -> nb::object {
                int slot_id = -1;
                {
                    nb::gil_scoped_release release;
                    slot_id = self.pop_privq_batch_slot(wait);
                }
                if (slot_id < 0) {
                    return nb::none();
                }
                return bc_privq_slot_to_dict(self, slot_id);
            },
            nb::arg("wait") = false
        )
        .def("release_privq_slot", &BcTpuPrefetcher::release_privq_slot, nb::arg("slot_id"))
        .def(
            "close",
            [](BcTpuPrefetcher& self) {
                nb::gil_scoped_release release;
                self.close();
            }
        )
        .def(
            "__enter__",
            [](BcTpuPrefetcher& self) -> BcTpuPrefetcher& {
                return self;
            },
            nb::rv_policy::reference
        )
        .def(
            "__exit__",
            [](BcTpuPrefetcher& self, const nb::object&, const nb::object&, const nb::object&) {
                nb::gil_scoped_release release;
                self.close();
            }
        );
#else
    m.attr("HAS_BC_RUST") = nb::bool_(false);
#endif

    m.def(
        "scarcity_sample_3seat_batch",
        &scarcity_sample_3seat_batch_py,
        nb::arg("supply_u8"),
        nb::arg("rc_o_i32"),
        nb::arg("theta_f64"),
        nb::arg("tenpai_req_u8"),
        nb::arg("genbutsu_u64") = nb::none(),
        nb::arg("n_worlds") = 64,
        nb::arg("seed") = 1ULL,
        nb::arg("mode") = "scarcity_imh",
        nb::arg("burn_in") = 8,
        nb::arg("n_chains") = 16,
        nb::arg("num_threads") = 1,
        nb::arg("delta") = 0.05,
        nb::arg("allow_chiitoi") = true,
        nb::arg("allow_kokushi") = true,
        "Sample exact conserved 3-seat opponent hands and residual wall using Report #5 "
        "scarcity-tilted exact joint DFA proposals (modes: scarcity_imh, scarcity_rej, "
        "scarcity_imh_gibbs, scarcity_seq)."
    );

    m.def(
        "eval_3seat_pseudolikelihood_batch",
        &eval_3seat_pseudolikelihood_batch_py,
        nb::arg("hands_u8"),
        nb::arg("wall_u8"),
        nb::arg("theta_f64"),
        nb::arg("tenpai_req_u8"),
        nb::arg("genbutsu_u64") = nb::none(),
        nb::arg("num_threads") = 1,
        nb::arg("allow_chiitoi") = true,
        nb::arg("allow_kokushi") = true,
        "Evaluate exact 3-seat maximum pseudolikelihood NLL and analytical theta gradients "
        "E[H_i | H_{-i}] - h_i across G conserved ground-truth tables."
    );

    m.def(
        "fast_exact_non_furiten_tenpai_batch",
        &fast_exact_non_furiten_tenpai_batch_py,
        nb::arg("hands_u8"),
        nb::arg("rc_o_i32"),
        nb::arg("genbutsu_u64") = nb::none(),
        nb::arg("allow_chiitoi") = true,
        nb::arg("allow_kokushi") = true,
        "Evaluate exact non-furiten tenpai membership across Standard U Chiitoitsu U Kokushi "
        "using the 29.30 KiB 4+5 half-suit meet-in-the-middle witness."
    );

    m.def(
        "sample_joint_dfa_worlds_batch",
        &sample_joint_dfa_worlds_batch_py,
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_probs") = nb::none(),
        nb::kw_only(),
        nb::arg("K") = 192,
        nb::arg("seed") = 0ULL,
        nb::arg("genbutsu_3x34") = nb::none(),
        nb::arg("b2_logit_bias") = 0.0F,
        nb::arg("b2_is_nwm") = false,
        nb::arg("alpha_bag") = 0.9785,
        nb::arg("alpha_tenpai") = 0.4271,
        nb::arg("beta_bag_34") = nb::none(),
        nb::arg("beta_tenpai_34") = nb::none(),
        nb::arg("mode") = "scarcity_imh",
        nb::arg("burn_in") = 8,
        nb::arg("n_chains") = 16,
        nb::arg("delta") = 0.25,
        nb::arg("non_riichi_genbutsu") = true,
        nb::arg("w_true_u8") = nb::none(),
        "Sample Stage-7 L_PL-calibrated Scarcity 3-Seat Joint DFA worlds [G, K, 4, 37] with "
        "stratified <=8-mode P(tenpai) mixtures ('scarcity_imh'), unified Primitive-A2 "
        "bag+tenpai mixtures ('scarcity_seq'), or zero-burn-in Besag-Clifford reversible-path "
        "IMH anchored at w_true_u8 ('besag_clifford_imh'), automatic empty-support furiten "
        "relaxation, and B1-weighted red-five 34->37 physical lifting."
    );

    m.def(
        "sample_defensive_mis_worlds_batch",
        &sample_defensive_mis_worlds_batch_py,
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_probs") = nb::none(),
        nb::arg("shortlist_tile_faces") = nb::none(),
        nb::kw_only(),
        nb::arg("k_ordinary") = 128,
        nb::arg("k_marked_ron") = 32,
        nb::arg("k_marked_hv") = 32,
        nb::arg("seed") = 0ULL,
        nb::arg("genbutsu_3x34") = nb::none(),
        nb::arg("b2_logit_bias") = 0.0F,
        nb::arg("b2_is_nwm") = false,
        nb::arg("alpha_bag") = 0.9785,
        nb::arg("alpha_tenpai") = 0.4271,
        nb::arg("beta_bag_34") = nb::none(),
        nb::arg("beta_tenpai_34") = nb::none(),
        nb::arg("use_a2_mixture") = true,
        nb::arg("scarcity_delta") = 0.25,
        nb::arg("non_riichi_genbutsu") = true,
        nb::arg("w_true_u8") = nb::none(),
        nb::arg("root_seeds_u64") = nb::none(),
        "Sample Deep Report #6 Primitives A2+A3+A4+A5 3-seat Defensive MIS worlds [G, K, 4, 37] "
        "with exact balance-heuristic log-weights, calibrated A2 bag+tenpai mixtures, forced-wait "
        "Ron & high-dora (dora>=3) branches, and zero-retry dead-end semantics."
    );

    m.def(
        "marked_wait_4cell_batch",
        &marked_wait_4cell_batch_py,
        nb::arg("supply_u8"),
        nb::arg("rc_o_i32"),
        nb::arg("theta_f64"),
        nb::arg("genbutsu_u64").none(),
        nb::arg("face_f_i32"),
        nb::arg("face_g_i32"),
        nb::kw_only(),
        nb::arg("allow_chiitoi") = true,
        nb::arg("allow_kokushi") = true,
        nb::arg("include_copy_mult") = true,
        nb::arg("num_threads") = 0,
        "Compute exact Report #6 Primitive A3 two-action 4-cell marked-wait simplex probabilities "
        "(p_fn_gn, p_fp_gn, p_fn_gp, p_fp_gp) across G single-seat configurations."
    );

    m.def(
        "bernoulli_ep_batch",
        &bernoulli_ep_batch_py,
        nb::arg("p_prior_f64"),
        nb::arg("phi_u8_or_f64"),
        nb::arg("q_target_f64"),
        nb::arg("m_per_root_i32"),
        nb::arg("tau_scalar"),
        nb::arg("eta_ess"),
        nb::arg("max_iter") = 40,
        nb::arg("tol") = 1.0e-12,
        nb::arg("num_threads") = 0,
        "Solve M-D (M <= 8) Bernoulli-Deviance Trust-Region EP across G roots in parallel "
        "using C++23 AVX-512 solve_bernoulli_ep_batch with GIL released."
    );

    m.def(
        "rank_cube_compress_batch",
        &rank_cube_compress_batch_py,
        nb::arg("p_in_f64"),
        nb::arg("phi_in_f64"),
        nb::arg("valid_mask").none(),
        nb::arg("rare_mask").none(),
        nb::arg("k_target"),
        nb::arg("rank_cap_mode") = true,
        nb::arg("prefix_k") = 16,
        nb::arg("tol") = 1.0e-12,
        nb::arg("seed") = 0ULL,
        nb::arg("num_threads") = 0,
        nb::arg("root_seeds_u64") = nb::none(),
        "Compress [G, K] world distributions to [G, k_target] using C++23 AVX-512 batched "
        "Rank-Cap Box-Split Tille Cube compression (Deep Report #6 s14.2, Lean #113 & #169) "
        "with GIL released."
    );

    m.def(
        "rank_cube_action_diff_stage0_batch",
        &rank_cube_action_diff_stage0_batch_py,
        nb::arg("w_raw"),
        nb::arg("wv_raw"),
        nb::arg("lw_final"),
        nb::arg("phys_u32"),
        nb::arg("tok_h"),
        nb::arg("sl_faces"),
        nb::arg("payoff"),
        nb::arg("k0"),
        nb::arg("k1"),
        nb::arg("seed"),
        nb::kw_only(),
        nb::arg("has_non_discard") = nb::none(),
        nb::arg("root_uids") = nb::none(),
        nb::arg("temp") = 1.0,
        nb::arg("tol") = 1.0e-12,
        nb::arg("prefix_k") = 16,
        nb::arg("rank_cap_mode") = true,
        nb::arg("stage0_only") = true,
        nb::arg("return_idx") = false,
        nb::arg("num_threads") = 0,
        "Fused C++23 masked softmax + sparse action-diff settlement controls + Stage-0 (and "
        "optional Stage-1) Rank-Cube compression across G roots with GIL released."
    );

    m.def(
        "rank_cube_recompress_stage2_batch",
        &rank_cube_recompress_stage2_batch_py,
        nb::arg("w_raw"),
        nb::arg("wv_raw"),
        nb::arg("p_norm"),
        nb::arg("ctrl_all"),
        nb::arg("global_roots"),
        nb::arg("local_roots"),
        nb::arg("surv_cols"),
        nb::arg("worlds_inout").noconvert(),
        nb::arg("wv_inout").noconvert(),
        nb::arg("weights_inout").noconvert(),
        nb::arg("k0"),
        nb::arg("k1"),
        nb::kw_only(),
        nb::arg("root_seeds") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("valid_mask") = nb::none(),
        nb::arg("tol") = 1.0e-12,
        nb::arg("return_idx1") = false,
        nb::arg("num_threads") = 0,
        "In-place C++23 Stage-2 pair-contrast Rank-Cube recompression into [k0..k0+k1) across "
        "n_sel surviving roots with GIL released."
    );

    m.def(
        "select_halving_survivors_batch_f64",
        &select_halving_survivors_batch_f64_py,
        nb::arg("log_pi"),
        nb::arg("q_acc"),
        nb::arg("weights"),
        nb::arg("surv_in"),
        nb::arg("surv_cnt"),
        nb::arg("k_used"),
        nb::kw_only(),
        nb::arg("q_opps_acc") = nb::none(),
        nb::arg("cv_mean") = nb::none(),
        nb::arg("cv_worlds") = nb::none(),
        nb::arg("tau") = 0.025,
        nb::arg("prior_kl_floor") = 0.0,
        nb::arg("mp_pikl_leak_weight") = 0.0,
        nb::arg("margin_gate_tau_m") = -1.0,
        nb::arg("keep_k") = 2,
        nb::arg("pin_incumbent") = false,
        nb::arg("num_threads") = 0,
        "Batched C++23 FP64 Stage-1 sequential halving survivor selector (with optional residual "
        "CV, leakage/margin-gate ranking, and incumbent pin) with GIL released."
    );

    m.def(
        "select_final_actions_batch_f64",
        &select_final_actions_batch_f64_py,
        nb::arg("log_pi"),
        nb::arg("q_acc"),
        nb::arg("weights"),
        nb::arg("surv_in"),
        nb::arg("surv_cnt"),
        nb::arg("k_used"),
        nb::kw_only(),
        nb::arg("q_opps_acc") = nb::none(),
        nb::arg("cv_mean") = nb::none(),
        nb::arg("cv_worlds") = nb::none(),
        nb::arg("root_seeds") = nb::none(),
        nb::arg("tau") = 0.025,
        nb::arg("prior_kl_floor") = 0.0,
        nb::arg("mp_pikl_tau") = 0.0,
        nb::arg("mp_pikl_leak_weight") = 0.0,
        nb::arg("margin_gate_tau_m") = -1.0,
        nb::arg("ggse_eps") = 0.0,
        nb::arg("mp_pikl_deterministic") = false,
        nb::arg("num_threads") = 0,
        "Batched C++23 FP64 final action selector (God-Equation / MP-Leakage piKL / Margin Gate "
        "/ GGSE + residual CV + paired CRN SE) with GIL released."
    );

    m.def(
        "gate_and_build_shortlists_batch",
        &gate_and_build_shortlists_batch_py,
        nb::arg("logits").noconvert(),
        nb::arg("desc_bk").noconvert(),
        nb::arg("legal_counts").noconvert(),
        nb::arg("tok_pub_128").noconvert(),
        nb::kw_only(),
        nb::arg("b2_danger") = nb::none(),
        nb::arg("margin_thr") = 2.0F,
        nb::arg("threat_margin_thr") = -1.0F,
        nb::arg("hard_gate_b2_danger_thr") = 0.0F,
        nb::arg("min_prior") = 0.01F,
        nb::arg("prior_kl_floor") = 0.0,
        nb::arg("shortlist_m") = nb::int_(4),
        nb::arg("agari_certified") = nb::bool_(true),
        nb::arg("collapse_red5_dominated") = nb::bool_(false),
        nb::arg("hard_gate_threat_only") = nb::bool_(false),
        nb::arg("hard_gate_exclude_calm_hero_rc") = nb::bool_(false),
        nb::arg("inject_safe_shortlist") = nb::bool_(false),
        nb::arg("stratify_defensive") = nb::bool_(false),
        nb::arg("oorasu_4th_kl_guard") = nb::bool_(false),
        nb::arg("num_threads") = nb::int_(0),
        "Single-pass multi-threaded C++23 fused root AgariOrder.CERTIFIED + twin/red5 collapse + "
        "threat/zero-risk gating + defensive stratification + 3-tier safe-shortlist injection + "
        "hard-root metadata extraction with GIL released."
    );

    m.def(
        "wf_swap_rejuv_batch",
        &wf_swap_rejuv_batch_py,
        nb::arg("init_alloc_u8"),
        nb::arg("log_pot_f64").none(),
        nb::arg("forbidden_zone_face_u8").none(),
        nb::arg("P_steps"),
        nb::arg("beta"),
        nb::arg("seed"),
        nb::arg("include_initial") = false,
        nb::arg("num_threads") = 0,
        "Run batched C++23 AVX-512/AVX2 locally-balanced g(t)=sqrt(t) conserved tile-swap "
        "rejuvenation across [G, M, 4, F] allocations with GIL released, returning "
        "(out_alloc_u8, out_log_target_f64, out_accept_count_i32)."
    );

    m.attr("STEP_STATS_EXT_COUNT") = nb::int_(kStepStatsExtCount);
    {
        nb::dict idx;
        idx["call_opp"] = nb::int_(hydra3::tpu_host::kStepStatCallOpp);
        idx["call_ch"] = nb::int_(hydra3::tpu_host::kStepStatCallCh);
        idx["riichi_opp"] = nb::int_(hydra3::tpu_host::kStepStatRiichiOpp);
        idx["riichi_ch"] = nb::int_(hydra3::tpu_host::kStepStatRiichiCh);
        idx["win_legal"] = nb::int_(hydra3::tpu_host::kStepStatWinLegal);
        idx["win_ch"] = nb::int_(hydra3::tpu_host::kStepStatWinCh);
        idx["ron"] = nb::int_(hydra3::tpu_host::kStepStatRon);
        idx["tsumo"] = nb::int_(hydra3::tpu_host::kStepStatTsumo);
        idx["kyoku_done"] = nb::int_(hydra3::tpu_host::kStepStatKyokuDone);
        idx["term_done"] = nb::int_(hydra3::tpu_host::kStepStatTermDone);
        idx["ev_trunc_cnt"] = nb::int_(hydra3::tpu_host::kStepStatEvTrunc);
        idx["hero_kyoku"] = nb::int_(hydra3::tpu_host::kStepStatHeroKyoku);
        idx["hero_fuuro"] = nb::int_(hydra3::tpu_host::kStepStatHeroFuuro);
        idx["hero_dama_wins"] = nb::int_(hydra3::tpu_host::kStepStatHeroDamaWins);
        idx["hero_open_wins"] = nb::int_(hydra3::tpu_host::kStepStatHeroOpenWins);
        idx["hero_riichi_decl"] = nb::int_(hydra3::tpu_host::kStepStatHeroRiichiDecl);
        idx["hero_wins"] = nb::int_(hydra3::tpu_host::kStepStatHeroWins);
        idx["hero_ron"] = nb::int_(hydra3::tpu_host::kStepStatHeroRon);
        idx["hero_tsumo"] = nb::int_(hydra3::tpu_host::kStepStatHeroTsumo);
        idx["hero_call_ch"] = nb::int_(hydra3::tpu_host::kStepStatHeroCallCh);
        idx["hero_dealin_x4"] = nb::int_(hydra3::tpu_host::kStepStatHeroDealinX4);
        idx["hero_term_seats"] = nb::int_(hydra3::tpu_host::kStepStatHeroTermSeats);
        idx["hero_s1"] = nb::int_(hydra3::tpu_host::kStepStatHeroS1);
        idx["hero_s2"] = nb::int_(hydra3::tpu_host::kStepStatHeroS2);
        idx["hero_s3"] = nb::int_(hydra3::tpu_host::kStepStatHeroS3);
        idx["hero_s4"] = nb::int_(hydra3::tpu_host::kStepStatHeroS4);
        m.attr("STEP_STATS_EXT_IDX") = std::move(idx);
    }

    static PyType_Slot tv_bridge_slots[] = {
        {Py_tp_traverse, reinterpret_cast<void*>(py_tv_bridge_tp_traverse)},
        {Py_tp_clear, reinterpret_cast<void*>(py_tv_bridge_tp_clear)},
        {0, nullptr},
    };
    nb::class_<PyTvHostRingBridge>(m, "TvHostRingBridge", nb::type_slots(tv_bridge_slots))
        .def(nb::init<const nb::object&>(), nb::arg("u4") = nb::none())
        .def("unbind", &PyTvHostRingBridge::unbind)
        .def("set_default_u4", &PyTvHostRingBridge::set_default_u4, nb::arg("u4"))
        .def(
            "bind_pending_pool",
            &PyTvHostRingBridge::bind_pending_pool,
            nb::arg("pool_tok_pub").none(),
            nb::arg("pool_priv_extra"),
            nb::arg("pool_events"),
            nb::arg("pool_event_lens"),
            nb::arg("pool_ch_desc"),
            nb::arg("pool_seat"),
            nb::arg("pool_weight") = nb::none(),
            nb::arg("pool_u4") = nb::none(),
            nb::arg("pool_tok_ext") = nb::none(),
            nb::arg("pool_ch_cand_feat") = nb::none(),
            nb::arg("pool_tok_tile") = nb::none(),
            nb::arg("pool_tok_meta") = nb::none()
        )
        .def(
            "bind_verified_rings",
            &PyTvHostRingBridge::bind_verified_rings,
            nb::arg("v_tok_pub").none(),
            nb::arg("v_priv_extra"),
            nb::arg("v_events"),
            nb::arg("v_event_lens"),
            nb::arg("v_ch_desc"),
            nb::arg("u_tok_pub").none(),
            nb::arg("u_priv_extra"),
            nb::arg("u_events"),
            nb::arg("u_event_lens"),
            nb::arg("u_ch_desc"),
            nb::arg("v_ret") = nb::none(),
            nb::arg("v_rk4") = nb::none(),
            nb::arg("v_seat") = nb::none(),
            nb::arg("v_rank4") = nb::none(),
            nb::arg("v_weight") = nb::none(),
            nb::arg("v_u4") = nb::none(),
            nb::arg("v_tok_ext") = nb::none(),
            nb::arg("v_ch_cand_feat") = nb::none(),
            nb::arg("u_ret") = nb::none(),
            nb::arg("u_rk4") = nb::none(),
            nb::arg("u_seat") = nb::none(),
            nb::arg("u_rank4") = nb::none(),
            nb::arg("u_weight") = nb::none(),
            nb::arg("u_u4") = nb::none(),
            nb::arg("u_tok_ext") = nb::none(),
            nb::arg("u_ch_cand_feat") = nb::none(),
            nb::arg("default_u4") = nb::none(),
            nb::arg("v_tok_tile") = nb::none(),
            nb::arg("v_tok_meta") = nb::none(),
            nb::arg("u_tok_tile") = nb::none(),
            nb::arg("u_tok_meta") = nb::none()
        )
        .def(
            "capture_uniform_direct",
            &PyTvHostRingBridge::capture_uniform_direct,
            nb::arg("pool"),
            nb::arg("cohort"),
            nb::arg("c_tv"),
            nb::arg("p_calib"),
            nb::arg("crn_group"),
            nb::arg("total_lanes"),
            nb::arg("step_seed"),
            nb::arg("hero_mask").none(),
            nb::arg("ch_local"),
            nb::arg("u4_act").none(),
            nb::arg("free_slots"),
            nb::arg("n_free_avail"),
            nb::arg("out_gids"),
            nb::arg("out_used_slots"),
            nb::arg("uniform_train") = true,
            nb::arg("u4_seat_prof") = nb::none(),
            nb::arg("mu_u4_table") = nb::none(),
            nb::arg("pop_from_back") = false
        )
        .def(
            "commit_slots_direct",
            &PyTvHostRingBridge::commit_slots_direct,
            nb::arg("src_slots"),
            nb::arg("dst_indices").none(),
            nb::arg("n_rows"),
            nb::arg("to_calib"),
            nb::arg("rank4_per_row"),
            nb::arg("dst_start_ptr") = -1
        )
        .def_prop_ro(
            "pool_cap",
            [](const PyTvHostRingBridge& s) {
                return s.bridge.pool_cap();
            }
        )
        .def_prop_ro(
            "v_cap",
            [](const PyTvHostRingBridge& s) {
                return s.bridge.v_cap();
            }
        )
        .def_prop_ro(
            "u_cap",
            [](const PyTvHostRingBridge& s) {
                return s.bridge.u_cap();
            }
        )
        .def_prop_ro(
            "max_events",
            [](const PyTvHostRingBridge& s) {
                return s.bridge.max_events();
            }
        )
        .def_prop_ro(
            "is_pool_bound",
            [](const PyTvHostRingBridge& s) {
                return s.bridge.is_pool_bound();
            }
        )
        .def_prop_ro(
            "is_rings_bound",
            [](const PyTvHostRingBridge& s) {
                return s.bridge.is_rings_bound();
            }
        )
        .def_prop_ro("is_packed_tok_pub", [](const PyTvHostRingBridge& s) {
            return s.bridge.is_packed_tok_pub();
        });

    Py_AtExit(&shutdown_joint_dfa_work_pools_atexit);
}
