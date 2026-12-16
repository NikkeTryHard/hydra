// Zero-copy nanobind Python module for Hydra3 v7.2 TPU Host MahCu Pool.
// Releases the GIL during all C++23 simulation/encoding and exposes 4 KiB-aligned
// cohort slabs directly as zero-copy NumPy arrays ready for async jax.device_put.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "mahcu_tpu_pool.hpp"

namespace nb = nanobind;
using hydra3::tpu_host::CohortBuffers;
using hydra3::tpu_host::compute_flat_part_layout;
using hydra3::tpu_host::compute_flat_raw_k_layout;
using hydra3::tpu_host::FlatPartBuffer;
using hydra3::tpu_host::FlatPartLayout;
using hydra3::tpu_host::FlatRawKLayout;
using hydra3::tpu_host::ImagDealBatch;
using hydra3::tpu_host::MahCuTpuPool;
using hydra3::tpu_host::RawKFlatBuffer;
using hydra3::tpu_host::SliceU32;

namespace {

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_nd(T* ptr, const std::size_t (&shape)[N], nb::object owner) {
    return nb::ndarray<nb::numpy, T>(ptr, N, shape, std::move(owner));
}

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

nb::dict imag_deal_batch_to_dict(const ImagDealBatch& ib, nb::object owner) {
    const std::size_t N = static_cast<std::size_t>(ib.n_imag);
    nb::dict d;
    d["n_imag"] = nb::int_(ib.n_imag);
    d["n_kyoku"] = nb::int_(ib.n_kyoku);
    d["imag_deal_m"] = nb::int_(ib.imag_deal_m);
    d["include_real"] = nb::bool_(ib.include_real);
    d["cohort_ids"] = view_nd(ib.cohort_ids.ptr, {N}, owner);
    d["tick_ids"] = view_nd(ib.tick_ids.ptr, {N}, owner);
    d["game_ids"] = view_nd(ib.game_ids.ptr, {N}, owner);
    d["seat_ids"] = view_nd(ib.seat_ids.ptr, {N}, owner);
    d["draw_idx"] = view_nd(ib.draw_idx.ptr, {N}, owner);
    d["tok_pub_u16"] = view_nd(
        ib.tok_pub_u16.ptr,
        {N, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)},
        owner
    );
    d["tok_pub_pad128_u16"] = view_nd(ib.tok_pub_pad128_u16.ptr, {N, 39U, 128U}, owner);
    d["priv_extra_u16"] = view_nd(
        ib.priv_extra_u16.ptr,
        {N, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuPrivExtraColsV72)},
        owner
    );
    d["events_u32"] = view_nd(ib.events_u32.ptr, {N, 72U}, owner);
    d["event_lens"] = view_nd(ib.event_lens.ptr, {N}, owner);
    return d;
}

inline nb::tuple slice_tuple(SliceU32 s) {
    return nb::make_tuple(nb::int_(s.start), nb::int_(s.end));
}

nb::dict flat_part_slices_py(int b_maj, int b_min) {
    const FlatPartLayout L = compute_flat_part_layout(b_maj, b_min);
    nb::dict d;
    d["maj_tok_u16"] = slice_tuple(L.maj_tok_u16);
    d["min_tok_u16"] = slice_tuple(L.min_tok_u16);
    d["maj_ev_u32"] = slice_tuple(L.maj_ev_u32);
    d["min_ev_u32"] = slice_tuple(L.min_ev_u32);
    d["maj_desc_bk_i8"] = slice_tuple(L.maj_desc_bk_i8);
    d["min_desc_bk_i8"] = slice_tuple(L.min_desc_bk_i8);
    d["meta_i32"] = slice_tuple(L.meta_i32);
    d["total_words"] = nb::make_tuple(nb::int_(0), nb::int_(L.total_words));
    return d;
}

nb::dict flat_raw_k_slices_py(int k_steps, int bc) {
    const FlatRawKLayout L = compute_flat_raw_k_layout(k_steps, bc);
    nb::dict d;
    d["tok_pub_pad128_u16"] = slice_tuple(L.tok_pub_pad128_u16);
    d["priv_extra_u16"] = slice_tuple(L.priv_extra_u16);
    d["events_u32"] = slice_tuple(L.events_u32);
    d["event_lens"] = slice_tuple(L.event_lens);
    d["desc_bk"] = slice_tuple(L.desc_bk);
    d["legal_counts"] = slice_tuple(L.legal_counts);
    d["b1_cd1_u8"] = slice_tuple(L.b1_cd1_u8);
    d["b2_wait_u32"] = slice_tuple(L.b2_wait_u32);
    d["b2_danger_u32"] = slice_tuple(L.b2_danger_u32);
    d["actor_seat"] = slice_tuple(L.actor_seat);
    d["total_words"] = nb::make_tuple(nb::int_(0), nb::int_(L.total_words));
    return d;
}

nb::dict get_cohort_views(nb::object self_obj, MahCuTpuPool& pool, int cohort) {
    CohortBuffers& bf = pool.buffers(cohort);
    const std::size_t B = static_cast<std::size_t>(bf.batch);
    const std::size_t M = static_cast<std::size_t>(bf.max_tc);
    nb::dict d;
    d["tok_pub_u16"] = view_nd(
        bf.tok_pub.ptr,
        {B, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)},
        self_obj
    );
    d["tok_pub_pad128_u16"] = view_nd(bf.tok_pub_pad128.ptr, {B, 39U, 128U}, self_obj);
    d["priv_extra_u16"] = view_nd(
        bf.priv_extra.ptr,
        {B, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuPrivExtraColsV72)},
        self_obj
    );
    d["events_u32"] = view_nd(bf.events_u32.ptr, {B, 72U}, self_obj);
    d["event_lens"] = view_nd(bf.event_lens.ptr, {B}, self_obj);
    d["desc_compact"] = view_nd(bf.desc_compact.ptr, {M, 16U}, self_obj);
    d["desc_bk"] = view_nd(bf.desc_bk.ptr, {B, 32U, 16U}, self_obj);
    d["cand_action_id_bk"] = view_nd(bf.cand_action_id_bk.ptr, {B, 32U}, self_obj);
    d["cand_game_id"] = view_nd(bf.cand_game_id.ptr, {M}, self_obj);
    d["cand_action_id"] = view_nd(bf.cand_action_id.ptr, {M}, self_obj);
    d["cand_offsets"] = view_nd(bf.cand_offsets.ptr, {B}, self_obj);
    d["legal_counts"] = view_nd(bf.legal_counts.ptr, {B}, self_obj);
    d["b1_cd1_u8"] = view_nd(bf.b1_cd1_u8.ptr, {B, 4U, 37U}, self_obj);
    d["b2_wait_u64"] = view_nd(bf.b2_wait_u64.ptr, {B, 3U}, self_obj);
    d["b2_danger_u64"] = view_nd(bf.b2_danger_u64.ptr, {B, 3U}, self_obj);
    d["actor_seat"] = view_nd(bf.actor_seat.ptr, {B}, self_obj);
    d["prev_actor_seat"] = view_nd(bf.prev_actor_seat.ptr, {B}, self_obj);
    d["term_done"] = view_nd(bf.term_done.ptr, {B}, self_obj);
    d["kyoku_done"] = view_nd(bf.kyoku_done.ptr, {B}, self_obj);
    d["term_rank4"] = view_nd(bf.term_rank4.ptr, {B, 4U}, self_obj);
    d["ds4_pts"] = view_nd(bf.ds4_pts.ptr, {B, 4U}, self_obj);
    d["scores4"] = view_nd(bf.scores4.ptr, {B, 4U}, self_obj);
    d["game_wall_seed"] = view_nd(bf.game_wall_seed.ptr, {B}, self_obj);
    d["quad_gen"] = view_nd(bf.quad_gen.ptr, {B}, self_obj);
    d["round_key"] = view_nd(bf.round_key.ptr, {B}, self_obj);
    d["round_dealer"] = view_nd(bf.round_dealer.ptr, {B}, self_obj);
    d["init_dealer"] = view_nd(bf.init_dealer.ptr, {B}, self_obj);
    d["kyotaku"] = view_nd(bf.kyotaku.ptr, {B}, self_obj);
    d["step_call_opp"] = view_nd(bf.step_call_opp.ptr, {B}, self_obj);
    d["step_call_chosen"] = view_nd(bf.step_call_chosen.ptr, {B}, self_obj);
    d["step_riichi_opp"] = view_nd(bf.step_riichi_opp.ptr, {B}, self_obj);
    d["step_riichi_ch"] = view_nd(bf.step_riichi_ch.ptr, {B}, self_obj);
    d["step_win_legal"] = view_nd(bf.step_win_legal.ptr, {B}, self_obj);
    d["step_win_chosen"] = view_nd(bf.step_win_chosen.ptr, {B}, self_obj);
    d["step_ron"] = view_nd(bf.step_ron.ptr, {B}, self_obj);
    d["step_tsumo"] = view_nd(bf.step_tsumo.ptr, {B}, self_obj);
    d["is_terminated"] = view_nd(bf.is_terminated.ptr, {B}, self_obj);
    d["fork_frozen"] = view_nd(bf.fork_frozen.ptr, {B}, self_obj);
    d["call_opp_u8"] = view_nd(bf.call_opp_u8.ptr, {B}, self_obj);
    d["riichi_opp_u8"] = view_nd(bf.riichi_opp_u8.ptr, {B}, self_obj);
    d["win_opp_u8"] = view_nd(bf.win_opp_u8.ptr, {B}, self_obj);
    d["step_stats_u32"] = view_nd(bf.step_stats_u32.ptr, {10U}, self_obj);
    if (bf.aivat_step_delta.ptr != nullptr) {
        const std::size_t C20 = static_cast<std::size_t>(mahcu::kAivatChannels);
        d["aivat_step_delta"] = view_nd(bf.aivat_step_delta.ptr, {B, 4U, C20}, self_obj);
        d["aivat_kyoku_ch20"] = view_nd(bf.aivat_kyoku_ch20.ptr, {B, 4U, C20}, self_obj);
    }
    d["actual_tc"] = nb::int_(bf.actual_tc);
    d["overflow_count"] = nb::int_(bf.overflow_count);
    return d;
}

nb::dict get_partition_views(nb::object self_obj, MahCuTpuPool& pool, int cohort) {
    CohortBuffers& bf = pool.buffers(cohort);
    auto& pt = bf.part;
    const std::size_t B = static_cast<std::size_t>(bf.batch);
    const std::size_t BM = static_cast<std::size_t>(pt.b_maj);
    const std::size_t BN = static_cast<std::size_t>(pt.b_min);
    nb::dict d;
    d["maj_tok_u16"] = view_nd(
        pt.maj_tok_u16.ptr,
        {BM, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)},
        self_obj
    );
    d["maj_tok_pad128_u16"] = view_nd(pt.maj_tok_pad128_u16.ptr, {BM, 39U, 128U}, self_obj);
    d["maj_events_u32"] = view_nd(pt.maj_events_u32.ptr, {BM, 72U}, self_obj);
    d["maj_event_lens"] = view_nd(pt.maj_event_lens.ptr, {BM}, self_obj);
    d["maj_desc_bk"] = view_nd(pt.maj_desc_bk.ptr, {BM, 32U, 16U}, self_obj);
    d["maj_legal_counts"] = view_nd(pt.maj_legal_counts.ptr, {BM}, self_obj);
    d["maj_cand_offsets"] = view_nd(pt.maj_cand_offsets.ptr, {BM}, self_obj);
    d["maj_idx"] = view_nd(pt.maj_idx.ptr, {BM}, self_obj);

    d["min_tok_u16"] = view_nd(
        pt.min_tok_u16.ptr,
        {BN, 39U, static_cast<std::size_t>(hydra3::tpu_host::kTpuTokenWidthV72)},
        self_obj
    );
    d["min_tok_pad128_u16"] = view_nd(pt.min_tok_pad128_u16.ptr, {BN, 39U, 128U}, self_obj);
    d["min_events_u32"] = view_nd(pt.min_events_u32.ptr, {BN, 72U}, self_obj);
    d["min_event_lens"] = view_nd(pt.min_event_lens.ptr, {BN}, self_obj);
    d["min_desc_bk"] = view_nd(pt.min_desc_bk.ptr, {BN, 32U, 16U}, self_obj);
    d["min_legal_counts"] = view_nd(pt.min_legal_counts.ptr, {BN}, self_obj);
    d["min_cand_offsets"] = view_nd(pt.min_cand_offsets.ptr, {BN}, self_obj);
    d["min_idx"] = view_nd(pt.min_idx.ptr, {BN}, self_obj);

    d["inv_slot"] = view_nd(pt.inv_slot.ptr, {B}, self_obj);
    d["use_minor_u8"] = view_nd(pt.use_minor_u8.ptr, {B}, self_obj);
    d["n_maj"] = nb::int_(pt.n_maj);
    d["n_min"] = nb::int_(pt.n_min);
    d["fits"] = nb::bool_(pt.fits);
    return d;
}

}  // namespace

NB_MODULE(_mahcu_tpu_ext, m) {
    m.doc() = "Hydra3 v7.2 high-throughput C++23 MahCu TPU host environment pool";

    m.attr("AIVAT_CHANNELS") = nb::int_(mahcu::kAivatChannels);
    m.attr("DS4_PTS_RAW_POINTS") = nb::bool_(hydra3::tpu_host::kDs4PtsRawPoints);
    m.attr("DS4_PTS_UNIT_PTS") = nb::float_(hydra3::tpu_host::kDs4PtsUnitPts);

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
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for flat 1D u32 partition H2D."
    );
    m.def(
        "flat_raw_k_slices",
        &flat_raw_k_slices_py,
        nb::arg("K"),
        nb::arg("Bc"),
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for flat 1D u32 K-step "
        "RolloutRawStep H2D."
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
            nb::arg("enable_aivat_vr2") = false
        )
        .def(
            "reset_cohort",
            [](MahCuTpuPool& self, int cohort, bool encode_priv, bool skip_compact) {
                nb::gil_scoped_release release;
                self.reset_cohort(cohort, encode_priv, skip_compact);
            },
            nb::arg("cohort"),
            nb::arg("encode_priv") = true,
            nb::arg("skip_compact") = false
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
            "step_and_encode",
            [](MahCuTpuPool& self,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   actions,
               bool encode_priv,
               bool auto_reset,
               bool skip_compact,
               bool stop_at_kyoku,
               bool compute_aivat) {
                if (static_cast<int>(actions.shape(0)) != self.batch_per_cohort()) {
                    throw std::invalid_argument("actions length must equal batch_per_cohort");
                }
                const auto* ptr = actions.data();
                nb::gil_scoped_release release;
                return self.step_and_encode(
                    cohort,
                    ptr,
                    encode_priv,
                    auto_reset,
                    skip_compact,
                    stop_at_kyoku,
                    compute_aivat
                );
            },
            nb::arg("cohort"),
            nb::arg("actions"),
            nb::arg("encode_priv") = true,
            nb::arg("auto_reset") = true,
            nb::arg("skip_compact") = false,
            nb::arg("stop_at_kyoku") = false,
            nb::arg("compute_aivat") = true
        )
        .def(
            "encode_priv_only",
            [](MahCuTpuPool& self, int cohort) {
                nb::gil_scoped_release release;
                self.encode_priv_only(cohort);
            },
            nb::arg("cohort")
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
               const nb::object& per_seat_draw_queues) {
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
                    ps_mode
                );
            },
            nb::arg("dst_cohort"),
            nb::arg("num_pairs"),
            nb::arg("pair_seed_base"),
            nb::arg("encode_priv") = true,
            nb::arg("src_pair_offset") = 0,
            nb::arg("skip_compact") = false,
            nb::arg("per_seat_draw_queues") = nb::none()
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
               const nb::object& per_seat_draw_queues) {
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
                    ps_mode
                );
            },
            nb::arg("dst_cohort"),
            nb::arg("snap_indices"),
            nb::arg("k_branches"),
            nb::arg("pair_seed_base"),
            nb::arg("encode_priv") = true,
            nb::arg("skip_compact") = false,
            nb::arg("per_seat_draw_queues") = nb::none()
        )
        .def(
            "materialize_imag_deals",
            [](MahCuTpuPool& self,
               int cohort,
               int imag_deal_m,
               std::uint64_t seed,
               bool include_real,
               bool only_kyoku_done) {
                std::unique_ptr<ImagDealBatch> batch;
                {
                    nb::gil_scoped_release release;
                    batch = self.materialize_imag_deals(
                        cohort,
                        imag_deal_m,
                        seed,
                        include_real,
                        only_kyoku_done,
                        false
                    );
                }
                ImagDealBatch* raw = batch.release();
                nb::capsule owner(raw, [](void* p) noexcept {
                    delete static_cast<ImagDealBatch*>(p);
                });
                return imag_deal_batch_to_dict(*raw, std::move(owner));
            },
            nb::arg("cohort"),
            nb::arg("imag_deal_m") = 4,
            nb::arg("seed") = 1ULL,
            nb::arg("include_real") = false,
            nb::arg("only_kyoku_done") = true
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
            [](nb::object self_obj, int imag_deal_m, std::uint64_t seed, bool include_real) {
                auto& pool = nb::cast<MahCuTpuPool&>(self_obj);
                ImagDealBatch* raw = nullptr;
                {
                    nb::gil_scoped_release release;
                    raw = &pool.materialize_captured_imag_deals(
                        imag_deal_m,
                        seed,
                        include_real,
                        false
                    );
                }
                return imag_deal_batch_to_dict(*raw, self_obj);
            },
            nb::arg("imag_deal_m") = 4,
            nb::arg("seed") = 1ULL,
            nb::arg("include_real") = true
        )
        .def(
            "views",
            [](nb::object self_obj, int cohort) {
                auto& pool = nb::cast<MahCuTpuPool&>(self_obj);
                return get_cohort_views(self_obj, pool, cohort);
            },
            nb::arg("cohort")
        )
        .def(
            "pack_partitioned_step",
            [](nb::object self_obj,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> use_minor,
               int b_maj,
               int b_min,
               bool include_tok96) {
                auto& pool = nb::cast<MahCuTpuPool&>(self_obj);
                const auto* ptr = require_u8_mask(use_minor, pool.batch_per_cohort(), "use_minor");
                {
                    nb::gil_scoped_release release;
                    pool.pack_partitioned_step(cohort, ptr, b_maj, b_min, include_tok96);
                }
                return get_partition_views(self_obj, pool, cohort);
            },
            nb::arg("cohort"),
            nb::arg("use_minor"),
            nb::arg("b_maj"),
            nb::arg("b_min"),
            nb::arg("include_tok96") = true
        )
        .def(
            "pack_rollout_step_flat_u32",
            [](nb::object self_obj,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> use_minor,
               int b_maj,
               int b_min) {
                auto& pool = nb::cast<MahCuTpuPool&>(self_obj);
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
                    view_nd(fb.flat_u32.ptr, {tw}, self_obj),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd(fb.maj_gids.ptr, {bm}, self_obj),
                    view_nd(fb.min_gids.ptr, {bn}, self_obj)
                );
            },
            nb::arg("cohort"),
            nb::arg("use_minor"),
            nb::arg("b_maj"),
            nb::arg("b_min")
        )
        .def(
            "pack_eval_step_flat_u32",
            [](nb::object self_obj,
               int cohort,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> use_minor,
               nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> done_mask,
               int b_maj,
               int b_min) {
                auto& pool = nb::cast<MahCuTpuPool&>(self_obj);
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
                    view_nd(fb.flat_u32.ptr, {tw}, self_obj),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd(fb.maj_gids.ptr, {bm}, self_obj),
                    view_nd(fb.min_gids.ptr, {bn}, self_obj),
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
            [](nb::object self_obj, int cohort, int b_len) {
                auto& pool = nb::cast<MahCuTpuPool&>(self_obj);
                FlatPartBuffer* fb_ptr = nullptr;
                {
                    nb::gil_scoped_release release;
                    fb_ptr = &pool.pack_slice_actor_flat_u32(cohort, b_len);
                }
                auto& fb = *fb_ptr;
                const std::size_t tw = fb.layout.total_words;
                return view_nd(fb.flat_u32.ptr, {tw}, self_obj);
            },
            nb::arg("cohort"),
            nb::arg("b_len")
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
            [](MahCuTpuPool& self, int cohort, int buf_slot, int tick_in_k, int k_steps) {
                nb::gil_scoped_release release;
                self.stage_raw_tick(cohort, buf_slot, tick_in_k, k_steps);
            },
            nb::arg("cohort"),
            nb::arg("buf_slot"),
            nb::arg("tick_in_k"),
            nb::arg("k_steps") = 0
        )
        .def(
            "get_raw_k_flat_u32",
            [](nb::object self_obj, int buf_slot) {
                auto& pool = nb::cast<MahCuTpuPool&>(self_obj);
                RawKFlatBuffer& rk = pool.raw_k_buffer(buf_slot);
                const std::size_t tw = rk.layout.total_words;
                return view_nd(rk.flat_u32.ptr, {tw}, self_obj);
            },
            nb::arg("buf_slot")
        )
        .def_prop_ro("batch_per_cohort", &MahCuTpuPool::batch_per_cohort)
        .def_prop_ro("num_cohorts", &MahCuTpuPool::num_cohorts)
        .def_prop_ro("num_threads", &MahCuTpuPool::num_threads)
        .def_prop_ro("privq_factorization_a", &MahCuTpuPool::privq_factorization_a)
        .def_prop_ro("crn_group", &MahCuTpuPool::crn_group)
        .def_prop_ro("fork_per_seat_draw_queues", &MahCuTpuPool::fork_per_seat_draw_queues)
        .def_prop_ro("enable_aivat_vr2", &MahCuTpuPool::enable_aivat_vr2)
        .def_prop_ro("fork_snap_count", &MahCuTpuPool::fork_snap_count)
        .def_prop_ro("imag_deal_snap_count", &MahCuTpuPool::imag_deal_snap_count);
}
