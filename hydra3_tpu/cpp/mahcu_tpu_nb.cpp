// Zero-copy nanobind Python module for Hydra3 v7.2 TPU Host MahCu Pool.
// Releases the GIL during all C++23 simulation/encoding and exposes 4 KiB-aligned
// cohort slabs directly as zero-copy NumPy arrays ready for async jax.device_put.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "mahcu_tpu_pool.hpp"

namespace nb = nanobind;
using hydra3::tpu_host::CohortBuffers;
using hydra3::tpu_host::MahCuTpuPool;

namespace {

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_nd(T* ptr, const std::size_t (&shape)[N], nb::object owner) {
    return nb::ndarray<nb::numpy, T>(ptr, N, shape, std::move(owner));
}

nb::dict get_cohort_views(nb::object self_obj, MahCuTpuPool& pool, int cohort) {
    CohortBuffers& bf = pool.buffers(cohort);
    const std::size_t B = static_cast<std::size_t>(bf.batch);
    const std::size_t M = static_cast<std::size_t>(bf.max_tc);
    nb::dict d;
    d["tok_pub_u16"] = view_nd(bf.tok_pub.ptr, {B, 39U, 96U}, self_obj);
    d["tok_pub_pad128_u16"] = view_nd(bf.tok_pub_pad128.ptr, {B, 39U, 128U}, self_obj);
    d["priv_extra_u16"] = view_nd(bf.priv_extra.ptr, {B, 39U, 8U}, self_obj);
    d["events_u32"] = view_nd(bf.events_u32.ptr, {B, 72U}, self_obj);
    d["event_lens"] = view_nd(bf.event_lens.ptr, {B}, self_obj);
    d["desc_compact"] = view_nd(bf.desc_compact.ptr, {M, 16U}, self_obj);
    d["desc_bk"] = view_nd(bf.desc_bk.ptr, {B, 32U, 16U}, self_obj);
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
    d["step_call_opp"] = view_nd(bf.step_call_opp.ptr, {B}, self_obj);
    d["step_call_chosen"] = view_nd(bf.step_call_chosen.ptr, {B}, self_obj);
    d["step_riichi_opp"] = view_nd(bf.step_riichi_opp.ptr, {B}, self_obj);
    d["step_riichi_ch"] = view_nd(bf.step_riichi_ch.ptr, {B}, self_obj);
    d["step_win_legal"] = view_nd(bf.step_win_legal.ptr, {B}, self_obj);
    d["step_win_chosen"] = view_nd(bf.step_win_chosen.ptr, {B}, self_obj);
    d["step_ron"] = view_nd(bf.step_ron.ptr, {B}, self_obj);
    d["step_tsumo"] = view_nd(bf.step_tsumo.ptr, {B}, self_obj);
    d["is_terminated"] = view_nd(bf.is_terminated.ptr, {B}, self_obj);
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
    d["maj_tok_u16"] = view_nd(pt.maj_tok_u16.ptr, {BM, 39U, 96U}, self_obj);
    d["maj_tok_pad128_u16"] = view_nd(pt.maj_tok_pad128_u16.ptr, {BM, 39U, 128U}, self_obj);
    d["maj_events_u32"] = view_nd(pt.maj_events_u32.ptr, {BM, 72U}, self_obj);
    d["maj_event_lens"] = view_nd(pt.maj_event_lens.ptr, {BM}, self_obj);
    d["maj_desc_bk"] = view_nd(pt.maj_desc_bk.ptr, {BM, 32U, 16U}, self_obj);
    d["maj_legal_counts"] = view_nd(pt.maj_legal_counts.ptr, {BM}, self_obj);
    d["maj_cand_offsets"] = view_nd(pt.maj_cand_offsets.ptr, {BM}, self_obj);
    d["maj_idx"] = view_nd(pt.maj_idx.ptr, {BM}, self_obj);

    d["min_tok_u16"] = view_nd(pt.min_tok_u16.ptr, {BN, 39U, 96U}, self_obj);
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

    nb::class_<MahCuTpuPool>(m, "MahCuTpuPool")
        .def(
            nb::init<const std::string&, int, int, int, std::uint64_t, int, int>(),
            nb::arg("tables_dir"),
            nb::arg("batch_per_cohort"),
            nb::arg("num_cohorts") = 2,
            nb::arg("num_threads") = 0,
            nb::arg("seed") = 1ULL,
            nb::arg("rank") = 0,
            nb::arg("tc_mult") = 16
        )
        .def(
            "reset_cohort",
            [](MahCuTpuPool& self, int cohort, bool encode_priv) {
                nb::gil_scoped_release release;
                self.reset_cohort(cohort, encode_priv);
            },
            nb::arg("cohort"),
            nb::arg("encode_priv") = true
        )
        .def(
            "reset_eval_quads",
            [](MahCuTpuPool& self, int cohort, std::uint64_t eval_seed, std::uint64_t quad_offset, bool encode_priv) {
                nb::gil_scoped_release release;
                self.reset_eval_quads(cohort, eval_seed, quad_offset, encode_priv);
            },
            nb::arg("cohort"),
            nb::arg("eval_seed"),
            nb::arg("quad_offset") = 0ULL,
            nb::arg("encode_priv") = false
        )
        .def(
            "step_and_encode",
            [](MahCuTpuPool& self,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> actions,
               bool encode_priv,
               bool auto_reset) {
                if (static_cast<int>(actions.shape(0)) != self.batch_per_cohort()) {
                    throw std::invalid_argument("actions length must equal batch_per_cohort");
                }
                const auto* ptr = actions.data();
                nb::gil_scoped_release release;
                return self.step_and_encode(cohort, ptr, encode_priv, auto_reset);
            },
            nb::arg("cohort"),
            nb::arg("actions"),
            nb::arg("encode_priv") = true,
            nb::arg("auto_reset") = true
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
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> src_indices,
               std::uint64_t pair_seed_base) {
                const int n_pairs = static_cast<int>(src_indices.shape(0));
                const auto* ptr = src_indices.data();
                nb::gil_scoped_release release;
                self.clone_crn_pairs(src_cohort, dst_cohort, ptr, n_pairs, pair_seed_base);
            },
            nb::arg("src_cohort"),
            nb::arg("dst_cohort"),
            nb::arg("src_indices"),
            nb::arg("pair_seed_base")
        )
        .def(
            "save_fork_snaps",
            [](MahCuTpuPool& self,
               int src_cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> src_indices,
               int dst_offset) {
                const int cnt = static_cast<int>(src_indices.shape(0));
                const auto* ptr = src_indices.data();
                nb::gil_scoped_release release;
                self.save_fork_snaps(src_cohort, ptr, dst_offset, cnt);
            },
            nb::arg("src_cohort"),
            nb::arg("src_indices"),
            nb::arg("dst_offset")
        )
        .def(
            "materialize_crn_forks",
            [](MahCuTpuPool& self,
               int dst_cohort,
               int num_pairs,
               std::uint64_t pair_seed_base,
               bool encode_priv,
               int src_pair_offset) {
                nb::gil_scoped_release release;
                self.materialize_crn_forks(dst_cohort, num_pairs, pair_seed_base, encode_priv, src_pair_offset);
            },
            nb::arg("dst_cohort"),
            nb::arg("num_pairs"),
            nb::arg("pair_seed_base"),
            nb::arg("encode_priv") = true,
            nb::arg("src_pair_offset") = 0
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
               int b_min) {
                auto& pool = nb::cast<MahCuTpuPool&>(self_obj);
                if (static_cast<int>(use_minor.shape(0)) != pool.batch_per_cohort()) {
                    throw std::invalid_argument("use_minor length must equal batch_per_cohort");
                }
                const auto dt = use_minor.dtype();
                if (dt.bits != 8U ||
                    (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool) &&
                     dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
                     dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
                    throw std::invalid_argument("use_minor must be 1-byte contiguous bool/uint8/int8 array");
                }
                const auto* ptr = static_cast<const std::uint8_t*>(use_minor.data());
                {
                    nb::gil_scoped_release release;
                    pool.pack_partitioned_step(cohort, ptr, b_maj, b_min);
                }
                return get_partition_views(self_obj, pool, cohort);
            },
            nb::arg("cohort"),
            nb::arg("use_minor"),
            nb::arg("b_maj"),
            nb::arg("b_min")
        )
        .def_prop_ro("batch_per_cohort", &MahCuTpuPool::batch_per_cohort)
        .def_prop_ro("num_cohorts", &MahCuTpuPool::num_cohorts)
        .def_prop_ro("num_threads", &MahCuTpuPool::num_threads);
}
