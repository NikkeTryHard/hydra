// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "mahcu_tpu_pool.hpp"
#include "nb_parse_common.hpp"
#include "nb_parse_pool.hpp"
#include "nb_slices_helpers.hpp"
#include "nb_tv_capture.hpp"
#include "nb_views.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu_host::FlatPart4Buffer;
using hydra3::tpu_host::FlatPart4SplitView;
using hydra3::tpu_host::FlatPartBuffer;
using hydra3::tpu_host::FlatPartSplitView;
using hydra3::tpu_host::MahCuTpuPool;
using hydra3::tpu_host::RawKFlatBuffer;
using hydra3::tpu_host::RawKStageSpec;

void bind_mahcu_tpu_pool_c(nb::module_& m) {
    nb::class_<MahCuTpuPool> cls =
        nb::borrow<nb::class_<MahCuTpuPool>>(nb::handle(m.attr("MahCuTpuPool")));
    cls.def(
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
}
