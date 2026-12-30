// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "mahcu_tpu_pool.hpp"
#include "nb_parse_common.hpp"
#include "nb_parse_pool.hpp"
#include "nb_pool_views.hpp"
#include "nb_views.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu_host::ImagDealBatch;
using hydra3::tpu_host::MahCuTpuPool;
using hydra3::tpu_host::RawKStageSpec;
using hydra3::tpu_host::StepEncodeOpts;
using hydra3::tpu_host::StepPack3OppArgs;
using hydra3::tpu_host::StepPackFlat4SplitResult;
using hydra3::tpu_host::StepStatsOut;

void bind_mahcu_tpu_pool_b(nb::module_& m) {
    nb::class_<MahCuTpuPool> cls =
        nb::borrow<nb::class_<MahCuTpuPool>>(nb::handle(m.attr("MahCuTpuPool")));
    cls.def(
           "step_encode_and_pack_flat_3opp_split",
           [](MahCuTpuPool& pool,
              int cohort,
              nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> actions,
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
                   throw std::invalid_argument("seat_opp_slot shape must be (batch_per_cohort, 4)");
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
               auto* ss_ptr =
                   parse_opt_out_i32_1d(out_seat_slot_i32_obj, batch, "out_seat_slot_i32", ss_hold);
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
               const nb::object& per_seat_draw_queues,
               bool resample_unseen_wall) {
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
                    ps_mode,
                    resample_unseen_wall
                );
            },
            nb::arg("src_cohort"),
            nb::arg("dst_cohort"),
            nb::arg("src_indices"),
            nb::arg("pair_seed_base"),
            nb::arg("skip_compact") = false,
            nb::arg("per_seat_draw_queues") = nb::none(),
            nb::arg("resample_unseen_wall") = false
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
               bool encode_belief,
               bool resample_unseen_wall) {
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
                    encode_belief,
                    resample_unseen_wall
                );
            },
            nb::arg("dst_cohort"),
            nb::arg("num_pairs"),
            nb::arg("pair_seed_base"),
            nb::arg("encode_priv") = true,
            nb::arg("src_pair_offset") = 0,
            nb::arg("skip_compact") = false,
            nb::arg("per_seat_draw_queues") = nb::none(),
            nb::arg("encode_belief") = true,
            nb::arg("resample_unseen_wall") = false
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
               bool encode_belief,
               bool resample_unseen_wall) {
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
                    encode_belief,
                    resample_unseen_wall
                );
            },
            nb::arg("dst_cohort"),
            nb::arg("snap_indices"),
            nb::arg("k_branches"),
            nb::arg("pair_seed_base"),
            nb::arg("encode_priv") = true,
            nb::arg("skip_compact") = false,
            nb::arg("per_seat_draw_queues") = nb::none(),
            nb::arg("encode_belief") = true,
            nb::arg("resample_unseen_wall") = false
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
        );
}
