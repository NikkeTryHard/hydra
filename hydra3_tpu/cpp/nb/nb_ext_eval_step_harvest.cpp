// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "ext_eval_pool_tpu.hpp"
#include "nb_ext_dicts_eval.hpp"
#include "nb_parse_common.hpp"
#include "nb_views.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu::RiichiSnapSlot;
using hydra3::tpu_ext::ExtCohort;
using hydra3::tpu_ext::ExtCohortTerminalResults;
using hydra3::tpu_ext::ExtEvalPool;
using hydra3::tpu_ext::ExtHarvestResult;
using hydra3::tpu_ext::MixedGameRecord;

void bind_ext_eval_b(nb::module_& m) {
    nb::class_<ExtEvalPool> cls =
        nb::borrow<nb::class_<ExtEvalPool>>(nb::handle(m.attr("ExtEvalPool")));
    cls.def(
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
}
