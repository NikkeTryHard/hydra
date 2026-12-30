// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "mahcu_tpu_belief_search.hpp"
#include "nb_belief_helpers.hpp"
#include "nb_parse_common.hpp"
#include "nb_parse_state.hpp"
#include "nb_slices_helpers.hpp"
#include "nb_views.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu_host::BeliefSearchPool;
using hydra3::tpu_host::FlatBootBuffer;
using hydra3::tpu_host::FlatPartBuffer;
using hydra3::tpu_host::FusedStepGroupResult;
using hydra3::tpu_host::StepAndPackResult;

void bind_belief_search_b(nb::module_& m) {
    nb::class_<BeliefSearchPool> cls =
        nb::borrow<nb::class_<BeliefSearchPool>>(nb::handle(m.attr("BeliefSearchPool")));
    cls.def(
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
}
