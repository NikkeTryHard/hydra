#include "nb_common.hpp"
#include "nb_parse_common.hpp"
#include "nb_tv_bridge.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu_host::MahCuTpuPool;
using hydra3::tpu_host::TvDirectCaptureArgs;

int PyTvHostRingBridge::capture_uniform_direct(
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
    const int eff_free = (n_free_avail < 0) ? static_cast<int>(free_slots.shape(0)) : n_free_avail;
    if (eff_free > static_cast<int>(free_slots.shape(0))) {
        throw std::invalid_argument("capture_uniform_direct: n_free_avail exceeds len(free_slots)");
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
            throw std::invalid_argument("capture_uniform_direct: u4_act shape must be (batch, 4)");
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

int PyTvHostRingBridge::commit_slots_direct(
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
        dst_hold =
            nb::cast<nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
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
    return bridge.commit_slots_direct(src_ptr, dst_ptr, n_rows, to_calib, r4_ptr, dst_start_ptr);
}

void bind_tv_bridge_ops(nb::module_& m) {
    nb::class_<PyTvHostRingBridge> cls =
        nb::borrow<nb::class_<PyTvHostRingBridge>>(nb::handle(m.attr("TvHostRingBridge")));
    cls.def(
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
}
